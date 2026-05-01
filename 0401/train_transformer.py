"""
train_transformer.py
手話100クラス分類 Transformer の学習スクリプト。

入力  : dataset_X.npy (N, TARGET_FRAMES=60, features=126)
        dataset_y.npy (N,)
出力  : sign_transformer.pth  — 学習済みモデル
        scaler_mean.npy        — 正規化パラメータ（推論時に使用）
        scaler_scale.npy       — 正規化パラメータ（推論時に使用）
"""
import math
import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler, random_split, TensorDataset
from sklearn.preprocessing import StandardScaler

# ── 設定 ──────────────────────────────────────────────────────────
DATASET_X      = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dataset_X.npy')
DATASET_Y      = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dataset_y.npy')
MODEL_SAVE_PATH= os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sign_transformer.pth')

SEED            = 42
NUM_CLASSES     = 100
D_MODEL         = 256
NHEAD           = 8
NUM_LAYERS      = 6
DIM_FEEDFORWARD = 1024
DROPOUT         = 0.1
BATCH_SIZE      = 128
EPOCHS          = 300
LR              = 3e-4
VAL_RATIO       = 0.2

# ── 弱点クラス情報（train_v4 混同行列分析結果） ────────────────────
# キー: ラベルインデックス(0-99)  値: val_acc での正答率
PER_CLASS_ACC = {
    24: 0.761,   # クラス25
     5: 0.805,   # クラス06
    62: 0.814,   # クラス63
    22: 0.822,   # クラス23
    73: 0.833,   # クラス74
    71: 0.839,   # クラス72
    66: 0.841,   # クラス67
    65: 0.843,   # クラス66
    90: 0.845,   # クラス91
     9: 0.846,   # クラス10
}
DEFAULT_ACC = 0.920   # その他クラスの推定精度

# データ拡張を適用するクラス（正答率 ≤ 85%）
AUG_CLASSES = {idx for idx, acc in PER_CLASS_ACC.items() if acc <= 0.85}
print(f"拡張対象クラス (正答率≤85%): {sorted(AUG_CLASSES)}")


# ── SignDataset（拡張あり/なし） ───────────────────────────────────

class SignDataset(Dataset):
    """
    学習時に弱点クラスへ Gaussian Noise と時間軸伸縮を適用する Dataset。
    augment=True のとき、サンプルのラベルが aug_classes に含まれる場合のみ拡張する。
    拡張処理は PyTorch Tensor 演算で実装し CPU ボトルネックを回避。
    """

    def __init__(self, X: np.ndarray, y: np.ndarray,
                 aug_classes: set = None, augment: bool = False):
        # 初期化時に Tensor 化してメモリ共有（__getitem__ での変換コストをゼロに）
        self.X          = torch.tensor(X, dtype=torch.float32)   # (N, T, F)
        self.y          = torch.tensor(y, dtype=torch.long)       # (N,)
        self.aug_classes= aug_classes or set()
        self.augment    = augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x     = self.X[idx].clone()   # (T, F) — clone で元データを保護
        label = self.y[idx]

        if self.augment and int(label) in self.aug_classes:
            x = self._add_noise(x)
            x = self._time_stretch(x)

        return x, label

    @staticmethod
    def _add_noise(x: torch.Tensor, std: float = 0.02) -> torch.Tensor:
        """torch.randn_like で Gaussian ノイズを加算（NumPy 不使用）。"""
        return x + torch.randn_like(x) * std

    @staticmethod
    def _time_stretch(x: torch.Tensor, rate_range: tuple = (0.9, 1.1)) -> torch.Tensor:
        """
        F.interpolate で時間軸を ±10% 伸縮し元のフレーム数 T に戻す。
        入力 (T, F) → (1, F, T) → interpolate → crop/pad → (T, F)
        """
        T, Fdim = x.shape
        factor  = random.uniform(*rate_range)
        new_T   = max(1, int(T * factor))

        # F.interpolate: (N, C, L) 形式が必要
        x_t      = x.t().unsqueeze(0)                                      # (1, F, T)
        stretched= F.interpolate(x_t, size=new_T, mode='linear',
                                 align_corners=False).squeeze(0).t()       # (new_T, F)

        result = torch.zeros(T, Fdim, dtype=x.dtype)
        if new_T >= T:
            start          = (new_T - T) // 2
            result[:]      = stretched[start: start + T]
        else:
            pad_l          = (T - new_T) // 2
            result[:pad_l]             = stretched[0]
            result[pad_l: pad_l+new_T] = stretched
            result[pad_l + new_T:]     = stretched[-1]

        return result


# ── モデル定義 ─────────────────────────────────────────────────────

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 500):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe           = torch.zeros(max_len, d_model)
        position     = torch.arange(0, max_len).unsqueeze(1).float()
        div_term     = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class SignTransformer(nn.Module):
    def __init__(self, input_dim, d_model, nhead, num_layers,
                 dim_feedforward, dropout, num_classes):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_enc    = PositionalEncoding(d_model, dropout)
        encoder_layer   = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier  = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        x = self.pos_enc(x)
        x = self.transformer(x)
        x = x.mean(dim=1)
        return self.classifier(x)


# ── 学習・評価ループ ───────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            preds   = model(xb).argmax(dim=1)
            correct += (preds == yb).sum().item()
            total   += len(yb)
    return correct / total


# ── メイン ────────────────────────────────────────────────────────

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


def make_class_weights() -> np.ndarray:
    """各クラスのサンプリング重み = 1 / per_class_accuracy を返す。"""
    weights = np.array([
        1.0 / PER_CLASS_ACC.get(c, DEFAULT_ACC) for c in range(NUM_CLASSES)
    ], dtype=np.float32)
    # 最大重みで正規化（スケール安定化）
    weights /= weights.max()
    return weights


def main():
    set_seed(SEED)
    print(f"乱数シード固定: {SEED}")

    # ── データ読み込み ──
    X_raw = np.load(DATASET_X)
    y     = np.load(DATASET_Y)
    print(f"データセット: X={X_raw.shape}, y={y.shape}")
    print(f"クラス数: {len(np.unique(y))}")

    # ── 手首基準の相対座標化 ──
    N, T, F = X_raw.shape
    X = X_raw.copy()
    left_x_idx  = [k * 6 + 0 for k in range(21)]
    right_x_idx = [k * 6 + 1 for k in range(21)]
    left_y_idx  = [k * 6 + 2 for k in range(21)]
    right_y_idx = [k * 6 + 3 for k in range(21)]
    X[:, :, left_x_idx]  -= X[:, :, [0]]
    X[:, :, left_y_idx]  -= X[:, :, [2]]
    X[:, :, right_x_idx] -= X[:, :, [1]]
    X[:, :, right_y_idx] -= X[:, :, [3]]
    print("手首基準の相対座標化完了")

    # ── 正規化 ──
    X_2d   = X.reshape(N * T, F)
    scaler = StandardScaler()
    X_2d   = scaler.fit_transform(X_2d)
    X      = X_2d.reshape(N, T, F).astype(np.float32)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    np.save(os.path.join(base_dir, 'scaler_mean.npy'),  scaler.mean_)
    np.save(os.path.join(base_dir, 'scaler_scale.npy'), scaler.scale_)

    # ── train/val 分割（random_split でインデックスを取得） ──
    dummy_ds = TensorDataset(torch.arange(N))
    val_size  = int(N * VAL_RATIO)
    train_size= N - val_size
    generator = torch.Generator().manual_seed(SEED)
    train_sub, val_sub = random_split(dummy_ds, [train_size, val_size], generator=generator)

    train_idx = np.array(train_sub.indices)
    val_idx   = np.array(val_sub.indices)

    # ── SignDataset（拡張あり/なし） ──
    train_dataset = SignDataset(X[train_idx], y[train_idx],
                                aug_classes=AUG_CLASSES, augment=True)
    val_dataset   = SignDataset(X[val_idx],   y[val_idx],  augment=False)

    print(f"学習: {len(train_dataset)}サンプル, 検証: {len(val_dataset)}サンプル")
    print(f"データ拡張対象クラス数: {len(AUG_CLASSES)}")

    # ── WeightedRandomSampler ──
    class_w      = make_class_weights()                       # (100,) クラス重み
    sample_w     = class_w[y[train_idx]]                     # 各訓練サンプルの重み
    sampler      = WeightedRandomSampler(
        weights     = torch.tensor(sample_w, dtype=torch.float32),
        num_samples = len(train_dataset),
        replacement = True,
    )
    print("WeightedRandomSampler 設定完了")
    print(f"  クラス重み範囲: {class_w.min():.3f} ~ {class_w.max():.3f}")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler,
                              num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=4, pin_memory=True)

    # ── モデル・最適化器 ──
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"デバイス: {device}\n")

    model = SignTransformer(
        input_dim=F, d_model=D_MODEL, nhead=NHEAD,
        num_layers=NUM_LAYERS, dim_feedforward=DIM_FEEDFORWARD,
        dropout=DROPOUT, num_classes=NUM_CLASSES,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # ── 学習ループ ──
    best_val_acc = 0.0
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_acc    = evaluate(model, val_loader, device)
        scheduler.step()

        print(f"Epoch {epoch:3d}/{EPOCHS}  loss={train_loss:.4f}  val_acc={val_acc:.3f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"  → モデル保存 (val_acc={val_acc:.3f})")

    print(f"\n学習完了！  最高 val_acc: {best_val_acc:.3f}")
    print(f"モデル保存先: {MODEL_SAVE_PATH}")


if __name__ == '__main__':
    main()

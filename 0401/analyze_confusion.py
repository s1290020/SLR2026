"""
analyze_confusion.py
ベストモデル (sign_transformer.pth) を検証データに適用し、
混同行列を confusion_matrix.png として保存する。
また、最も間違えやすいクラスペア Top5 をターミナルに表示する。
"""
import math
import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, TensorDataset, random_split

BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
DATASET_X    = os.path.join(BASE_DIR, 'dataset_X.npy')
DATASET_Y    = os.path.join(BASE_DIR, 'dataset_y.npy')
MODEL_PATH   = os.path.join(BASE_DIR, 'sign_transformer.pth')
OUTPUT_PNG   = os.path.join(BASE_DIR, 'confusion_matrix.png')

NUM_CLASSES     = 100
D_MODEL         = 256
NHEAD           = 8
NUM_LAYERS      = 6
DIM_FEEDFORWARD = 1024
DROPOUT         = 0.1
BATCH_SIZE      = 256
VAL_RATIO       = 0.2
RANDOM_SEED     = 42   # train と同じシードで分割を再現


# ── モデル定義（train_transformer.py と同一） ──────────────────────

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=500):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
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

    def forward(self, x):
        x = self.input_proj(x)
        x = self.pos_enc(x)
        x = self.transformer(x)
        x = x.mean(dim=1)
        return self.classifier(x)


# ── 前処理（train_transformer.py と同一） ─────────────────────────

def preprocess(X):
    N, T, F = X.shape
    X = X.copy()
    left_x_idx  = [k * 6 + 0 for k in range(21)]
    right_x_idx = [k * 6 + 1 for k in range(21)]
    left_y_idx  = [k * 6 + 2 for k in range(21)]
    right_y_idx = [k * 6 + 3 for k in range(21)]
    X[:, :, left_x_idx]  -= X[:, :, [0]]
    X[:, :, left_y_idx]  -= X[:, :, [2]]
    X[:, :, right_x_idx] -= X[:, :, [1]]
    X[:, :, right_y_idx] -= X[:, :, [3]]

    X_2d    = X.reshape(N * T, F)
    scaler  = StandardScaler()
    X_2d    = scaler.fit_transform(X_2d)
    X       = X_2d.reshape(N, T, F).astype(np.float32)
    return X, F


# ── メイン ────────────────────────────────────────────────────────

def main():
    print("データ読み込み中...")
    X_raw = np.load(DATASET_X)
    y     = np.load(DATASET_Y)

    print("前処理中...")
    X, F = preprocess(X_raw)

    X_tensor = torch.tensor(X)
    y_tensor = torch.tensor(y)
    dataset  = TensorDataset(X_tensor, y_tensor)

    val_size   = int(len(dataset) * VAL_RATIO)
    train_size = len(dataset) - val_size
    generator  = torch.Generator().manual_seed(RANDOM_SEED)
    _, val_ds  = random_split(dataset, [train_size, val_size], generator=generator)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)
    print(f"検証サンプル数: {val_size}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"デバイス: {device}")

    model = SignTransformer(
        input_dim=F, d_model=D_MODEL, nhead=NHEAD,
        num_layers=NUM_LAYERS, dim_feedforward=DIM_FEEDFORWARD,
        dropout=DROPOUT, num_classes=NUM_CLASSES,
    ).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    print(f"モデルをロードしました: {MODEL_PATH}")

    all_preds, all_labels = [], []
    with torch.no_grad():
        for xb, yb in val_loader:
            xb = xb.to(device)
            preds = model(xb).argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(yb.numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    acc = (all_preds == all_labels).mean()
    print(f"\n検証精度: {acc:.4f} ({acc*100:.2f}%)")

    # ── 混同行列 ──────────────────────────────────────────────────
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(NUM_CLASSES)))

    fig, ax = plt.subplots(figsize=(20, 18))
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    tick_labels = [f"{i+1:02d}" for i in range(NUM_CLASSES)]
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(tick_labels, rotation=90, fontsize=7)
    ax.set_yticklabels(tick_labels, fontsize=7)
    ax.set_xlabel('予測クラス', fontsize=12)
    ax.set_ylabel('正解クラス', fontsize=12)
    ax.set_title(f'Confusion Matrix (val_acc={acc*100:.1f}%)', fontsize=14)

    plt.tight_layout()
    plt.savefig(OUTPUT_PNG, dpi=150)
    print(f"混同行列を保存しました: {OUTPUT_PNG}")

    # ── Top5 誤分類ペア ───────────────────────────────────────────
    cm_off = cm.copy()
    np.fill_diagonal(cm_off, 0)   # 正解を除く

    flat_idx = np.argsort(cm_off.ravel())[::-1][:5]
    print("\n=== 最も間違えやすいクラスペア Top5 ===")
    print(f"{'順位':>3}  {'正解':>8}  {'予測':>8}  {'誤分類数':>8}")
    print("-" * 38)
    for rank, idx in enumerate(flat_idx, 1):
        true_cls  = idx // NUM_CLASSES
        pred_cls  = idx  % NUM_CLASSES
        count     = cm_off[true_cls, pred_cls]
        true_name = f"クラス{true_cls+1:02d}"
        pred_name = f"クラス{pred_cls+1:02d}"
        print(f"{rank:>3}  {true_name:>8}  {pred_name:>8}  {count:>8}")

    # クラスごとの正答率ワースト10
    per_class_acc = cm.diagonal() / cm.sum(axis=1).clip(min=1)
    worst_idx = np.argsort(per_class_acc)[:10]
    print("\n=== クラス別正答率 ワースト10 ===")
    print(f"{'クラス':>8}  {'正答率':>8}  {'正解数':>6}  {'総数':>6}")
    print("-" * 36)
    for idx in worst_idx:
        total = cm.sum(axis=1)[idx]
        correct = cm[idx, idx]
        print(f"クラス{idx+1:02d}  {per_class_acc[idx]*100:>7.1f}%  {correct:>6}  {total:>6}")


if __name__ == '__main__':
    main()

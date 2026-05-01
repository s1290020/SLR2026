"""
train_transformer.py (0419版 / DWPose)
0401版と同一アーキテクチャ・ハイパーパラメータ。パスのみ変更。
入力: 0419/dataset_X.npy, 0419/dataset_y.npy
出力: 0419/sign_transformer_dwpose.pth
      0419/scaler_mean.npy, 0419/scaler_scale.npy
"""
import math, os, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler, random_split, TensorDataset
from sklearn.preprocessing import StandardScaler

BASE           = "/mnt/c/Users/s1290020/Desktop/202601/0419"
DATASET_X      = f"{BASE}/dataset_X.npy"
DATASET_Y      = f"{BASE}/dataset_y.npy"
MODEL_SAVE_PATH= f"{BASE}/sign_transformer_dwpose.pth"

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

# 0401版と同じ弱点クラス設定（公平な比較のため同一条件）
PER_CLASS_ACC = {
    24: 0.761, 5: 0.805, 62: 0.814, 22: 0.822, 73: 0.833,
    71: 0.839, 66: 0.841, 65: 0.843, 90: 0.845, 9: 0.846,
}
DEFAULT_ACC = 0.920
AUG_CLASSES = {idx for idx, acc in PER_CLASS_ACC.items() if acc <= 0.85}


class SignDataset(Dataset):
    def __init__(self, X, y, aug_classes=None, augment=False):
        self.X          = torch.tensor(X, dtype=torch.float32)
        self.y          = torch.tensor(y, dtype=torch.long)
        self.aug_classes= aug_classes or set()
        self.augment    = augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x = self.X[idx].clone()
        label = self.y[idx]
        if self.augment and int(label) in self.aug_classes:
            x = self._add_noise(x)
            x = self._time_stretch(x)
        return x, label

    @staticmethod
    def _add_noise(x, std=0.02):
        return x + torch.randn_like(x) * std

    @staticmethod
    def _time_stretch(x, rate_range=(0.9, 1.1)):
        T, Fdim = x.shape
        factor  = random.uniform(*rate_range)
        new_T   = max(1, int(T * factor))
        x_t     = x.t().unsqueeze(0)
        stretched = F.interpolate(x_t, size=new_T, mode='linear',
                                  align_corners=False).squeeze(0).t()
        result = torch.zeros(T, Fdim, dtype=x.dtype)
        if new_T >= T:
            start = (new_T - T) // 2
            result[:] = stretched[start: start + T]
        else:
            pad_l = (T - new_T) // 2
            result[:pad_l]             = stretched[0]
            result[pad_l: pad_l+new_T] = stretched
            result[pad_l + new_T:]     = stretched[-1]
        return result


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=500):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe       = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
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
            dropout=dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier  = nn.Linear(d_model, num_classes)

    def forward(self, x):
        x = self.input_proj(x)
        x = self.pos_enc(x)
        x = self.transformer(x)
        x = x.mean(dim=1)
        return self.classifier(x)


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


def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


def main():
    set_seed(SEED)
    print(f"乱数シード固定: {SEED}")

    X_raw = np.load(DATASET_X)
    y     = np.load(DATASET_Y)
    print(f"データセット: X={X_raw.shape}, y={y.shape}")
    print(f"クラス数: {len(np.unique(y))}")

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

    X_2d   = X.reshape(N * T, F)
    scaler = StandardScaler()
    X_2d   = scaler.fit_transform(X_2d)
    X      = X_2d.reshape(N, T, F).astype(np.float32)
    np.save(f"{BASE}/scaler_mean.npy",  scaler.mean_)
    np.save(f"{BASE}/scaler_scale.npy", scaler.scale_)

    dummy_ds   = TensorDataset(torch.arange(N))
    val_size   = int(N * VAL_RATIO)
    train_size = N - val_size
    generator  = torch.Generator().manual_seed(SEED)
    train_sub, val_sub = random_split(dummy_ds, [train_size, val_size], generator=generator)
    train_idx  = np.array(train_sub.indices)
    val_idx    = np.array(val_sub.indices)

    train_dataset = SignDataset(X[train_idx], y[train_idx], aug_classes=AUG_CLASSES, augment=True)
    val_dataset   = SignDataset(X[val_idx],   y[val_idx],   augment=False)
    print(f"学習: {len(train_dataset)}サンプル, 検証: {len(val_dataset)}サンプル")

    class_w  = np.array([1.0 / PER_CLASS_ACC.get(c, DEFAULT_ACC) for c in range(NUM_CLASSES)], dtype=np.float32)
    class_w /= class_w.max()
    sample_w = class_w[y[train_idx]]
    sampler  = WeightedRandomSampler(torch.tensor(sample_w, dtype=torch.float32),
                                     num_samples=len(train_dataset), replacement=True)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler,
                              num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=4, pin_memory=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"デバイス: {device}\n")

    model = SignTransformer(input_dim=F, d_model=D_MODEL, nhead=NHEAD,
                            num_layers=NUM_LAYERS, dim_feedforward=DIM_FEEDFORWARD,
                            dropout=DROPOUT, num_classes=NUM_CLASSES).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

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

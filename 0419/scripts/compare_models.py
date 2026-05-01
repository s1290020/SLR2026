"""
compare_models.py
AlphaPose版（0401）と DWPose版（0419）の精度を比較する。

各モデルを自分のval setで評価し、結果を並べて表示する。
"""
import math, os, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split
from sklearn.preprocessing import StandardScaler

SEED      = 42
VAL_RATIO = 0.2
BATCH_SIZE= 256
NUM_CLASSES = 100
D_MODEL = 256; NHEAD = 8; NUM_LAYERS = 6; DIM_FEEDFORWARD = 1024; DROPOUT = 0.1

ALPHAPOSE_X     = "/mnt/c/Users/s1290020/Desktop/202601/0401/dataset_X.npy"
ALPHAPOSE_Y     = "/mnt/c/Users/s1290020/Desktop/202601/0401/dataset_y.npy"
ALPHAPOSE_MODEL = "/mnt/c/Users/s1290020/Desktop/202601/0401/sign_transformer.pth"
ALPHAPOSE_MEAN  = "/mnt/c/Users/s1290020/Desktop/202601/0401/scaler_mean.npy"
ALPHAPOSE_SCALE = "/mnt/c/Users/s1290020/Desktop/202601/0401/scaler_scale.npy"

DWPOSE_X     = "/mnt/c/Users/s1290020/Desktop/202601/0419/dataset_X.npy"
DWPOSE_Y     = "/mnt/c/Users/s1290020/Desktop/202601/0419/dataset_y.npy"
DWPOSE_MODEL = "/mnt/c/Users/s1290020/Desktop/202601/0419/sign_transformer_dwpose.pth"
DWPOSE_MEAN  = "/mnt/c/Users/s1290020/Desktop/202601/0419/scaler_mean.npy"
DWPOSE_SCALE = "/mnt/c/Users/s1290020/Desktop/202601/0419/scaler_scale.npy"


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
        return self.dropout(x + self.pe[:, :x.size(1)])


class SignTransformer(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_proj  = nn.Linear(input_dim, D_MODEL)
        self.pos_enc     = PositionalEncoding(D_MODEL, DROPOUT)
        enc_layer        = nn.TransformerEncoderLayer(
            d_model=D_MODEL, nhead=NHEAD, dim_feedforward=DIM_FEEDFORWARD,
            dropout=DROPOUT, batch_first=True)
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=NUM_LAYERS)
        self.classifier  = nn.Linear(D_MODEL, NUM_CLASSES)

    def forward(self, x):
        x = self.input_proj(x)
        x = self.pos_enc(x)
        x = self.transformer(x)
        return self.classifier(x.mean(dim=1))


def preprocess(X_raw, scaler_mean, scaler_scale):
    N, T, F = X_raw.shape
    X = X_raw.copy()
    left_x  = [k*6+0 for k in range(21)]; right_x = [k*6+1 for k in range(21)]
    left_y  = [k*6+2 for k in range(21)]; right_y = [k*6+3 for k in range(21)]
    X[:,:,left_x]  -= X[:,:,[0]]; X[:,:,left_y]  -= X[:,:,[2]]
    X[:,:,right_x] -= X[:,:,[1]]; X[:,:,right_y] -= X[:,:,[3]]
    X_2d = X.reshape(N*T, F)
    X_2d = (X_2d - scaler_mean) / scaler_scale
    return X_2d.reshape(N, T, F).astype(np.float32)


def get_val_loader(X, y):
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    N = len(y)
    dummy    = TensorDataset(torch.arange(N))
    val_size = int(N * VAL_RATIO)
    generator= torch.Generator().manual_seed(SEED)
    _, val_sub = random_split(dummy, [N - val_size, val_size], generator=generator)
    val_idx  = np.array(val_sub.indices)
    Xv = torch.tensor(X[val_idx], dtype=torch.float32)
    yv = torch.tensor(y[val_idx], dtype=torch.long)
    return DataLoader(TensorDataset(Xv, yv), batch_size=BATCH_SIZE, shuffle=False)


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


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    results = {}

    for name, xp, yp, mp, meanp, scalep in [
        ("AlphaPose", ALPHAPOSE_X, ALPHAPOSE_Y, ALPHAPOSE_MODEL, ALPHAPOSE_MEAN, ALPHAPOSE_SCALE),
        ("DWPose",    DWPOSE_X,    DWPOSE_Y,    DWPOSE_MODEL,    DWPOSE_MEAN,    DWPOSE_SCALE),
    ]:
        print(f"\n--- {name} ---")
        X_raw = np.load(xp)
        y     = np.load(yp)
        mean  = np.load(meanp)
        scale = np.load(scalep)
        print(f"データ: {X_raw.shape}, クラス数: {len(np.unique(y))}")

        X      = preprocess(X_raw, mean, scale)
        loader = get_val_loader(X, y)

        model = SignTransformer(input_dim=X.shape[2]).to(device)
        model.load_state_dict(torch.load(mp, map_location=device))

        acc = evaluate(model, loader, device)
        results[name] = acc
        print(f"val_acc: {acc:.4f} ({acc*100:.2f}%)")

    print("\n" + "="*40)
    print("       精度比較結果")
    print("="*40)
    for name, acc in results.items():
        print(f"  {name:12s}: {acc*100:.2f}%")
    diff = results.get('DWPose', 0) - results.get('AlphaPose', 0)
    print(f"\n  差分 (DWPose - AlphaPose): {diff*100:+.2f}%")
    print("="*40)


if __name__ == '__main__':
    main()

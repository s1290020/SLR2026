"""
build_dataset.py  （Action Localization 版）

動画は「手が太ももにある待機時間」の中に「5回の手話動作」が含まれる長回し映像。
フレーム間の移動量（速度）信号からピークを検出し、各動作の開始〜終了を正確に
切り出して60フレームに正規化する。

入力 : processed_*_frames.npy    (n_frames, 126) float32
       processed_*_frame_ids.npy (n_frames,)     int32
出力 : dataset_X.npy  (N, TARGET_FRAMES, 126)
       dataset_y.npy  (N,)
"""
import numpy as np
import glob
import os
import re
import json
from scipy.signal import find_peaks

TARGET_FRAMES    = 60
TARGET_PEAKS     = 5      # 1動画あたりの動作回数
SMOOTH_WINDOW    = 15     # 移動量信号の平滑化ウィンドウ
PEAK_DISTANCE    = 80     # ピーク間の最小フレーム数
PEAK_PROMINENCE  = 0.05   # ピークの最小突出度（正規化後）
VALLEY_THRESHOLD = 0.15   # ピーク高さのこの割合以下を「待機」と判定
CHUNK_SIZE       = 2000

OUTPUT_X = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dataset_X.npy')
OUTPUT_Y = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dataset_y.npy')


def extract_label(base_name: str):
    m = re.search(r'_(\d{5})_', base_name)
    if m is None:
        return None
    class_num = int(m.group(1))
    if not (1 <= class_num <= 100):
        return None
    return class_num - 1


def smooth(signal: np.ndarray, window: int) -> np.ndarray:
    """中央移動平均で平滑化。"""
    kernel = np.ones(window) / window
    return np.convolve(signal, kernel, mode='same')


def detect_action_segments(frames: np.ndarray) -> list:
    """
    (n_frames, 126) から ACTION 区間 [(start_idx, end_idx), ...] を返す。
    インデックスは frames 配列のインデックス（行番号）。
    """
    if len(frames) < 2:
        return []

    # フレーム間の移動量（全特徴量の絶対差分の和）
    diff      = np.abs(np.diff(frames, axis=0)).sum(axis=1)   # (n_frames-1,)
    diff      = np.append(diff, diff[-1])                      # 長さ合わせ
    movement  = smooth(diff, SMOOTH_WINDOW)

    # 正規化（0〜1）
    mv_max = movement.max()
    if mv_max < 1e-8:
        return []
    movement_norm = movement / mv_max

    # ピーク検出
    peaks, props = find_peaks(
        movement_norm,
        distance   = PEAK_DISTANCE,
        prominence = PEAK_PROMINENCE,
    )

    if len(peaks) == 0:
        return []

    # ピークが多すぎる場合は prominence 上位 TARGET_PEAKS を採用
    if len(peaks) > TARGET_PEAKS:
        prom_order = np.argsort(props['prominences'])[::-1][:TARGET_PEAKS]
        peaks      = np.sort(peaks[prom_order])

    segments = []
    for peak_idx in peaks:
        peak_val  = movement_norm[peak_idx]
        threshold = peak_val * VALLEY_THRESHOLD

        # 動作開始: ピークから後ろに遡り threshold を下回る点
        start = peak_idx
        while start > 0 and movement_norm[start] > threshold:
            start -= 1

        # 動作終了: ピークから前に進み threshold を下回る点
        end = peak_idx
        while end < len(movement_norm) - 1 and movement_norm[end] > threshold:
            end += 1

        # 最低5フレームは確保
        if end - start < 5:
            start = max(0, peak_idx - 15)
            end   = min(len(frames) - 1, peak_idx + 15)

        segments.append((int(start), int(end)))

    return segments


def downsample(seg_frames: np.ndarray, target: int = TARGET_FRAMES) -> np.ndarray:
    """
    (n, F) → (target, F) に変換。
    n >= target : 等間隔ダウンサンプリング
    n <  target : 末尾フレームでパディング
    """
    n, F = seg_frames.shape
    if n == 0:
        return np.zeros((target, F), dtype=np.float32)
    if n >= target:
        idx = np.linspace(0, n - 1, target, dtype=int)
        return seg_frames[idx]
    else:
        result      = np.zeros((target, F), dtype=np.float32)
        result[:n]  = seg_frames
        result[n:]  = seg_frames[-1]
        return result


def iter_samples():
    all_npy = []
    for cam in ['FRONT', 'LEFT', 'RIGHT']:
        for pid in range(1, 12):
            folder = f'/mnt/d/{cam}/Word/{pid:02d}_results/json/'
            all_npy.extend(glob.glob(os.path.join(folder, 'processed_*_frames.npy')))

    print(f'frames.npy ファイル数: {len(all_npy)}')
    stats = {'total': 0, 'skipped': 0, 'peak_warn': 0}

    for npy_path in sorted(all_npy):
        base_name = os.path.splitext(os.path.basename(npy_path))[0]
        ids_path  = npy_path.replace('_frames.npy', '_frame_ids.npy')

        label = extract_label(base_name)
        if label is None:
            stats['skipped'] += 1
            continue
        if not os.path.exists(ids_path):
            stats['skipped'] += 1
            continue

        try:
            frames = np.load(npy_path).astype(np.float32)  # (n_frames, 126)
        except Exception as e:
            print(f'  エラー: {e}')
            stats['skipped'] += 1
            continue

        segments = detect_action_segments(frames)

        if len(segments) == 0:
            stats['skipped'] += 1
            continue

        if len(segments) != TARGET_PEAKS:
            stats['peak_warn'] += 1

        for seg_start, seg_end in segments:
            seg_frames = frames[seg_start: seg_end + 1]
            x          = downsample(seg_frames, TARGET_FRAMES)
            stats['total'] += 1
            yield x, label

    print(f"完了: {stats['total']} サンプル生成 "
          f"| スキップ: {stats['skipped']} "
          f"| ピーク数不一致: {stats['peak_warn']}")


def build_dataset():
    X_chunks, y_chunks = [], []
    buf_X, buf_y       = [], []
    total = 0

    for x, label in iter_samples():
        buf_X.append(x)
        buf_y.append(label)
        total += 1
        if len(buf_X) >= CHUNK_SIZE:
            X_chunks.append(np.array(buf_X, dtype=np.float32))
            y_chunks.append(np.array(buf_y, dtype=np.int64))
            buf_X, buf_y = [], []
            print(f'  チャンク保存: 累計 {total} サンプル')

    if buf_X:
        X_chunks.append(np.array(buf_X, dtype=np.float32))
        y_chunks.append(np.array(buf_y, dtype=np.int64))

    if not X_chunks:
        raise RuntimeError('サンプルが1件も生成されませんでした。パラメータを確認してください。')

    X = np.concatenate(X_chunks, axis=0)
    y = np.concatenate(y_chunks, axis=0)
    return X, y


# ── メイン ────────────────────────────────────────────────────────
print('--- Action Localization データセット構築開始 ---\n')

X, y = build_dataset()

np.save(OUTPUT_X, X)
np.save(OUTPUT_Y, y)

print(f'\n--- データセット構築完了 ---')
print(f'X shape  : {X.shape}  (サンプル数, フレーム数, 特徴量数)')
print(f'y shape  : {y.shape}')
print(f'クラス数 : {len(np.unique(y))}')
unique, counts = np.unique(y, return_counts=True)
print(f'クラス別サンプル数 min/max/mean: {counts.min()} / {counts.max()} / {counts.mean():.1f}')
print(f'保存先   : {OUTPUT_X}, {OUTPUT_Y}')

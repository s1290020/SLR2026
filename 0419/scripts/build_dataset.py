"""
build_dataset.py (0419版)
0401の build_dataset.py と同じ処理（action localization）。
入力: 0419/output/npy/{CAM}/processed_*_frames.npy
出力: 0419/dataset_X.npy
      0419/dataset_y.npy
"""
import numpy as np
import glob
import os
import re
from scipy.signal import find_peaks

BASE          = "/mnt/c/Users/s1290020/Desktop/202601/0419"
NP_BASE       = f"{BASE}/output/npy"
OUTPUT_X      = f"{BASE}/dataset_X.npy"
OUTPUT_Y      = f"{BASE}/dataset_y.npy"

TARGET_FRAMES   = 60
TARGET_PEAKS    = 5
SMOOTH_WINDOW   = 15
PEAK_DISTANCE   = 80
PEAK_PROMINENCE = 0.05
VALLEY_THRESHOLD= 0.15
CHUNK_SIZE      = 2000


def extract_label(base_name: str):
    m = re.search(r'_(\d{5})_', base_name)
    if m is None:
        return None
    class_num = int(m.group(1))
    if not (1 <= class_num <= 100):
        return None
    return class_num - 1


def smooth(signal, window):
    kernel = np.ones(window) / window
    return np.convolve(signal, kernel, mode='same')


def detect_action_segments(frames):
    if len(frames) < 2:
        return []
    diff     = np.abs(np.diff(frames, axis=0)).sum(axis=1)
    diff     = np.append(diff, diff[-1])
    movement = smooth(diff, SMOOTH_WINDOW)
    mv_max   = movement.max()
    if mv_max < 1e-8:
        return []
    movement_norm = movement / mv_max
    peaks, props  = find_peaks(movement_norm,
                               distance=PEAK_DISTANCE,
                               prominence=PEAK_PROMINENCE)
    if len(peaks) == 0:
        return []
    if len(peaks) > TARGET_PEAKS:
        prom_order = np.argsort(props['prominences'])[::-1][:TARGET_PEAKS]
        peaks      = np.sort(peaks[prom_order])
    segments = []
    for peak_idx in peaks:
        peak_val  = movement_norm[peak_idx]
        threshold = peak_val * VALLEY_THRESHOLD
        start = peak_idx
        while start > 0 and movement_norm[start] > threshold:
            start -= 1
        end = peak_idx
        while end < len(movement_norm) - 1 and movement_norm[end] > threshold:
            end += 1
        if end - start < 5:
            start = max(0, peak_idx - 15)
            end   = min(len(frames) - 1, peak_idx + 15)
        segments.append((int(start), int(end)))
    return segments


def downsample(seg_frames, target=TARGET_FRAMES):
    n, F = seg_frames.shape
    if n == 0:
        return np.zeros((target, F), dtype=np.float32)
    if n >= target:
        idx = np.linspace(0, n - 1, target, dtype=int)
        return seg_frames[idx]
    else:
        result     = np.zeros((target, F), dtype=np.float32)
        result[:n] = seg_frames
        result[n:] = seg_frames[-1]
        return result


def iter_samples():
    all_npy = []
    for cam in ['FRONT', 'LEFT', 'RIGHT']:
        all_npy.extend(glob.glob(f"{NP_BASE}/{cam}/processed_*_frames.npy"))

    print(f'frames.npy ファイル数: {len(all_npy)}')
    stats = {'total': 0, 'skipped': 0, 'peak_warn': 0}

    for npy_path in sorted(all_npy):
        base_name = os.path.splitext(os.path.basename(npy_path))[0]
        ids_path  = npy_path.replace('_frames.npy', '_frame_ids.npy')
        label     = extract_label(base_name)
        if label is None or not os.path.exists(ids_path):
            stats['skipped'] += 1
            continue
        try:
            frames = np.load(npy_path).astype(np.float32)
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


def main():
    print('--- Action Localization データセット構築開始 ---\n')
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
        raise RuntimeError('サンプルが1件も生成されませんでした。')

    X = np.concatenate(X_chunks, axis=0)
    y = np.concatenate(y_chunks, axis=0)

    np.save(OUTPUT_X, X)
    np.save(OUTPUT_Y, y)
    print(f'\n--- 完了 ---')
    print(f'X shape: {X.shape}')
    print(f'y shape: {y.shape}')
    print(f'クラス数: {len(np.unique(y))}')
    unique, counts = np.unique(y, return_counts=True)
    print(f'クラス別サンプル数 min/max/mean: {counts.min()} / {counts.max()} / {counts.mean():.1f}')


if __name__ == '__main__':
    main()

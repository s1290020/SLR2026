"""
segment_extractor.py
各動画のCSVから手の動きピークを検出し、5回のポーズ区間を自動検出する。
全カメラ・全参加者を一括処理し、結果は detected_segments.json に保存される。
"""
import pandas as pd
import numpy as np
import glob
import os
import json
from scipy.signal import find_peaks

OUTPUT_SEGMENTS_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 'detected_segments.json'
)

# ピーク検出パラメータ
SMOOTH_WINDOW    = 30
PEAK_DISTANCE    = 200
PEAK_PROMINENCE  = 0.1
SEGMENT_HALF_WIDTH = 250
TARGET_PEAKS     = 5


def detect_segments(csv_path: str) -> list[tuple[int, int]] | None:
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"  エラー: CSVを読み込めません ({e})")
        return None

    feature_cols = [col for col in df.columns if col not in ('frame', 'hand', 'hand_id')]
    if not feature_cols:
        print("  エラー: 特徴量カラムが見つかりません")
        return None

    df = df.drop_duplicates(subset=['frame', 'hand'], keep='first')
    df_pivoted = df.pivot(index='frame', columns='hand', values=feature_cols)
    df_pivoted.columns = [f"{c[1]}_{c[0]}" for c in df_pivoted.columns]
    df_pivoted = df_pivoted.ffill().bfill().fillna(0)

    movement = df_pivoted.diff().abs().sum(axis=1).fillna(0)
    movement_smooth = movement.rolling(window=SMOOTH_WINDOW, center=True).mean().fillna(0)

    peaks, _ = find_peaks(
        movement_smooth.values,
        distance=PEAK_DISTANCE,
        prominence=PEAK_PROMINENCE,
    )

    if len(peaks) != TARGET_PEAKS:
        print(f"  警告: {len(peaks)}個のピークを検出 (期待値: {TARGET_PEAKS})")
        if len(peaks) == 0:
            return None

    frame_ids = movement_smooth.index.values
    n_frames  = int(frame_ids[-1])
    segments  = []
    for peak_idx in peaks:
        peak_frame = int(frame_ids[peak_idx])
        start = max(0, peak_frame - SEGMENT_HALF_WIDTH)
        end   = min(n_frames, peak_frame + SEGMENT_HALF_WIDTH)
        segments.append((int(start), int(end)))

    return segments


# --- メイン処理 ---
all_targets = []
for cam in ['FRONT', 'LEFT', 'RIGHT']:
    for pid in range(1, 12):
        folder = f"/mnt/d/{cam}/Word/{pid:02d}_results/json/"
        if os.path.isdir(folder):
            all_targets.append((cam, f"{pid:02d}", folder))

print(f"処理対象: {len(all_targets)} フォルダ\n")

results = {}
total_success = total_warning = total_fail = 0

for cam, pid, folder in all_targets:
    csv_files = sorted(glob.glob(os.path.join(folder, 'hand_landmarks_*.csv')))
    if not csv_files:
        print(f"[{cam}/{pid}] CSVなし、スキップ")
        continue

    print(f"[{cam}/{pid}]  {len(csv_files)}件")
    for csv_file in csv_files:
        base_name = os.path.splitext(os.path.basename(csv_file))[0]
        key = f"processed_{base_name}_windows_flat"

        segments = detect_segments(csv_file)
        if segments is None:
            total_fail += 1
            continue

        results[key] = segments
        n = len(segments)
        if n == TARGET_PEAKS:
            total_success += 1
        else:
            print(f"  ⚠️  {os.path.basename(csv_file)}: {n}個")
            total_warning += 1
            total_success += 1

with open(OUTPUT_SEGMENTS_PATH, 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

total = total_success + total_fail
print(f"\n--- 完了 ---")
print(f"成功: {total_success}/{total}  警告(ピーク数不一致): {total_warning}  失敗: {total_fail}")
print(f"結果を {OUTPUT_SEGMENTS_PATH} に保存しました")

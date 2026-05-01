"""
pivot_all_csv.py  （リファクタリング版）
スライディングウィンドウを廃止し、動画1本分の全フレームをそのまま保存する。

出力（動画1本につき2ファイル）:
  processed_{base}_frames.npy      — shape (n_frames, 126) float32
  processed_{base}_frame_ids.npy   — shape (n_frames,)   int32  (実フレームID)

build_dataset.py がこれを読み、セグメント区間を切り出してダウンサンプリングする。
"""
import pandas as pd
import numpy as np
import glob
import os

CAMERAS = ['FRONT', 'LEFT', 'RIGHT']
PIDS    = range(1, 12)


def process_csv(csv_path: str):
    base_name  = os.path.splitext(os.path.basename(csv_path))[0]
    output_dir = os.path.dirname(csv_path)
    out_frames  = os.path.join(output_dir, f'processed_{base_name}_frames.npy')
    out_ids     = os.path.join(output_dir, f'processed_{base_name}_frame_ids.npy')

    if os.path.exists(out_frames) and os.path.exists(out_ids):
        print(f'  スキップ (既存): {base_name}')
        return

    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f'  エラー (CSV読込失敗): {e}')
        return

    feature_cols = df.columns.drop(['frame', 'hand', 'hand_id'], errors='ignore')
    if feature_cols.empty:
        print(f'  エラー: 特徴量カラムなし')
        return

    df = df.drop_duplicates(subset=['frame', 'hand'], keep='first')

    try:
        df_pivoted = df.pivot(index='frame', columns='hand', values=feature_cols)
    except Exception as e:
        print(f'  エラー (pivot失敗): {e}')
        return

    df_pivoted.columns = [f'{col[1]}_{col[0]}' for col in df_pivoted.columns]
    df_pivoted = df_pivoted.ffill().bfill().fillna(0)

    frame_ids    = df_pivoted.index.values.astype(np.int32)   # 実フレームID
    feature_array= df_pivoted.values.astype(np.float32)       # (n_frames, 126)

    np.save(out_frames, feature_array)
    np.save(out_ids,    frame_ids)
    print(f'  保存: {base_name}  shape={feature_array.shape}')


# ── メイン ────────────────────────────────────────────────────────
all_targets = []
for cam in CAMERAS:
    for pid in PIDS:
        folder = f'/mnt/d/{cam}/Word/{pid:02d}_results/json/'
        if os.path.isdir(folder):
            all_targets.append((cam, f'{pid:02d}', folder))

print(f'処理対象: {len(all_targets)} フォルダ\n')

total_done = total_skip = 0
for cam, pid, folder in all_targets:
    csv_files = sorted(glob.glob(os.path.join(folder, 'hand_landmarks_*.csv')))
    if not csv_files:
        print(f'[{cam}/{pid}] CSVなし、スキップ')
        continue
    print(f'[{cam}/{pid}]  {len(csv_files)} 件')
    for csv_file in csv_files:
        process_csv(csv_file)

print('\n--- 全フォルダ完了 ---')

"""
pivot_csv.py  (0419版)
0401の pivot_all_csv.py と同じ処理。
入力: 0419/output/csv/{CAM}/{pid}_{class_id}.csv
出力: 0419/output/npy/{CAM}/processed_{pid}_{class_id}_frames.npy
      0419/output/npy/{CAM}/processed_{pid}_{class_id}_frame_ids.npy
"""
import pandas as pd
import numpy as np
import glob
import os

BASE     = "/mnt/c/Users/s1290020/Desktop/202601/0419"
IN_BASE  = f"{BASE}/output/csv"
OUT_BASE = f"{BASE}/output/npy"
CAMERAS  = ['FRONT', 'LEFT', 'RIGHT']


def process_csv(csv_path: str, out_dir: str):
    base_name = os.path.splitext(os.path.basename(csv_path))[0]  # 例: 01_00001
    out_frames = os.path.join(out_dir, f'processed_{base_name}_frames.npy')
    out_ids    = os.path.join(out_dir, f'processed_{base_name}_frame_ids.npy')

    if os.path.exists(out_frames) and os.path.exists(out_ids):
        return 'skip'

    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f'  エラー (CSV読込失敗): {e}')
        return 'error'

    feature_cols = df.columns.drop(['frame', 'hand', 'hand_id'], errors='ignore')
    if feature_cols.empty:
        return 'error'

    df = df.drop_duplicates(subset=['frame', 'hand'], keep='first')

    try:
        df_pivoted = df.pivot(index='frame', columns='hand', values=feature_cols)
    except Exception as e:
        print(f'  エラー (pivot失敗): {e}')
        return 'error'

    df_pivoted.columns = [f'{col[1]}_{col[0]}' for col in df_pivoted.columns]
    df_pivoted = df_pivoted.ffill().bfill().fillna(0)

    frame_ids     = df_pivoted.index.values.astype(np.int32)
    feature_array = df_pivoted.values.astype(np.float32)

    np.save(out_frames, feature_array)
    np.save(out_ids,    frame_ids)
    return 'ok'


def main():
    total = done = skip = error = 0
    for cam in CAMERAS:
        in_dir  = f"{IN_BASE}/{cam}"
        out_dir = f"{OUT_BASE}/{cam}"
        os.makedirs(out_dir, exist_ok=True)

        csv_files = sorted(glob.glob(f"{in_dir}/*.csv"))
        print(f"[{cam}] {len(csv_files)} 件")

        for csv_path in csv_files:
            total += 1
            result = process_csv(csv_path, out_dir)
            if result == 'ok':
                done += 1
            elif result == 'skip':
                skip += 1
            else:
                error += 1
                print(f"  エラー: {csv_path}")

        if total % 100 == 0 or cam == 'RIGHT':
            print(f"  進捗: {done+skip}/{total} 完了")

    print(f"\n完了: {done}件 / スキップ: {skip}件 / エラー: {error}件")


if __name__ == '__main__':
    main()

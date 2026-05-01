"""
dwpose_json_to_csv.py
DWPoseのJSONを、0401側の pivot_all_csv.py / build_dataset.py と互換のCSVに変換する。

出力CSVの列順（jsontocsv.py と同じ形式）:
  frame, hand, hand_id, x_0, y_0, z_0, x_1, y_1, z_1, ..., x_20, y_20, z_20

pivot後に 126列 (Left_x_k, Right_x_k, Left_y_k, Right_y_k, Left_z_k, Right_z_k) × 21点 になる。
z座標はDWPoseが2D推定のため 0.0 固定（AlphaPoseも同様だった）。

座標は動画幅・高さで正規化 (0〜1) する。
"""
import os
import json
import csv
import glob
import sys

BASE     = "/mnt/c/Users/s1290020/Desktop/202601/0419"
IN_BASE  = f"{BASE}/output/json"
OUT_BASE = f"{BASE}/output/csv"

# 動画解像度（jsontocsv.py と同じ値）
VIDEO_WIDTH  = 1280
VIDEO_HEIGHT = 1280

MIN_SCORE = 0.1   # この信頼度以下の手はスキップ
NUM_KPS   = 21


HEADER = ['frame', 'hand', 'hand_id']
for i in range(NUM_KPS):
    HEADER += [f'x_{i}', f'y_{i}', f'z_{i}']


def convert_json_to_csv(json_path: str, out_path: str):
    try:
        with open(json_path) as f:
            data = json.load(f)
    except Exception as e:
        print(f"  JSONエラー スキップ: {os.path.basename(json_path)} ({e})")
        return False

    rows = []
    for frame_data in data['keypoints']:
        fid = frame_data['frame_id']

        for side, kps in [('Left', frame_data['left_hand']),
                          ('Right', frame_data['right_hand'])]:
            # 信頼度の合計で有効な手かチェック
            total_score = sum(kp[2] for kp in kps)
            if total_score < MIN_SCORE:
                continue

            row = [fid, side, f'person0_{side}']
            for kp in kps:
                x = kp[0] / VIDEO_WIDTH
                y = kp[1] / VIDEO_HEIGHT
                row.extend([x, y, 0.0])
            rows.append(row)

    if not rows:
        return False

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        writer.writerows(rows)
    return True


def main():
    test_mode = len(sys.argv) > 1 and sys.argv[1] == '--test'

    json_files = []
    for cam in ['FRONT', 'LEFT', 'RIGHT']:
        json_files += sorted(glob.glob(f"{IN_BASE}/{cam}/*.json"))

    if test_mode:
        json_files = json_files[:1]
        print(f"[TEST MODE] 1ファイルのみ: {json_files[0]}")

    total = len(json_files)
    done = skip = 0
    print(f"変換対象: {total} ファイル")

    for i, json_path in enumerate(json_files, 1):
        # パス: IN_BASE/{CAM}/{pid}_{class}.json → OUT_BASE/{CAM}/{pid}_{class}.csv
        rel = os.path.relpath(json_path, IN_BASE)            # FRONT/01_00001.json
        cam = rel.split('/')[0]
        base = os.path.splitext(os.path.basename(rel))[0]    # 01_00001
        out_path = f"{OUT_BASE}/{cam}/{base}.csv"

        if os.path.exists(out_path):
            skip += 1
            continue

        ok = convert_json_to_csv(json_path, out_path)
        if ok:
            done += 1
            if test_mode or i % 100 == 0:
                print(f"  [{i:4d}/{total}] OK  {rel}")
        else:
            print(f"  [{i:4d}/{total}] EMPTY (スキップ) {rel}")

    print(f"\n変換完了: {done}件 / スキップ(既存): {skip}件")


if __name__ == '__main__':
    main()

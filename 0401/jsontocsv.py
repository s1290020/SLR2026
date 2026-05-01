import json
import csv
import os
from collections import defaultdict

def convert_alphapose_json_to_csv(json_path, video_width, video_height, output_csv_path):
    # (この関数の内容は元のコードと同じです)
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"エラー: JSONファイルが見つかりません: {json_path}")
        return
    except json.JSONDecodeError:
        print(f"エラー: JSONファイルが空か、破損しています: {json_path}")
        return

    LEFT_HAND_START_IDX = 94
    RIGHT_HAND_START_IDX = 115
    NUM_HAND_KEYPOINTS = 21
    MIN_CONFIDENCE = 0.1

    header = ['frame', 'hand', 'hand_id']
    for i in range(NUM_HAND_KEYPOINTS):
        header += [f'x_{i}', f'y_{i}', f'z_{i}']

    frames_data = defaultdict(list)
    if not isinstance(data, list):
        print("エラー: JSONデータが予期したリスト形式ではありません。")
        return

    for person_data in data:
        if 'image_id' not in person_data or 'keypoints' not in person_data:
            print("警告: 予期しないデータ形式をスキップします。")
            continue

        frame_id_str = os.path.splitext(person_data['image_id'])[0]
        try:
            frames_data[int(frame_id_str)].append(person_data)
        except ValueError:
            print(f"警告: 不正なフレームID '{frame_id_str}' をスキップします。")
            continue

    with open(output_csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)

        total_rows_written = 0

        for frame_id in sorted(frames_data.keys()):
            persons_in_frame = frames_data[frame_id]

            for i, person_data in enumerate(persons_in_frame):
                keypoints = person_data['keypoints']
                if len(keypoints) < (RIGHT_HAND_START_IDX + NUM_HAND_KEYPOINTS) * 3:
                    continue

                for side, start_idx in [('Left', LEFT_HAND_START_IDX), ('Right', RIGHT_HAND_START_IDX)]:
                    hand_kps = keypoints[start_idx*3 : (start_idx + NUM_HAND_KEYPOINTS)*3]
                    if sum(hand_kps[2::3]) > MIN_CONFIDENCE:
                        row_data = [frame_id, side, f'person{i}_{side}']
                        for j in range(NUM_HAND_KEYPOINTS):
                            x = hand_kps[j*3] / video_width
                            y = hand_kps[j*3+1] / video_height
                            row_data.extend([x, y, 0.0])
                        writer.writerow(row_data)
                        total_rows_written += 1

        if total_rows_written > 0:
            print(f"✅ 処理完了！ {total_rows_written} 件のデータを {output_csv_path} に保存しました。")
        else:
            print(f"❌ 処理は完了しましたが、書き込むデータが見つかりませんでした。")

def process_folder(input_folder, video_width, video_height):
    for filename in os.listdir(input_folder):
        if filename.endswith('.json'):
            json_path = os.path.join(input_folder, filename)
            # 出力ファイル名を変更
            output_csv_path = os.path.join(input_folder, f"hand_landmarks_alphapose_{os.path.splitext(filename)[0]}_right.csv")
            convert_alphapose_json_to_csv(json_path, video_width, video_height, output_csv_path)

if __name__ == '__main__':
    VIDEO_WIDTH  = 1280
    VIDEO_HEIGHT = 1280

    targets = []
    for cam in ['FRONT', 'LEFT', 'RIGHT']:
        for pid in range(1, 12):
            folder = f"/mnt/d/{cam}/Word/{pid:02d}_results/json/"
            if os.path.isdir(folder):
                targets.append((cam, f"{pid:02d}", folder))

    print(f"処理対象: {len(targets)} フォルダ")
    for cam, pid, folder in targets:
        print(f"\n[{cam}/{pid}]  {folder}")
        process_folder(folder, VIDEO_WIDTH, VIDEO_HEIGHT)
    print("\n--- 全フォルダ完了 ---")

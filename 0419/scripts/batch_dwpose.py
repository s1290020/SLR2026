"""
batch_dwpose.py
RTMPose-L wholebody で全3,300本の手話動画からキーポイントを抽出してJSONに保存する。

出力: 0419/output/json/{CAM}/{pid}_{class_id}.json
形式:
  {
    "video": "FRONT/01/01_00001.MP4",
    "num_frames": 1700,
    "keypoints": [
      {"frame_id": 0, "body": [[x,y,s]×6], "left_hand": [[x,y,s]×21], "right_hand": [[x,y,s]×21]},
      ...
    ]
  }

COCO-WholeBody 133点のインデックス:
  0-16:   body (COCO 17点)
  17-22:  foot (6点)
  23-90:  face (68点)
  91-111: left_hand (21点)
  112-132: right_hand (21点)

body上半身 6点 (index):
  5=左肩, 6=右肩, 7=左肘, 8=右肘, 9=左手首, 10=右手首
"""
import os
import sys
import json
import time
import cv2
import numpy as np
import threading
import queue

# --- パス設定 ---
BASE       = "/mnt/c/Users/s1290020/Desktop/202601/0419"
MODEL_CFG  = f"{BASE}/models/rtmpose-l_8xb64-270e_coco-wholebody-256x192.py"
MODEL_CKPT = f"{BASE}/models/rtmpose-l_simcc-coco-wholebody_pt-aic-coco_270e-256x192-6f206314_20230124.pth"
OUT_BASE   = f"{BASE}/output/json"
ERR_LOG    = f"{BASE}/output/error_log.txt"
DEVICE     = "cuda"

# キーポイントインデックス
BODY_IDXS      = [5, 6, 7, 8, 9, 10]   # 左右肩・肘・手首
LEFT_HAND_IDXS = list(range(91, 112))   # 21点
RIGHT_HAND_IDXS= list(range(112, 133))  # 21点

# 処理対象
CAMERAS = ['FRONT', 'LEFT', 'RIGHT']
PIDS    = [f"{i:02d}" for i in range(1, 12)]

# テストモード: 1本だけ実行する場合は True
TEST_MODE = len(sys.argv) > 1 and sys.argv[1] == '--test'

def build_targets():
    targets = []
    for cam in CAMERAS:
        for pid in PIDS:
            for cid in range(1, 101):
                class_str = f"{cid:05d}"
                video_path = f"/mnt/d/{cam}/Word/{pid}/{pid}_{class_str}.MP4"
                out_path   = f"{OUT_BASE}/{cam}/{pid}_{class_str}.json"
                if os.path.exists(video_path):
                    targets.append((cam, pid, class_str, video_path, out_path))
    return targets


def extract_keypoints(kpts, scores, idxs):
    """指定インデックスの [[x, y, score], ...] を返す"""
    result = []
    for i in idxs:
        result.append([float(kpts[i][0]), float(kpts[i][1]), float(scores[i])])
    return result


PREFETCH_SIZE = 8   # キューに先読みするフレーム数


def _frame_reader(cap, q):
    """別スレッドで動画フレームを先読みしてキューに積む"""
    frame_id = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            q.put(None)  # 終端シグナル
            break
        q.put((frame_id, frame))
        frame_id += 1


def process_video(cam, pid, class_str, video_path, out_path, pose_model):
    from mmpose.apis import inference_topdown

    if os.path.exists(out_path):
        return 'skip', 0

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 'error', 0

    # プリフェッチスレッド起動
    q = queue.Queue(maxsize=PREFETCH_SIZE)
    t = threading.Thread(target=_frame_reader, args=(cap, q), daemon=True)
    t.start()

    frame_results = []
    frame_id = 0

    while True:
        item = q.get()
        if item is None:
            break
        frame_id, frame = item

        h, w = frame.shape[:2]
        bbox = np.array([[0, 0, w, h]])

        try:
            result = inference_topdown(pose_model, frame, bbox)
        except Exception:
            continue

        if result and len(result) > 0 and result[0].pred_instances is not None:
            kpts   = result[0].pred_instances.keypoints[0]
            scores = result[0].pred_instances.keypoint_scores[0]

            frame_results.append({
                "frame_id":   frame_id,
                "body":       extract_keypoints(kpts, scores, BODY_IDXS),
                "left_hand":  extract_keypoints(kpts, scores, LEFT_HAND_IDXS),
                "right_hand": extract_keypoints(kpts, scores, RIGHT_HAND_IDXS),
            })

    t.join()
    cap.release()
    frame_id += 1  # 総フレーム数

    output = {
        "video":      f"{cam}/{pid}/{pid}_{class_str}.MP4",
        "num_frames": frame_id,
        "keypoints":  frame_results,
    }

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(output, f)

    return 'ok', frame_id


def main():
    # モデルロード
    print("RTMPose-L wholebody モデルをロード中...")
    from mmpose.apis import init_model
    pose_model = init_model(MODEL_CFG, MODEL_CKPT, device=DEVICE)
    print("ロード完了\n")

    targets = build_targets()
    if TEST_MODE:
        targets = targets[:1]
        print(f"[TEST MODE] 1本のみ実行: {targets[0][3]}")
    else:
        print(f"処理対象: {len(targets)} 本")

    total = len(targets)
    done = skip = error = 0
    start_all = time.time()

    with open(ERR_LOG, 'a') as err_f:
        for i, (cam, pid, class_str, video_path, out_path) in enumerate(targets, 1):
            t0 = time.time()
            status, n_frames = process_video(cam, pid, class_str, video_path, out_path, pose_model)
            elapsed = time.time() - t0

            if status == 'skip':
                skip += 1
                print(f"  [{i:4d}/{total}] SKIP  {cam}/{pid}/{pid}_{class_str}.MP4")
            elif status == 'error':
                error += 1
                msg = f"{cam}/{pid}/{pid}_{class_str}.MP4"
                err_f.write(msg + "\n")
                print(f"  [{i:4d}/{total}] ERROR {msg}")
            else:
                done += 1
                fps = n_frames / elapsed if elapsed > 0 else 0
                elapsed_all = time.time() - start_all
                remaining = (total - i) * (elapsed_all / i) if i > 0 else 0
                print(f"  [{i:4d}/{total}] OK    {cam}/{pid}/{pid}_{class_str}.MP4"
                      f"  {n_frames}frames  {elapsed:.1f}s  {fps:.0f}fps"
                      f"  残り約{remaining/60:.0f}分")

    print(f"\n完了: {done}本 / スキップ: {skip}本 / エラー: {error}本")
    print(f"合計時間: {(time.time()-start_all)/3600:.1f}時間")


if __name__ == '__main__':
    main()

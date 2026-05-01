"""
gen_labelstudio_tasks.py
Label Studio インポート用 JSON を生成する。

事前アノテーション: DWPoseの手キーポイント（21点×両手）
  → ずれている点だけ直すワークフロー

出力: 0419/annotation_work/labelstudio_tasks.json
      → Label Studio で "Import" してそのまま使える

使い方:
  python gen_labelstudio_tasks.py --cam FRONT --pid_list 11 --cid_range 1 100
  python gen_labelstudio_tasks.py --test    ← 5クラスのみ
"""
import argparse, os, json, glob
import numpy as np
from scipy.signal import find_peaks

BASE      = "/mnt/c/Users/s1290020/Desktop/202601/0419"
JSON_BASE = f"{BASE}/output/json"
OUT_BASE  = f"{BASE}/annotation_work"

# Label Studio の画像パスは file:// または http:// で指定
# ローカルファイルの場合は絶対パスを file:// に変換
FRAME_DIR = f"{OUT_BASE}/frames"

# 手のキーポイント名（21点）
HAND_KP_NAMES = [
    "wrist",
    "thumb_cmc","thumb_mcp","thumb_ip","thumb_tip",
    "index_mcp","index_pip","index_dip","index_tip",
    "middle_mcp","middle_pip","middle_dip","middle_tip",
    "ring_mcp","ring_pip","ring_dip","ring_tip",
    "pinky_mcp","pinky_pip","pinky_dip","pinky_tip",
]

# 色（Left=緑, Right=橙）
SIDE_COLOR = {"Left": "#00FF00", "Right": "#FF8000"}

IMG_W = 1920
IMG_H = 1080


def get_peak_frames(json_path, n_peaks=3):
    with open(json_path) as f:
        data = json.load(f)
    kps = data['keypoints']
    if len(kps) <= n_peaks:
        return [k['frame_id'] for k in kps]

    scores, fids = [], []
    for fd in kps:
        lh = sum(k[2] for k in fd['left_hand'])
        rh = sum(k[2] for k in fd['right_hand'])
        scores.append(lh + rh)
        fids.append(fd['frame_id'])

    diff = np.abs(np.diff(scores, prepend=scores[0]))
    if diff.max() > 0:
        diff = diff / diff.max()
    peaks, _ = find_peaks(diff, distance=30, prominence=0.05)
    if len(peaks) == 0:
        idxs = np.linspace(0, len(fids)-1, n_peaks, dtype=int)
        return [fids[i] for i in idxs]
    top = np.argsort(diff[peaks])[::-1][:n_peaks]
    return [fids[peaks[i]] for i in sorted(top)]


def kp_to_ls_result(kp_list, side, img_w=IMG_W, img_h=IMG_H):
    """DWPoseのキーポイントリストをLabel Studio result形式に変換"""
    results = []
    for idx, kp in enumerate(kp_list):
        x_px, y_px, score = kp[0], kp[1], kp[2]
        if score < 0.05:
            continue  # 信頼度が極端に低い点はスキップ
        # Label Studio は % 単位
        x_pct = x_px / img_w * 100
        y_pct = y_px / img_h * 100
        kp_name = HAND_KP_NAMES[idx] if idx < len(HAND_KP_NAMES) else f"kp_{idx}"
        label   = f"{side}_{kp_name}"

        results.append({
            "id": f"{side}_{idx}",
            "type": "keypointlabels",
            "value": {
                "x": round(x_pct, 4),
                "y": round(y_pct, 4),
                "width": 1.2,   # 点サイズ（%）
                "keypointlabels": [label]
            },
            "to_name": "image",
            "from_name": "kp",
            "score": round(score, 3)
        })
    return results


def make_task(img_name, frame_data, img_w=IMG_W, img_h=IMG_H):
    """1フレーム分のLabel Studioタスクを作る"""
    img_path = f"file://{FRAME_DIR}/{img_name}"

    pre_results = []
    if frame_data:
        pre_results += kp_to_ls_result(frame_data['left_hand'],  "Left",  img_w, img_h)
        pre_results += kp_to_ls_result(frame_data['right_hand'], "Right", img_w, img_h)

    task = {
        "data": {
            "image":  img_path,
            "width":  img_w,
            "height": img_h
        },
        "predictions": [
            {
                "model_version": "DWPose_v1",
                "score": 0.5,
                "result": pre_results
            }
        ] if pre_results else []
    }
    return task


def extract_frame(video_path, frame_id):
    import cv2
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
    ret, frame = cap.read()
    cap.release()
    return frame if ret else None


def main():
    import cv2
    parser = argparse.ArgumentParser()
    parser.add_argument('--cam',         default='FRONT', choices=['FRONT','LEFT','RIGHT'])
    parser.add_argument('--pid_list',    nargs='+', type=int, default=[11])
    parser.add_argument('--cid_range',   nargs=2, type=int, default=[1, 100])
    parser.add_argument('--n_per_class', type=int, default=3)
    parser.add_argument('--test',        action='store_true')
    args = parser.parse_args()

    os.makedirs(OUT_BASE,  exist_ok=True)
    os.makedirs(FRAME_DIR, exist_ok=True)

    tasks = []
    done = skip = extracted = 0

    for pid in args.pid_list:
        c_start, c_end = args.cid_range
        if args.test:
            c_end = min(c_start + 4, c_end)

        for cid in range(c_start, c_end + 1):
            json_path  = f"{JSON_BASE}/{args.cam}/{pid:02d}_{cid:05d}.json"
            video_path = f"/mnt/d/{args.cam}/Word/{pid:02d}/{pid:02d}_{cid:05d}.MP4"
            if not os.path.exists(json_path):
                skip += 1
                continue

            peak_fids = get_peak_frames(json_path, args.n_per_class)

            with open(json_path) as f:
                all_frames = {fd['frame_id']: fd for fd in json.load(f)['keypoints']}

            for fid in peak_fids:
                img_name   = f"p{pid:02d}_c{cid:05d}_{args.cam}_f{fid:04d}.jpg"
                img_path   = f"{FRAME_DIR}/{img_name}"
                frame_data = all_frames.get(fid)

                # フレームが未抽出なら動画から取り出す
                if not os.path.exists(img_path):
                    if os.path.exists(video_path):
                        frame = extract_frame(video_path, fid)
                        if frame is not None:
                            cv2.imwrite(img_path, frame)
                            extracted += 1
                    # 動画なくてもタスクには含める（後で画像を手動で置く場合）

                task = make_task(img_name, frame_data)
                tasks.append(task)
                done += 1

    out_path = f"{OUT_BASE}/labelstudio_tasks.json"
    with open(out_path, 'w') as f:
        json.dump(tasks, f, indent=2, ensure_ascii=False)

    print(f"=== Label Studio タスク生成完了 ===")
    print(f"タスク数: {done}  スキップ(JSON不在): {skip}  フレーム新規抽出: {extracted}")
    print(f"出力: {out_path}")
    print()
    print("=== Label Studio セットアップ手順 ===")
    print("1. pip install label-studio")
    print("2. label-studio start  → http://localhost:8080")
    print("3. New Project → Labeling Setup → Keypointlabels")
    print(f"4. テンプレートに labelstudio_config.xml を貼り付け")
    print(f"5. Import → {out_path} をアップロード")
    print(f"6. 画像フォルダ {FRAME_DIR} をLocal Storage でマウント")

    # Label Studio 設定XMLも生成
    gen_ls_config()


def gen_ls_config():
    """Label Studio の labeling config XML を生成"""
    labels_xml = "\n    ".join(
        f'<Label value="Left_{n}" background="#00AA00"/>\n    '
        f'<Label value="Right_{n}" background="#FF6600"/>'
        for n in HAND_KP_NAMES
    )

    xml = f"""<View>
  <Image name="image" value="$image" zoom="true" zoomControl="true"/>
  <KeyPointLabels name="kp" toName="image" strokeWidth="2" pointSize="small">
    {labels_xml}
  </KeyPointLabels>
</View>"""

    cfg_path = f"{OUT_BASE}/labelstudio_config.xml"
    with open(cfg_path, 'w') as f:
        f.write(xml)
    print(f"\nLabeling Config XML: {cfg_path}")


if __name__ == '__main__':
    main()

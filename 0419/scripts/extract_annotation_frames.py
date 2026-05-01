"""
extract_annotation_frames.py
アノテーション用フレームを動作ピーク付近から抽出し、
CVAT / Label Studio 用の事前アノテーション（pre-annotation）JSONを生成する。

出力:
  0419/annotation_work/frames/     ← 抽出フレーム画像
  0419/annotation_work/pre_annot/  ← detect_markers_v4 の推論結果 JSON

使い方:
  python extract_annotation_frames.py --cam FRONT --n_per_class 3 --pid_list 11
"""
import argparse
import os
import json
import glob
import re
import cv2
import numpy as np
from scipy.signal import find_peaks

BASE       = "/mnt/c/Users/s1290020/Desktop/202601/0419"
JSON_BASE  = f"{BASE}/output/json"
OUT_BASE   = f"{BASE}/annotation_work"

# --- 球体マーカー検出パラメータ (detect_markers_v4.py より) ---
SPHERE_HSV_LOW  = np.array([ 85,  15,  50])
SPHERE_HSV_HIGH = np.array([135, 150, 130])
ROI_HALF_X = 180
ROI_HALF_Y_UP   = 320   # 手首より上
ROI_HALF_Y_DOWN =  60   # 手首より下

MIN_AREA = 100; MAX_AREA = 6000
MIN_CIRC = 0.35; MIN_R = 8; MAX_R = 50


def detect_spheres_in_roi(img, cx, cy):
    h, w = img.shape[:2]
    x1 = max(0, cx - ROI_HALF_X)
    x2 = min(w, cx + ROI_HALF_X)
    y1 = max(0, cy - ROI_HALF_Y_UP)
    y2 = min(h, cy + ROI_HALF_Y_DOWN)
    roi = img[y1:y2, x1:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    mask = cv2.inRange(hsv, SPHERE_HSV_LOW, SPHERE_HSV_HIGH)
    mask_w = cv2.inRange(hsv, np.array([0,0,180]), np.array([180,60,255]))
    mask &= ~mask_w

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)

    ctrs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    markers = []
    for c in ctrs:
        area = cv2.contourArea(c)
        if area < MIN_AREA or area > MAX_AREA: continue
        peri = cv2.arcLength(c, True)
        if peri == 0: continue
        circ = 4 * np.pi * area / (peri ** 2)
        if circ < MIN_CIRC: continue
        (rcx, rcy), r = cv2.minEnclosingCircle(c)
        if r < MIN_R or r > MAX_R: continue
        markers.append({'x': int(rcx) + x1, 'y': int(rcy) + y1,
                        'r': float(r), 'circularity': float(circ)})
    return markers


def get_peak_frames(json_path, n_peaks=3):
    """DWPoseのJSONからアクションピークフレームIDを返す"""
    with open(json_path) as f:
        data = json.load(f)
    kps_list = data['keypoints']
    if len(kps_list) < 3:
        return [kp['frame_id'] for kp in kps_list]

    # 手のスコア合計の変化量からピークを検出
    scores = []
    fids   = []
    for fd in kps_list:
        lh = sum(k[2] for k in fd['left_hand'])
        rh = sum(k[2] for k in fd['right_hand'])
        scores.append(lh + rh)
        fids.append(fd['frame_id'])

    scores = np.array(scores, dtype=np.float32)
    # 変化量のピーク
    diff = np.abs(np.diff(scores))
    if diff.max() > 0:
        diff = diff / diff.max()
    peaks, _ = find_peaks(diff, distance=30, prominence=0.1)
    if len(peaks) == 0:
        # フォールバック: 等間隔サンプリング
        idxs = np.linspace(0, len(fids)-1, n_peaks, dtype=int)
        return [fids[i] for i in idxs]

    # 最もスコアが高いピーク n_peaks 個
    prominences = diff[peaks]
    top = np.argsort(prominences)[::-1][:n_peaks]
    selected = sorted(peaks[top])
    return [fids[min(i, len(fids)-1)] for i in selected]


def extract_frame(video_path, frame_id):
    """動画から指定フレームを読み込む"""
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
    ret, frame = cap.read()
    cap.release()
    return frame if ret else None


def process_one(cam, pid, cid, n_peaks, frame_dir, pre_dir):
    """1動画を処理してフレーム抽出 + 事前アノテーション生成"""
    json_path  = f"{JSON_BASE}/{cam}/{pid:02d}_{cid:05d}.json"
    # 実際の動画パス: /mnt/d/{CAM}/Word/{pid:02d}/{pid:02d}_{cid:05d}.MP4
    video_path = f"/mnt/d/{cam}/Word/{pid:02d}/{pid:02d}_{cid:05d}.MP4"

    if not os.path.exists(json_path):
        return False, "JSON missing"
    if not os.path.exists(video_path):
        return False, "Video missing"

    peak_fids = get_peak_frames(json_path, n_peaks)

    with open(json_path) as f:
        all_frames = {fd['frame_id']: fd for fd in json.load(f)['keypoints']}

    for fid in peak_fids:
        frame = extract_frame(video_path, fid)
        if frame is None:
            continue

        img_name = f"p{pid:02d}_c{cid:05d}_{cam}_f{fid:04d}.jpg"
        img_path = os.path.join(frame_dir, img_name)
        cv2.imwrite(img_path, frame)

        # 事前アノテーション
        frame_data = all_frames.get(fid)
        pre_annot  = {'image': img_name, 'frame_id': fid,
                      'left_markers': [], 'right_markers': [],
                      'dwpose_left': [], 'dwpose_right': []}

        if frame_data:
            # DWPose の手キーポイント（参考値）
            pre_annot['dwpose_left']  = frame_data['left_hand']
            pre_annot['dwpose_right'] = frame_data['right_hand']

            # 球体マーカー自動検出
            lw = frame_data['left_hand'][0]
            rw = frame_data['right_hand'][0]
            pre_annot['left_markers']  = detect_spheres_in_roi(frame, int(lw[0]), int(lw[1]))
            pre_annot['right_markers'] = detect_spheres_in_roi(frame, int(rw[0]), int(rw[1]))

        pre_path = os.path.join(pre_dir, img_name.replace('.jpg', '.json'))
        with open(pre_path, 'w') as f:
            json.dump(pre_annot, f, indent=2)

    return True, f"OK ({len(peak_fids)} frames)"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cam',        default='FRONT', choices=['FRONT','LEFT','RIGHT'])
    parser.add_argument('--n_per_class', type=int, default=3, help='クラスあたりフレーム数')
    parser.add_argument('--pid_list',   nargs='+', type=int, default=[11],
                        help='対象人物ID (例: 11 または 1 2 3)')
    parser.add_argument('--cid_range',  nargs=2, type=int, default=[1, 100],
                        help='クラスID範囲 [start end]')
    parser.add_argument('--test', action='store_true', help='最初の3ファイルのみ')
    args = parser.parse_args()

    frame_dir = os.path.join(OUT_BASE, "frames")
    pre_dir   = os.path.join(OUT_BASE, "pre_annot")
    os.makedirs(frame_dir, exist_ok=True)
    os.makedirs(pre_dir,   exist_ok=True)

    print(f"=== フレーム抽出 ===")
    print(f"カメラ: {args.cam}, 人物: {args.pid_list}, クラス: {args.cid_range[0]}-{args.cid_range[1]}")
    print(f"フレーム出力: {frame_dir}")
    print(f"事前アノテーション: {pre_dir}\n")

    ok = skip = err = 0
    count = 0

    for pid in args.pid_list:
        for cid in range(args.cid_range[0], args.cid_range[1] + 1):
            if args.test and count >= 3:
                break
            success, msg = process_one(args.cam, pid, cid, args.n_per_class,
                                       frame_dir, pre_dir)
            if success:
                ok += 1
            elif "missing" in msg:
                skip += 1
            else:
                err += 1
                print(f"  エラー p{pid:02d}_c{cid:05d}: {msg}")
            count += 1

    print(f"\n完了: OK={ok}, スキップ={skip}, エラー={err}")
    print(f"生成フレーム数: {ok * args.n_per_class} 枚（予定）")
    print(f"\n次のステップ:")
    print(f"  1. {frame_dir}/ の画像を CVAT/Label Studio にインポート")
    print(f"  2. {pre_dir}/ の .json を事前アノテーションとして読み込む")
    print(f"  3. ずれているキーポイントのみ修正")
    print(f"  4. python scripts/export_coco_annotation.py で COCO形式に変換")


if __name__ == '__main__':
    main()

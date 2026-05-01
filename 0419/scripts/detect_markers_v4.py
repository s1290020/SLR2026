"""
detect_markers_v4.py
DWPoseの手首座標をROIとして球体マーカーを検出 v4

ピクセルサンプリング結果:
  球体色: H=100-125, S=30-120, V=40-110 (暗めの青灰色)
  白手袋: S=10-40, V=200-255
  黒カフス: V < 40

使い方:
  python detect_markers_v4.py <json_path> <video_or_img_path> [frame_idx]
例:
  python detect_markers_v4.py output/json/FRONT/11_00080.json \
         test_results/FRONT_p11_c080.jpg
"""
import sys
import os
import json
import cv2
import numpy as np

BASE = "/mnt/c/Users/s1290020/Desktop/202601/0419"

# 球体マーカーの色域（ピクセルサンプリングから決定）
SPHERE_HSV_LOW  = np.array([ 90,  20, 40])
SPHERE_HSV_HIGH = np.array([130, 140, 115])

ROI_HALF = 200     # 手首中心から±px
MIN_AREA = 120
MAX_AREA = 5000
MIN_CIRC = 0.40
MIN_R    = 7
MAX_R    = 45


def detect_spheres(img, cx, cy, label=""):
    h, w = img.shape[:2]
    x1 = max(0, cx - ROI_HALF)
    x2 = min(w, cx + ROI_HALF)
    y1 = max(0, cy - ROI_HALF)
    y2 = min(h, cy + ROI_HALF)

    roi = img[y1:y2, x1:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # 球体色マスク
    mask = cv2.inRange(hsv, SPHERE_HSV_LOW, SPHERE_HSV_HIGH)

    # 白・黒を除外
    mask_white = cv2.inRange(hsv, np.array([0,   0, 180]), np.array([180, 50, 255]))
    mask_black = cv2.inRange(hsv, np.array([0,   0,   0]), np.array([180, 255, 38]))
    mask = cv2.bitwise_and(mask, cv2.bitwise_not(mask_white | mask_black))

    k_open  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    markers = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < MIN_AREA or area > MAX_AREA:
            continue
        peri = cv2.arcLength(c, True)
        if peri == 0:
            continue
        circ = 4 * np.pi * area / (peri ** 2)
        if circ < MIN_CIRC:
            continue
        (rcx, rcy), radius = cv2.minEnclosingCircle(c)
        if radius < MIN_R or radius > MAX_R:
            continue
        # ROI→全体画像座標に変換
        gx = int(rcx) + x1
        gy = int(rcy) + y1
        markers.append({'x': gx, 'y': gy, 'r': float(radius),
                        'area': area, 'circularity': float(circ),
                        'label': label})
    return markers, mask, (x1, y1, x2, y2)


def main():
    if len(sys.argv) < 3:
        json_path = f"{BASE}/output/json/FRONT/11_00080.json"
        img_path  = f"{BASE}/test_results/FRONT_p11_c080.jpg"
        frame_idx = 0
    else:
        json_path = sys.argv[1]
        img_path  = sys.argv[2]
        frame_idx = int(sys.argv[3]) if len(sys.argv) > 3 else 0

    img = cv2.imread(img_path)
    h, w = img.shape[:2]
    print(f"画像: {w}x{h}")

    with open(json_path) as f:
        data = json.load(f)

    # 指定フレームの手首座標を取得
    frame_data = None
    for fd in data['keypoints']:
        if fd['frame_id'] == frame_idx:
            frame_data = fd
            break
    if frame_data is None:
        frame_data = data['keypoints'][0]
        print(f"frame {frame_idx} not found, using frame {frame_data['frame_id']}")

    lh_wrist = frame_data['left_hand'][0]   # [x, y, score]
    rh_wrist = frame_data['right_hand'][0]

    print(f"左手首: ({lh_wrist[0]:.0f}, {lh_wrist[1]:.0f})  score={lh_wrist[2]:.2f}")
    print(f"右手首: ({rh_wrist[0]:.0f}, {rh_wrist[1]:.0f})  score={rh_wrist[2]:.2f}")

    vis = img.copy()
    all_markers = []

    for side, wrist in [("Left", lh_wrist), ("Right", rh_wrist)]:
        cx, cy = int(wrist[0]), int(wrist[1])
        markers, mask_roi, (x1, y1, x2, y2) = detect_spheres(img, cx, cy, label=side)
        all_markers.extend(markers)
        print(f"\n{side}手: {len(markers)} 個検出")
        for m in markers:
            print(f"  x={m['x']:4d}, y={m['y']:4d}, r={m['r']:.1f}, circ={m['circularity']:.2f}")
            cv2.circle(vis, (m['x'], m['y']), int(m['r']),
                       (0,255,0) if side=="Left" else (255,128,0), 2)
            cv2.circle(vis, (m['x'], m['y']), 3,
                       (0,255,0) if side=="Left" else (255,128,0), -1)

        # ROI境界を描画
        cv2.rectangle(vis, (x1,y1), (x2,y2),
                      (0,200,0) if side=="Left" else (200,100,0), 1)
        cv2.circle(vis, (cx, cy), 8, (0,0,255), -1)

        # マスクも保存
        mask_full = np.zeros((h, w), dtype=np.uint8)
        mask_full[y1:y2, x1:x2] = mask_roi
        cv2.imwrite(f"{BASE}/test_results/v4_mask_{side.lower()}.jpg", mask_full)

    print(f"\n合計: {len(all_markers)} 個 (期待: 20-30個)")

    out = f"{BASE}/test_results"
    cv2.imwrite(f"{out}/v4_vis.jpg", vis)
    print(f"保存: v4_vis.jpg")


if __name__ == '__main__':
    main()

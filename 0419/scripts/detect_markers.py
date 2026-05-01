"""
detect_markers.py
白手袋に付いた球体マーカーを自動検出するプロトタイプ。
Hough円変換 + 色フィルタリングで球体位置を推定する。

使い方:
  python detect_markers.py [image_path]
  デフォルト: 0419/test_results/FRONT_p11_c080.jpg
"""
import sys
import os
import cv2
import numpy as np
import json

BASE = "/mnt/c/Users/s1290020/Desktop/202601/0419"

def detect_markers_in_image(img_path: str, debug=True):
    img = cv2.imread(img_path)
    if img is None:
        print(f"画像読込失敗: {img_path}")
        return []

    h, w = img.shape[:2]
    print(f"画像サイズ: {w}x{h}")

    # --- 1. 手袋領域を粗く絞る（画像下半分）---
    # 手袋は画像下部にある
    roi_y = h // 2
    roi = img[roi_y:, :]

    # --- 2. HSV色空間での球体マーカー検出 ---
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # グレー/シルバー球体の色範囲（低彩度・中〜高輝度）
    # Hue: 任意, Saturation: 低い（グレー系）, Value: 中〜高
    mask_gray = cv2.inRange(hsv,
                            np.array([0,   0, 100]),   # 低彩度・中輝度以上
                            np.array([180, 60, 230]))   # 高彩度は除外

    # 白手袋本体を除外（超高輝度の白を除く）
    mask_white = cv2.inRange(hsv,
                             np.array([0,   0, 200]),
                             np.array([180, 30, 255]))
    mask_gray = cv2.bitwise_and(mask_gray, cv2.bitwise_not(mask_white))

    # 黒（暗い部分）も除外
    mask_dark = cv2.inRange(hsv,
                            np.array([0, 0, 0]),
                            np.array([180, 255, 60]))
    mask_gray = cv2.bitwise_and(mask_gray, cv2.bitwise_not(mask_dark))

    # --- 3. モルフォロジーでノイズ除去 ---
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask_gray = cv2.morphologyEx(mask_gray, cv2.MORPH_OPEN,  kernel)
    mask_gray = cv2.morphologyEx(mask_gray, cv2.MORPH_CLOSE, kernel)

    # --- 4. Blob検出 ---
    params = cv2.SimpleBlobDetector_Params()
    params.filterByArea      = True
    params.minArea           = 100    # 最小blob面積 (px^2)
    params.maxArea           = 5000   # 最大blob面積
    params.filterByCircularity = True
    params.minCircularity    = 0.5    # 円形度（球体なので高め）
    params.filterByConvexity = True
    params.minConvexity      = 0.7
    params.filterByInertia   = True
    params.minInertiaRatio   = 0.4
    detector = cv2.SimpleBlobDetector_create(params)

    # マスクを反転（SimpleBlobDetectorは暗い領域を検出）
    mask_inv = cv2.bitwise_not(mask_gray)
    keypoints = detector.detect(mask_inv)

    print(f"\n[Blob検出] {len(keypoints)} 個検出（ROI内）")
    markers_full = []
    for kp in keypoints:
        x = int(kp.pt[0])
        y = int(kp.pt[1]) + roi_y   # 全体画像座標に変換
        r = kp.size / 2
        markers_full.append({'x': x, 'y': y, 'r': r})
        print(f"  x={x}, y={y}, radius={r:.1f}")

    # --- 5. Hough円変換でも検出を試みる ---
    gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray_roi = cv2.GaussianBlur(gray_roi, (9, 9), 2)

    circles = cv2.HoughCircles(
        gray_roi,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=15,        # 円同士の最小距離
        param1=50,         # Canny上閾値
        param2=25,         # 累積器閾値（小さいほど多く検出）
        minRadius=8,
        maxRadius=35
    )

    hough_markers = []
    if circles is not None:
        circles = np.uint16(np.around(circles[0]))
        print(f"\n[Hough円] {len(circles)} 個検出（ROI内）")
        for c in circles:
            x, y, r = int(c[0]), int(c[1]) + roi_y, int(c[2])
            hough_markers.append({'x': x, 'y': y, 'r': r})
            print(f"  x={x}, y={y}, radius={r}")

    # --- 6. 可視化 ---
    if debug:
        vis = img.copy()
        # Blob結果（緑）
        for m in markers_full:
            cv2.circle(vis, (m['x'], m['y']), int(m['r']), (0, 255, 0), 2)
            cv2.circle(vis, (m['x'], m['y']), 3, (0, 255, 0), -1)

        # Hough結果（赤）
        for m in hough_markers:
            cv2.circle(vis, (m['x'], m['y']), m['r'], (0, 0, 255), 2)
            cv2.circle(vis, (m['x'], m['y']), 3, (0, 0, 255), -1)

        # マスク表示用
        mask_full = np.zeros((h, w), dtype=np.uint8)
        mask_full[roi_y:] = mask_gray

        out_dir = f"{BASE}/test_results"
        cv2.imwrite(f"{out_dir}/detect_vis.jpg",   vis)
        cv2.imwrite(f"{out_dir}/detect_mask.jpg",  mask_full)
        print(f"\n可視化保存:")
        print(f"  {out_dir}/detect_vis.jpg  (緑=Blob, 赤=Hough)")
        print(f"  {out_dir}/detect_mask.jpg (グレー球体マスク)")

    return markers_full, hough_markers


def main():
    img_path = sys.argv[1] if len(sys.argv) > 1 else \
               f"{BASE}/test_results/FRONT_p11_c080.jpg"

    print(f"対象画像: {img_path}")
    blob_res, hough_res = detect_markers_in_image(img_path, debug=True)

    print(f"\n=== 結果サマリー ===")
    print(f"Blob検出: {len(blob_res)} 個")
    print(f"Hough検出: {len(hough_res)} 個")
    print("期待値: 手袋の関節マーカー 最大42個（21×2）")
    print("  → 正面からは各手10〜15個が可視と推測")


if __name__ == '__main__':
    main()

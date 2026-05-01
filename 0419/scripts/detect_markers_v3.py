"""
detect_markers_v3.py
青灰色球体マーカーの検出 v3

クロップ画像から確認: マーカーは白ではなく青灰色の球体。
白手袋・黒カフスと明確に区別できる。

使い方: python detect_markers_v3.py [image_path]
"""
import sys
import cv2
import numpy as np

BASE = "/mnt/c/Users/s1290020/Desktop/202601/0419"

def detect_blue_gray_spheres(img, debug_prefix=None):
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # 青灰色球体の色域 (クロップ画像から目視で調整)
    # H: 85-130 (青〜シアン系)
    # S: 20-130  (低〜中彩度)
    # V: 90-200  (中〜高輝度)
    mask = cv2.inRange(hsv,
                       np.array([ 85,  20,  90]),
                       np.array([130, 130, 220]))

    # 白（高V・低S）を除外
    mask_white = cv2.inRange(hsv, np.array([0, 0, 200]), np.array([180, 40, 255]))
    mask = cv2.bitwise_and(mask, cv2.bitwise_not(mask_white))

    # 極端に暗い領域を除外
    mask_dark = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([180, 255, 60]))
    mask = cv2.bitwise_and(mask, cv2.bitwise_not(mask_dark))

    # ノイズ除去
    k_open  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)

    if debug_prefix:
        cv2.imwrite(f"{BASE}/test_results/{debug_prefix}_mask.jpg", mask)

    # 輪郭検出
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    markers = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < 150 or area > 8000:
            continue
        perimeter = cv2.arcLength(c, True)
        if perimeter == 0:
            continue
        circularity = 4 * np.pi * area / (perimeter ** 2)
        if circularity < 0.4:
            continue
        (cx, cy), radius = cv2.minEnclosingCircle(c)
        if radius < 8 or radius > 50:
            continue
        markers.append({
            'x': int(cx), 'y': int(cy),
            'r': float(radius),
            'area': float(area),
            'circularity': float(circularity)
        })

    # 重複排除（近い点をマージ）
    merged = []
    used = [False] * len(markers)
    for i, m in enumerate(markers):
        if used[i]:
            continue
        group = [m]
        for j, m2 in enumerate(markers[i+1:], i+1):
            if used[j]:
                continue
            dist = np.hypot(m['x'] - m2['x'], m['y'] - m2['y'])
            if dist < m['r'] + m2['r']:
                group.append(m2)
                used[j] = True
        cx = np.mean([g['x'] for g in group])
        cy = np.mean([g['y'] for g in group])
        r  = np.mean([g['r'] for g in group])
        merged.append({'x': int(cx), 'y': int(cy), 'r': r,
                       'area': sum(g['area'] for g in group),
                       'circularity': np.mean([g['circularity'] for g in group])})
    return merged, mask


def main():
    img_path = sys.argv[1] if len(sys.argv) > 1 else \
               f"{BASE}/test_results/FRONT_p11_c080.jpg"
    img = cv2.imread(img_path)
    h, w = img.shape[:2]
    print(f"画像: {w}x{h}")

    markers, mask = detect_blue_gray_spheres(img, debug_prefix="v3")

    print(f"\n検出マーカー: {len(markers)} 個")
    for i, m in enumerate(markers):
        print(f"  [{i:2d}] x={m['x']:4d}, y={m['y']:4d}, r={m['r']:.1f}, "
              f"circ={m['circularity']:.2f}, area={m['area']:.0f}")

    # 可視化
    vis = img.copy()
    for m in markers:
        cv2.circle(vis, (m['x'], m['y']), int(m['r']),      (0, 255, 0), 2)
        cv2.circle(vis, (m['x'], m['y']), 3,                (0, 255, 0), -1)
        cv2.putText(vis, f"r={m['r']:.0f}",
                    (m['x']+5, m['y']-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

    out = f"{BASE}/test_results"
    cv2.imwrite(f"{out}/v3_vis.jpg", vis)
    cv2.imwrite(f"{out}/v3_mask.jpg", mask)
    print(f"\n保存: v3_vis.jpg, v3_mask.jpg")
    print(f"期待: 両手合計 20〜42 個")


if __name__ == '__main__':
    main()

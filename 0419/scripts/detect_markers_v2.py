"""
detect_markers_v2.py
白手袋のマーカー自動検出 v2
手順:
  1. 白手袋領域をセグメント
  2. 手袋内で球体マーカーを探す（手袋より暗い円形ブロブ）

使い方: python detect_markers_v2.py [image_path]
"""
import sys
import cv2
import numpy as np

BASE = "/mnt/c/Users/s1290020/Desktop/202601/0419"

def segment_gloves(img):
    """白手袋領域をマスク抽出"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # 白手袋: 低彩度・高輝度
    mask = cv2.inRange(hsv, np.array([0, 0, 180]), np.array([180, 50, 255]))
    # ノイズ除去・膨張
    k_open  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
    return mask

def find_glove_bboxes(glove_mask, min_area=5000):
    """手袋の矩形領域を取得"""
    contours, _ = cv2.findContours(glove_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bboxes = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        bboxes.append((x, y, w, h, area))
    return sorted(bboxes, key=lambda b: b[4], reverse=True)

def detect_markers_in_roi(img, roi_mask):
    """手袋マスク内でマーカー（グレー球体）を検出"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 手袋内だけを対象に
    gray_roi = cv2.bitwise_and(gray, gray, mask=roi_mask)

    # 手袋内で暗い領域 = マーカー候補
    # 手袋は明るい(180+)なので、暗い部分を探す
    _, thresh = cv2.threshold(gray_roi, 140, 255, cv2.THRESH_BINARY_INV)
    # 手袋外をゼロに
    thresh = cv2.bitwise_and(thresh, thresh, mask=roi_mask)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    # 輪郭検出
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    markers = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < 80 or area > 4000:
            continue
        # 円形度フィルタ
        perimeter = cv2.arcLength(c, True)
        if perimeter == 0:
            continue
        circularity = 4 * np.pi * area / (perimeter ** 2)
        if circularity < 0.45:
            continue
        # 中心・半径
        (x, y), radius = cv2.minEnclosingCircle(c)
        markers.append({
            'x': int(x), 'y': int(y),
            'r': radius,
            'area': area,
            'circularity': circularity
        })
    return markers


def main():
    img_path = sys.argv[1] if len(sys.argv) > 1 else \
               f"{BASE}/test_results/FRONT_p11_c080.jpg"
    img = cv2.imread(img_path)
    h, w = img.shape[:2]
    print(f"画像: {w}x{h}")

    # 1. 白手袋セグメント
    glove_mask = segment_gloves(img)
    bboxes = find_glove_bboxes(glove_mask)
    print(f"\n検出された白手袋候補: {len(bboxes)} 個")
    for i, (x, y, bw, bh, area) in enumerate(bboxes[:5]):
        print(f"  [{i}] x={x}, y={y}, w={bw}, h={bh}, area={area:.0f}")

    # 2. 各手袋内でマーカー検出
    all_markers = []
    vis = img.copy()

    # 手袋マスク可視化
    glove_vis = cv2.cvtColor(glove_mask, cv2.COLOR_GRAY2BGR)
    cv2.imwrite(f"{BASE}/test_results/v2_glove_mask.jpg", glove_vis)

    # 上位2つの手袋領域に絞る（右手・左手）
    glove_mask_top2 = np.zeros_like(glove_mask)
    for bbox in bboxes[:2]:
        x, y, bw, bh, _ = bbox
        glove_mask_top2[y:y+bh, x:x+bw] = glove_mask[y:y+bh, x:x+bw]
        cv2.rectangle(vis, (x, y), (x+bw, y+bh), (255, 0, 0), 2)

    markers = detect_markers_in_roi(img, glove_mask_top2)
    all_markers.extend(markers)
    print(f"\n検出マーカー: {len(markers)} 個")
    for m in markers:
        print(f"  x={m['x']:4d}, y={m['y']:4d}, r={m['r']:.1f}, circ={m['circularity']:.2f}")
        cv2.circle(vis, (m['x'], m['y']), int(m['r']), (0, 255, 0), 2)
        cv2.circle(vis, (m['x'], m['y']), 2, (0, 255, 0), -1)

    # 閾値画像も保存
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray_masked = cv2.bitwise_and(gray, gray, mask=glove_mask_top2)
    _, thresh = cv2.threshold(gray_masked, 140, 255, cv2.THRESH_BINARY_INV)
    thresh = cv2.bitwise_and(thresh, thresh, mask=glove_mask_top2)

    out_dir = f"{BASE}/test_results"
    cv2.imwrite(f"{out_dir}/v2_vis.jpg",    vis)
    cv2.imwrite(f"{out_dir}/v2_thresh.jpg", thresh)

    print(f"\n保存:")
    print(f"  v2_vis.jpg    (手袋bbox=青, マーカー=緑)")
    print(f"  v2_thresh.jpg (手袋内閾値)")
    print(f"  v2_glove_mask.jpg")
    print(f"\n合計マーカー: {len(all_markers)} 個 (期待: ~20-30個)")


if __name__ == '__main__':
    main()

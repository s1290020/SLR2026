"""
analyze_marker_color.py
手袋の球体マーカーが実際にどんな色かをサンプリングして分析する。
画像の手袋付近をクロップして表示、HSV値を調べる。
"""
import cv2
import numpy as np

BASE = "/mnt/c/Users/s1290020/Desktop/202601/0419"
IMG  = f"{BASE}/test_results/FRONT_p11_c080.jpg"
OUT  = f"{BASE}/test_results"

img = cv2.imread(IMG)
h, w = img.shape[:2]
print(f"画像サイズ: {w}x{h}")

# --- 手袋領域をクロップ（目視確認用）---
# 右手袋（画像中央〜左、被験者の右手）
right_glove = img[560:900, 230:560].copy()
# 左手袋（画像中央、被験者の左手）
left_glove  = img[560:900, 560:900].copy()

cv2.imwrite(f"{OUT}/crop_right_glove.jpg", right_glove)
cv2.imwrite(f"{OUT}/crop_left_glove.jpg",  left_glove)

# --- HSV分析：手袋領域内の色分布 ---
for name, crop in [("右手袋", right_glove), ("左手袋", left_glove)]:
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    ch, cw = crop.shape[:2]

    print(f"\n=== {name} ({cw}x{ch}) ===")
    # BGR平均
    print(f"BGR平均: B={crop[:,:,0].mean():.1f}, G={crop[:,:,1].mean():.1f}, R={crop[:,:,2].mean():.1f}")
    print(f"HSV平均: H={hsv[:,:,0].mean():.1f}, S={hsv[:,:,1].mean():.1f}, V={hsv[:,:,2].mean():.1f}")

    # ヒストグラムでV（輝度）分布を見る
    v_chan = hsv[:,:,2].flatten()
    s_chan = hsv[:,:,1].flatten()
    print(f"V(輝度) パーセンタイル: "
          f"10%={np.percentile(v_chan,10):.0f}, "
          f"25%={np.percentile(v_chan,25):.0f}, "
          f"50%={np.percentile(v_chan,50):.0f}, "
          f"75%={np.percentile(v_chan,75):.0f}, "
          f"90%={np.percentile(v_chan,90):.0f}")
    print(f"S(彩度) パーセンタイル: "
          f"10%={np.percentile(s_chan,10):.0f}, "
          f"25%={np.percentile(s_chan,25):.0f}, "
          f"50%={np.percentile(s_chan,50):.0f}, "
          f"75%={np.percentile(s_chan,75):.0f}, "
          f"90%={np.percentile(s_chan,90):.0f}")

# --- 全画像のヒートマップ: 特定グレー色を強調 ---
gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 閾値を様々に試す
for thresh_val in [80, 100, 120, 140, 160]:
    mask = cv2.inRange(gray_img, thresh_val - 30, thresh_val + 30)
    count = np.sum(mask > 0)
    print(f"グレー{thresh_val}±30: {count} px")

# グレー球体の典型色域でマスク（BGR: 80-160の中輝度グレー）
hsv_full = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
# 中輝度グレー（手袋の黒線や床と区別）
mask_marker = cv2.inRange(hsv_full,
                          np.array([0,  0,  80]),
                          np.array([180, 50, 160]))

# 画像下半分のみ（手の領域）
mask_marker[:h//2, :] = 0
# 左右端を除外（三脚など）
mask_marker[:, :100] = 0
mask_marker[:, -100:] = 0

k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
mask_marker = cv2.morphologyEx(mask_marker, cv2.MORPH_OPEN, k)

# 可視化
vis = img.copy()
vis[mask_marker > 0] = [0, 255, 0]

cv2.imwrite(f"{OUT}/marker_color_analysis.jpg", vis)
print(f"\n可視化: {OUT}/marker_color_analysis.jpg")
print("グレー球体候補を緑でハイライト")

# Hough円（手の領域のみ、精度高め）
roi_img  = img[h//2:, 100:-100]
roi_mask = mask_marker[h//2:, 100:-100]
gray_roi = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY)
gray_roi = cv2.GaussianBlur(gray_roi, (7, 7), 2)

circles = cv2.HoughCircles(gray_roi, cv2.HOUGH_GRADIENT,
    dp=1.0, minDist=20, param1=50, param2=20,
    minRadius=10, maxRadius=30)

if circles is not None:
    circles = np.uint16(np.around(circles[0]))
    print(f"\nHough円（手領域内）: {len(circles)} 個")
    for c in circles[:20]:
        cx, cy, r = int(c[0])+100, int(c[1])+h//2, int(c[2])
        cv2.circle(vis, (cx, cy), r, (0, 0, 255), 2)
    cv2.imwrite(f"{OUT}/marker_hough_analysis.jpg", vis)
    print(f"保存: marker_hough_analysis.jpg (赤=Hough円)")
else:
    print("\nHough円: 未検出")

print("\n--- クロップ画像保存完了 ---")
print(f"  crop_right_glove.jpg / crop_left_glove.jpg を確認してマーカー色を視認してください")

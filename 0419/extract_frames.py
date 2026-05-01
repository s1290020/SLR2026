"""
動画の中盤フレーム（400〜600付近）を1枚ずつ切り出す
対象: FRONT/LEFT/RIGHT × 異なるpid × 異なるクラス
"""
import cv2
import os

TARGETS = [
    ("/mnt/d/FRONT/Word/01/01_00001.MP4", "FRONT_p01_c001"),
    ("/mnt/d/FRONT/Word/05/05_00050.MP4", "FRONT_p05_c050"),
    ("/mnt/d/FRONT/Word/11/11_00080.MP4", "FRONT_p11_c080"),
    ("/mnt/d/LEFT/Word/03/03_00030.MP4",  "LEFT_p03_c030"),
    ("/mnt/d/LEFT/Word/08/08_00060.MP4",  "LEFT_p08_c060"),
    ("/mnt/d/RIGHT/Word/02/02_00020.MP4", "RIGHT_p02_c020"),
    ("/mnt/d/RIGHT/Word/07/07_00090.MP4", "RIGHT_p07_c090"),
    ("/mnt/d/RIGHT/Word/10/10_00100.MP4", "RIGHT_p10_c100"),
]

OUT_DIR = "/mnt/c/Users/s1290020/Desktop/202601/0419/test_images"
os.makedirs(OUT_DIR, exist_ok=True)

TARGET_FRAME = 500  # 動作中フレーム狙い

saved = []
for video_path, name in TARGETS:
    if not os.path.exists(video_path):
        print(f"SKIP (not found): {video_path}")
        continue

    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_idx = min(TARGET_FRAME, total - 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()

    if ret:
        out_path = os.path.join(OUT_DIR, f"{name}.jpg")
        cv2.imwrite(out_path, frame)
        saved.append(out_path)
        print(f"OK  [{frame_idx}/{total}] {name}.jpg")
    else:
        print(f"FAIL: {video_path}")

print(f"\n切り出し完了: {len(saved)} 枚 → {OUT_DIR}")

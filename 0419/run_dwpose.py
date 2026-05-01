"""
RTMPose-L (wholebody) でテスト画像のキーポイントを検出して可視化する
"""
import os
import glob
import cv2
import numpy as np
from mmpose.apis import init_model, inference_topdown
from mmpose.utils import adapt_mmdet_pipeline
from mmpose.visualization import PoseLocalVisualizer
from mmdet.apis import init_detector, inference_detector

# --- パス設定 ---
BASE = "/mnt/c/Users/s1290020/Desktop/202601/0419"
MODEL_CFG  = f"{BASE}/models/rtmpose-l_8xb64-270e_coco-wholebody-256x192.py"
MODEL_CKPT = f"{BASE}/models/rtmpose-l_simcc-coco-wholebody_pt-aic-coco_270e-256x192-6f206314_20230124.pth"
IN_DIR  = f"{BASE}/test_images"
OUT_DIR = f"{BASE}/test_results"
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = "cuda"

# --- 人物検出器 (RTMDet-nano) ---
DET_CFG  = "rtmdet_nano_320-8xb32_coco-person.py"
DET_CKPT = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmdet_nano_8xb32-100e_coco-obj365-person-05d8511e.pth"

print("人物検出器を初期化中...")
try:
    from mim import download as mim_download
    det_model = init_detector(
        "rtmdet_nano_8xb32-100e_coco-obj365-person-05d8511e.py",
        DET_CKPT, device=DEVICE
    )
except Exception:
    det_model = None
    print("  → 検出器なし: 画像全体をbboxとして使用")

print("ポーズ推定モデルを初期化中...")
pose_model = init_model(MODEL_CFG, MODEL_CKPT, device=DEVICE)

# --- 画像ごとに処理 ---
images = sorted(glob.glob(f"{IN_DIR}/*.jpg"))
results_summary = []

for img_path in images:
    name = os.path.basename(img_path)
    img = cv2.imread(img_path)
    h, w = img.shape[:2]

    # bbox: 検出器なしの場合は全体
    bboxes = np.array([[0, 0, w, h, 1.0]])

    # ポーズ推定
    result = inference_topdown(pose_model, img_path, bboxes[:, :4])

    # キーポイント情報を取得
    if result and len(result) > 0:
        kpts = result[0].pred_instances.keypoints[0]  # (133, 2)
        scores = result[0].pred_instances.keypoint_scores[0]  # (133,)

        # 手のキーポイント: 91-112 (左手), 113-132 (右手)
        lhand_score = float(scores[91:113].mean())
        rhand_score = float(scores[113:133].mean())
        body_score  = float(scores[:17].mean())
        detected = "手両方" if lhand_score > 0.3 and rhand_score > 0.3 else \
                   "左手のみ" if lhand_score > 0.3 else \
                   "右手のみ" if rhand_score > 0.3 else "手なし"
        results_summary.append((name, detected, body_score, lhand_score, rhand_score))

        # 可視化
        vis_img = img.copy()
        # 全キーポイントを描画
        for i, (x, y) in enumerate(kpts):
            s = float(scores[i])
            if s > 0.3:
                color = (0, 255, 0) if i < 17 else \
                        (255, 128, 0) if 17 <= i < 91 else \
                        (0, 128, 255) if 91 <= i < 113 else \
                        (255, 0, 128)
                cv2.circle(vis_img, (int(x), int(y)), 4, color, -1)

        # 凡例
        cv2.putText(vis_img, f"Body:{body_score:.2f} Lhand:{lhand_score:.2f} Rhand:{rhand_score:.2f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(vis_img, detected, (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

        out_path = os.path.join(OUT_DIR, name)
        cv2.imwrite(out_path, vis_img)
        print(f"{name}: {detected} | body={body_score:.2f} Lh={lhand_score:.2f} Rh={rhand_score:.2f}")
    else:
        results_summary.append((name, "検出失敗", 0, 0, 0))
        print(f"{name}: 検出失敗")

# --- サマリ ---
print("\n=== 結果サマリ ===")
detected_count = sum(1 for r in results_summary if r[1] != "検出失敗" and r[1] != "手なし")
print(f"テスト枚数: {len(images)}")
print(f"手が検出できた枚数: {detected_count}")
for r in results_summary:
    print(f"  {r[0]}: {r[1]} (body={r[2]:.2f}, Lh={r[3]:.2f}, Rh={r[4]:.2f})")

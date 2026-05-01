"""
export_coco_annotation.py
Label Studio / CVAT でアノテーションした結果を
MMPose fine-tuning 用の MS COCO 形式 JSON に変換する。

入力: 0419/annotation_work/labeled/ (Label Studio export JSON または CVAT XML)
出力: 0419/annotation_work/coco_hand.json

COCO keypoints 形式:
  手21点 × 2手 = 42点
  keypoints: [x0,y0,v0, x1,y1,v1, ..., x20,y20,v20]
    v=0: 未ラベル, v=1: 見えないがラベル済み, v=2: 見えてラベル済み

MMPose の Hand Keypoint 定義 (21点):
  0:wrist, 1-4:thumb, 5-8:index, 9-12:middle, 13-16:ring, 17-20:pinky

使い方:
  python export_coco_annotation.py --input annotation_work/labeled/
                                   --output annotation_work/coco_hand.json
                                   --format label_studio
"""
import argparse
import json
import os
import glob
import cv2

BASE     = "/mnt/c/Users/s1290020/Desktop/202601/0419"
OUT_BASE = f"{BASE}/annotation_work"

# COCO手キーポイント名（21点）
HAND_KP_NAMES = [
    "wrist",
    "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_mcp",  "index_pip",  "index_dip",  "index_tip",
    "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
    "ring_mcp",   "ring_pip",   "ring_dip",   "ring_tip",
    "pinky_mcp",  "pinky_pip",  "pinky_dip",  "pinky_tip",
]
# スケルトン接続（可視化用）
HAND_SKELETON = [
    [0,1],[1,2],[2,3],[3,4],
    [0,5],[5,6],[6,7],[7,8],
    [0,9],[9,10],[10,11],[11,12],
    [0,13],[13,14],[14,15],[15,16],
    [0,17],[17,18],[18,19],[19,20],
    [5,9],[9,13],[13,17],
]

NUM_KPS = 21


def build_coco_structure():
    """COCO JSON の骨格を作る"""
    return {
        "info": {
            "description": "Sign Language Glove Hand Keypoints",
            "version": "1.0",
            "contributor": "0419 fine-tune dataset"
        },
        "licenses": [],
        "categories": [
            {
                "id": 1,
                "name": "left_hand",
                "supercategory": "hand",
                "keypoints": HAND_KP_NAMES,
                "skeleton": HAND_SKELETON,
                "num_keypoints": NUM_KPS
            },
            {
                "id": 2,
                "name": "right_hand",
                "supercategory": "hand",
                "keypoints": HAND_KP_NAMES,
                "skeleton": HAND_SKELETON,
                "num_keypoints": NUM_KPS
            }
        ],
        "images": [],
        "annotations": []
    }


def kp_list_to_coco(kp_list):
    """
    キーポイントリスト [[x,y,v], ...] → COCO flat format [x,y,v, ...]
    kp_list が None や足りない場合は 0 で埋める
    """
    flat = []
    for i in range(NUM_KPS):
        if kp_list and i < len(kp_list):
            kp = kp_list[i]
            x, y = float(kp[0]), float(kp[1])
            v = int(kp[2]) if len(kp) > 2 else 2
            # v の正規化: 0=unlabeled, 1=labeled_not_visible, 2=labeled_visible
            v = max(0, min(2, v))
            flat.extend([x, y, v])
        else:
            flat.extend([0, 0, 0])
    return flat


def bbox_from_keypoints(kp_flat):
    """キーポイントから bounding box を計算"""
    xs = [kp_flat[i]   for i in range(0, len(kp_flat), 3) if kp_flat[i+2] > 0]
    ys = [kp_flat[i+1] for i in range(0, len(kp_flat), 3) if kp_flat[i+2] > 0]
    if not xs:
        return [0, 0, 1, 1]
    pad = 20
    x1, y1 = max(0, min(xs)-pad), max(0, min(ys)-pad)
    x2, y2 = max(xs)+pad, max(ys)+pad
    return [x1, y1, x2-x1, y2-y1]


def load_pre_annot_format(labeled_dir):
    """
    0419/annotation_work/labeled/ にある
    事前アノテーション修正済みJSONを読み込む。

    想定フォーマット (pre_annot と同じ):
    {
      "image": "p11_c00080_FRONT_f0123.jpg",
      "left_hand":  [[x,y,v], ...],   ← 修正後
      "right_hand": [[x,y,v], ...],   ← 修正後
    }
    """
    records = []
    for jp in sorted(glob.glob(os.path.join(labeled_dir, "*.json"))):
        with open(jp) as f:
            d = json.load(f)
        records.append(d)
    return records


def load_label_studio_format(ls_json_path):
    """
    Label Studio のエクスポートJSON（KeyPoint タスク）を読み込む。
    Label Studio では KeyPointLabels タスクで出力。
    各 annotation の result に type: "keypointlabels" が含まれる。
    """
    with open(ls_json_path) as f:
        tasks = json.load(f)

    records = []
    for task in tasks:
        img_name = os.path.basename(task.get('data', {}).get('image', ''))
        img_w    = task.get('data', {}).get('width', 1920)
        img_h    = task.get('data', {}).get('height', 1080)

        left_kps  = [[0.0, 0.0, 0]] * NUM_KPS
        right_kps = [[0.0, 0.0, 0]] * NUM_KPS

        for annot in task.get('annotations', []):
            for res in annot.get('result', []):
                if res.get('type') != 'keypointlabels':
                    continue
                val    = res.get('value', {})
                labels = val.get('keypointlabels', [])
                if not labels:
                    continue
                label = labels[0]
                # "Left_wrist", "Right_thumb_tip" etc.
                side_str, kp_name = label.split('_', 1)
                x = val.get('x', 0) / 100.0 * img_w
                y = val.get('y', 0) / 100.0 * img_h

                if kp_name in HAND_KP_NAMES:
                    idx = HAND_KP_NAMES.index(kp_name)
                    if side_str.lower() == 'left':
                        left_kps[idx] = [x, y, 2]
                    else:
                        right_kps[idx] = [x, y, 2]

        records.append({
            'image': img_name, 'width': img_w, 'height': img_h,
            'left_hand': left_kps, 'right_hand': right_kps
        })
    return records


def build_coco_json(records, img_dir):
    coco = build_coco_structure()
    annot_id = 1

    for rec in records:
        img_name = rec.get('image', '')
        img_path = os.path.join(img_dir, img_name)

        # 画像サイズ取得
        if 'width' in rec and 'height' in rec:
            w, h = rec['width'], rec['height']
        elif os.path.exists(img_path):
            tmp = cv2.imread(img_path)
            h, w = tmp.shape[:2]
        else:
            w, h = 1920, 1080

        img_id = len(coco['images']) + 1
        coco['images'].append({
            'id': img_id, 'file_name': img_name,
            'width': w, 'height': h
        })

        for side, cat_id, kp_key in [
            ('left',  1, 'left_hand'),
            ('right', 2, 'right_hand')
        ]:
            kp_raw  = rec.get(kp_key, [])
            kp_flat = kp_list_to_coco(kp_raw)
            n_visible = sum(1 for i in range(2, len(kp_flat), 3) if kp_flat[i] > 0)
            if n_visible == 0:
                continue

            bbox = bbox_from_keypoints(kp_flat)
            coco['annotations'].append({
                'id':              annot_id,
                'image_id':        img_id,
                'category_id':     cat_id,
                'keypoints':       kp_flat,
                'num_keypoints':   n_visible,
                'bbox':            bbox,
                'area':            bbox[2] * bbox[3],
                'iscrowd':         0,
                'segmentation':    []
            })
            annot_id += 1

    return coco


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input',   default=f"{OUT_BASE}/labeled",
                        help='アノテーション済みディレクトリ または Label Studio JSON')
    parser.add_argument('--output',  default=f"{OUT_BASE}/coco_hand.json")
    parser.add_argument('--img_dir', default=f"{OUT_BASE}/frames")
    parser.add_argument('--format',  default='pre_annot',
                        choices=['pre_annot', 'label_studio'],
                        help='入力フォーマット')
    args = parser.parse_args()

    print(f"入力: {args.input}")
    print(f"フォーマット: {args.format}")

    if args.format == 'label_studio':
        records = load_label_studio_format(args.input)
    else:
        records = load_pre_annot_format(args.input)

    print(f"レコード数: {len(records)}")

    coco = build_coco_json(records, args.img_dir)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(coco, f, indent=2)

    print(f"\n=== 完了 ===")
    print(f"画像数:     {len(coco['images'])}")
    print(f"アノテーション数: {len(coco['annotations'])}")
    print(f"出力: {args.output}")
    print(f"\nMMPose fine-tuning の次ステップ:")
    print(f"  config/_base_/datasets/coco_wholebody_hand.py を参照し")
    print(f"  data_root = '{OUT_BASE}'")
    print(f"  ann_file  = 'coco_hand.json' に設定してください")


if __name__ == '__main__':
    main()

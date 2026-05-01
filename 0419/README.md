# 0419 - DWPose ファインチューニング（進行中）

DWPose（RTMPose）に移行し、手のキーポイント精度を向上させる。  
アノテーション → ファインチューニング → 全データ再推定 のループで品質を上げる。

## 現在の進捗

- [x] DWPoseで全動画を再処理（`run_dwpose.py`）
- [x] Label Studio アノテーション環境を構築
- [x] pre-annotation（DWPoseの推定値を初期値として投入）
- [ ] 手動アノテーション（200枚 × 指先10点）← **作業中**
- [ ] RTMPoseファインチューニング
- [ ] 全データ再推定 → dataset_X.npy 更新
- [ ] 分類器再学習・精度評価

## アノテーション方針

全42点（21×2）を手動でつけるのは工数が大きいため、  
**指先10点のみ**を手動アノテーションし、残り32点はDWPoseの自動推定を使用する。

```
手動アノテーション（指先10点）
  + DWPoseの自動推定（残り32点）
  → 200枚の高品質データ
  → RTMPoseファインチューニング
  → 全16,500フレームを高品質に一括更新
```

## Label Studio 設定

| ファイル | 内容 |
|---------|------|
| `annotation_work/labelstudio_config.xml` | ラベリングUI（指先10点のみ） |
| `annotation_work/labelstudio_tasks.json` | 200タスク（DWPose推定値を初期値として含む） |
| `annotation_work/frames/` | アノテーション対象画像 |
| `annotation_work/pre_annot/` | DWPose推定値JSON（各フレーム） |

## 主要スクリプト

| ファイル | 役割 |
|---------|------|
| `run_dwpose.py` | DWPose実行・JSON出力 |
| `extract_frames.py` | アノテーション対象フレームを動画から切り出し |
| `scripts/gen_labelstudio_tasks.py` | Label Studioタスクファイル生成 |
| `scripts/batch_dwpose.py` | 全動画一括DWPose処理 |
| `scripts/build_dataset.py` | dataset_X.npy / dataset_y.npy 生成 |
| `scripts/train_transformer.py` | Transformer分類器の学習 |
| `scripts/detect_markers_v4.py` | 物理マーカー（指先シール）の自動検出 |

## モデル

- `models/rtmpose-l_8xb64-270e_coco-wholebody-256x192.py` : RTMPose-L 設定
- `models/rtmpose-l_simcc-coco-wholebody_...pth` : 事前学習済み重み（COCOWholeBody）

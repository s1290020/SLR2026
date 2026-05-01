# 0401 - AlphaPose パイプライン（完了）

AlphaPoseで手のキーポイントを抽出し、Transformerで手話100クラスを分類する。

## 処理フロー

```
MP4動画
  ↓ mp4tojson.py       AlphaPose実行 → JSON出力
  ↓ jsontocsv.py       手のキーポイント（左右各21点）をCSVに変換
  ↓ batch_pipeline.py  バッチ処理
  ↓ build_dataset.py   動作区間を検出・切り出し → dataset_X.npy / dataset_y.npy
  ↓ train_transformer.py  Transformer学習
```

## 主要スクリプト

| ファイル | 役割 |
|---------|------|
| `mp4tojson.py` | AlphaPose実行ラッパー |
| `jsontocsv.py` | AlphaPose JSONから手キーポイントをCSV変換（左手:94番〜, 右手:115番〜） |
| `batch_pipeline.py` | 全動画の一括処理 |
| `build_dataset.py` | 速度信号からピーク検出で動作区間を切り出し、60フレームに正規化 |
| `train_transformer.py` | Transformer分類器の学習 |
| `analyze_confusion.py` | 混同行列の分析 |
| `segment_extractor.py` | 動作区間抽出のユーティリティ |

## データ仕様

- 入力特徴量: 126次元（左手21点 + 右手21点） × 3(x, y, score)
- 時系列長: 60フレーム
- クラス数: 100
- サンプル数: 16,497

## 結果

- 混同行列: `confusion_matrix.png` 参照
- 課題: AlphaPoseの手検出精度が不安定 → 0419でDWPoseに移行

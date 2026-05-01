import pandas as pd
import glob
import os

# --- 設定 ---
# jsontocsv.py が出力したCSVファイルがあるディレクトリ
INPUT_CSV_DIR = '/mnt/d/FRONT/Word/01_results/json/'
# 出力するテキストファイル
OUTPUT_TXT_PATH = 'annotation_results_auto.txt'

# 動きを判定する閾値（環境に合わせて微調整してください）
MOVEMENT_THRESHOLD = 0.05 
# 動いている/止まっていると判定する最低フレーム数（ノイズ除去用）
MIN_DURATION = 20

def auto_detect_pose(csv_path):
    base_name = os.path.splitext(os.path.basename(csv_path))[0]
    # 出力キー名を作成 (window_data.py の命名規則に合わせる)
    # 例: hand_landmarks_alphapose_GX014207 -> processed_hand_landmarks_alphapose_GX014207_right_windows_flat
    # ※元のファイル名に _right などが含まれている前提
    dict_key = f"processed_{base_name}_windows_flat"
    
    try:
        df = pd.read_csv(csv_path)
    except Exception:
        return None

    # 特徴量（座標）カラムだけを取得
    feature_cols = [col for col in df.columns if col.startswith(('x_', 'y_'))]
    if not feature_cols:
        return None

    # 各フレーム間の座標の変化量（絶対値の合計）を計算
    # これが「手の動くスピード」を表します
    df['movement'] = df[feature_cols].diff().abs().sum(axis=1)
    df['movement'] = df['movement'].fillna(0)
    
    # スムージング（ノイズを減らすために前後5フレームの移動平均をとる）
    df['movement_smooth'] = df['movement'].rolling(window=5, center=True).mean().fillna(0)

    # 閾値を超えているか判定
    is_moving = df['movement_smooth'] > MOVEMENT_THRESHOLD

    # BG_START, BG_END, POSE_START, POSE_END を探す
    bg_start = 0

    # 1. 最初の静止区間（BG）を探す
    moving_frames = is_moving[is_moving].index.tolist()
    if not moving_frames:
        return None # 全く動いていない

    first_move = moving_frames[0]
    bg_end = max(0, first_move - 5) # 動き出す少し前までをBGとする

    # 2. 最初の動き区間（POSE）を探す
    pose_start = first_move
    
    # 動きが止まったタイミングを探す
    for i in range(pose_start + MIN_DURATION, len(is_moving)):
        # 一定期間（MIN_DURATION）連続して動きが閾値を下回ったら終了とみなす
        if not is_moving[i:i+MIN_DURATION].any():
            pose_end = i
            break
            
    if pose_end == 0:
        pose_end = len(df) - 1 # 最後まで動き続けた場合

    return f"'{dict_key}': [{bg_start}, {bg_end}, {pose_start}, {pose_end}],\n"

# --- メイン処理 ---
csv_files = glob.glob(os.path.join(INPUT_CSV_DIR, 'hand_landmarks_*.csv'))
print(f"--- {len(csv_files)} 件のCSVから自動アノテーションを開始します ---")

with open(OUTPUT_TXT_PATH, 'w', encoding='utf-8') as f:
    for csv_file in csv_files:
        result_str = auto_detect_pose(csv_file)
        if result_str:
            f.write(result_str)
            print(f"✅ 検出成功: {os.path.basename(csv_file)}")
        else:
            print(f"❌ 検出失敗 (スキップ): {os.path.basename(csv_file)}")

print(f"\n完了！結果を {OUTPUT_TXT_PATH} に保存しました。")
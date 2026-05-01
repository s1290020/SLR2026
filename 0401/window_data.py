import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
import glob
import os
import ast


# --- 1. 設定とカスタムラベル範囲の定義 ---

# 処理対象のフラットCSVファイルがあるディレクトリパス
TARGET_DIR_PATH = '/mnt/d/FRONT/Word/01_results/json/'
OUTPUT_DIR_PATH = '/mnt/d/FRONT/Word/01_results/predicted/'
# ポーズと検出するための確率の閾値
DETECTION_THRESHOLD = 0.8

if not os.path.exists(OUTPUT_DIR_PATH):
    os.makedirs(OUTPUT_DIR_PATH)

def load_annotation_results(txt_path):
    """
    mp4toframe.py (または自動化スクリプト) が吐き出したテキストを読み込み、
    辞書形式に変換する関数
    """
    ranges = {}
    if not os.path.exists(txt_path):
        print(f"警告: アノテーションファイルが見つかりません: {txt_path}")
        return ranges
        
    with open(txt_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if ':' in line:
                try:
                    # 例: 'processed_GX014090_front_windows_flat': [0, 230, 246, 360],
                    key_part, val_part = line.split(':', 1)
                    key = key_part.strip().strip("'")
                    # リスト部分を安全に評価
                    val_str = val_part.strip().rstrip(",")
                    val = ast.literal_eval(val_str)
                    
                    # 辞書のキーをファイル名ベースに合わせるための整形
                    # "processed_hand_landmarks_alphapose_GX..._flat" から "GX..." などを抽出する処理が
                    # 必要な場合はここでキーを整形しますが、今回は元のキーをそのまま使います。
                    ranges[key] = val
                except Exception as e:
                    print(f"行のパースに失敗しました: {line} ({e})")
                    continue
    return ranges

# ★★★ 巨大な辞書を手動で書く代わりに、この1行でファイルから読み込む ★★★
ANNOTATION_FILE_PATH = '/mnt/c/Users/s1290020/Desktop/202601/0401/annotation_results.txt' # 実際のテキストのパスに合わせてください
CUSTOM_RANGES = load_annotation_results(ANNOTATION_FILE_PATH)


def analyze_pose_flat_data(file_path: str, bg_start: int, bg_end: int, pose_start: int, pose_end: int, threshold: float):
    """
    カスタムラベル範囲を使用して、単一のフラットCSVファイルを分析し、結果を保存・可視化する。
    """
    print(f"\n--- 処理開始: {file_path} ---")

    # 出力ファイル名の設定（入力ファイル名に基づいて一意に生成）
    base_name = os.path.splitext(os.path.basename(file_path))[0]
    output_plot_name = os.path.join(OUTPUT_DIR_PATH, f'detection_plot_{base_name}.png') # 修正
    output_result_name = os.path.join(OUTPUT_DIR_PATH, f'prediction_results_{base_name}.csv') # 修正

    # --- ステップ1：データの読み込みとカスタムラベル付け ---
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"エラー: ファイルが見つかりません - {file_path}")
        return
    
    df['label'] = -1 

    # ★ カスタムラベル範囲を適用 ★
    df.loc[(df['start_frame'] >= bg_start) & (df['start_frame'] <= bg_end), 'label'] = 0
    df.loc[(df['start_frame'] >= pose_start) & (df['start_frame'] <= pose_end), 'label'] = 1

    labeled_data = df[df['label'].isin([0, 1])].copy()
    print(f"お手本データ（ラベル 0 or 1）の総数: {len(labeled_data)} (範囲: BG={bg_start}-{bg_end}, POSE={pose_start}-{pose_end})")

    if len(labeled_data) == 0:
        print("エラー: ラベル付けされたデータが0件です。処理をスキップします。")
        return

    # --- ステップ2：モデル訓練 ---
    feature_columns = [col for col in labeled_data.columns if 'feature_' in col]
    X = labeled_data[feature_columns]
    y = labeled_data['label']

    if X.empty or len(X) < 2:
        print("エラー: 学習データが不十分です。処理をスキップします。")
        return
        
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000, class_weight='balanced')
    model.fit(X_train_scaled, y_train)
    print("\n--- モデルの性能評価 (テストデータ) ---")
    y_pred = model.predict(X_test_scaled)
    print(classification_report(y_test, y_pred))


    # --- ステップ3：動画全体への予測と結果格納 ---
    X_all = df[feature_columns]
    X_all_scaled = scaler.transform(X_all)
    probabilities = model.predict_proba(X_all_scaled)[:, 1]
    df['pose_probability'] = probabilities
    print("--- 動画全体への予測が完了 ---")


    # --- ステップ4：結果の可視化 ---
    plt.figure(figsize=(20, 6))
    plt.plot(df['start_frame'], df['pose_probability'], label='Predicted Probability')
    plt.title(f'Pose Detection Probability over Time ({base_name})', fontsize=16)
    plt.xlabel('Start Frame', fontsize=12)
    plt.ylabel('Probability of "Pose" (label=1)', fontsize=12)
    plt.grid(True)
    plt.ylim(-0.05, 1.05) 
    
    # 訓練範囲と閾値の表示
    plt.axhline(y=threshold, color='r', linestyle='--', label=f'Detection Threshold ({threshold})')
    plt.axvspan(pose_start, pose_end, color='green', alpha=0.3, label='Training Data (Label=1)')
    plt.axvspan(bg_start, bg_end, color='gray', alpha=0.3, label='Training Data (Label=0)')
    plt.legend()
    plt.savefig(output_plot_name)
    plt.close()

    # --- 検出リストのコンソール出力と最終結果の保存 ---
    pose_list_df = df[df['pose_probability'] > threshold]
    print(f"\n--- 確率{threshold}以上で検出されたポーズのリスト (抜粋) ---")
    print(pose_list_df[['start_frame', 'pose_probability']].head())
    print(f"\n合計 {len(pose_list_df)} 個のウィンドウ（フレーム）が「ポーズである」と自動検出されました。")

    df.to_csv(output_result_name, index=False)
    print(f"最終予測結果を '{output_result_name}'、グラフを '{output_plot_name}' に保存しました。")
    print("--- 処理完了 ---")


# --- 2. メイン処理: ディレクトリ内の全ファイルを処理 ---

# '01/' ディレクトリ内の '*windows_flat.csv' ファイルパスを取得
csv_files = glob.glob(os.path.join(TARGET_DIR_PATH, '*windows_flat.csv'))

if not csv_files:
    print(f"\n警告: 指定されたディレクトリ '{TARGET_DIR_PATH}' に '*windows_flat.csv' ファイルが見つかりませんでした。")
else:
    print(f"\n検出されたファイル数: {len(csv_files)}")
    for csv_file in csv_files:
        # ファイル名（拡張子なし、パスなし）を取得し、カスタム設定のキーとして使用
        base_file_name_with_ext = os.path.basename(csv_file)
        base_file_name = os.path.splitext(base_file_name_with_ext)[0] 

        if base_file_name in CUSTOM_RANGES:
            ranges = CUSTOM_RANGES[base_file_name]
            # カスタム範囲を引数として関数に渡す
            analyze_pose_flat_data(csv_file, ranges[0], ranges[1], ranges[2], ranges[3], DETECTION_THRESHOLD)
        else:
            # 設定にないファイルはスキップ
            print(f"\n--- スキップ: {csv_file} ---")
            print(f"警告: ファイル名 '{base_file_name}' に対応するカスタム範囲が 'CUSTOM_RANGES' に設定されていません。スキップします。")

print("\n--- すべてのファイルの処理が完了しました。 ---")
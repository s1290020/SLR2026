import pandas as pd
import glob
import os
import re

# --- ★★★ 1. 調査用の設定 ★★★ ---

# 調査したい 'prediction_results_...csv' が入っているディレクトリ
INPUT_DIR = "/mnt/d/FRONT/Word/01_results/predicted/"
# 検出する確率の閾値 (resample_data.py と同じ値)
DETECTION_THRESHOLD = 0.8
# 検出するポーズの最短フレーム数 (resample_data.py と同じ値)
MIN_PEAK_WIDTH = 40

# ★★★ 2. ファイル名と「ポーズ番号(0-9)」の対応表をCSVから読み込む ★★★
POSE_LABELS_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pose_labels.csv')
_df_labels = pd.read_csv(POSE_LABELS_CSV)
POSE_NAME_TO_LABEL_MAP = dict(zip(_df_labels['video_id'], _df_labels['label']))


def investigate_peaks(input_csv_path):
    """
    確率CSVを読み込み、0.8以上の山の「長さ」だけをコンソールに出力する。
    (ファイルは一切作成しない)
    """
    print(f"\n--- 調査開始: {os.path.basename(input_csv_path)} ---")

    try:
        df = pd.read_csv(input_csv_path)
        probabilities = df['pose_probability']
    except Exception as e:
        print(f"エラー: CSVファイルの読み込みに失敗しました: {e}")
        return 0

    # --- 2. 「山」を検出 ---
    above_threshold = probabilities > DETECTION_THRESHOLD
    diff = above_threshold.astype(int).diff()
    peak_starts = df.index[diff == 1].tolist()
    peak_ends = df.index[diff == -1].tolist()
    if above_threshold.iloc[0]:
        peak_starts.insert(0, 0)
    if above_threshold.iloc[-1]:
        peak_ends.append(len(df) - 1)

    if len(peak_starts) == 0:
        print("  > 閾値を超えるポーズが見つかりませんでした。")
        return 0

    # --- 3. 各「山」の長さをチェック ---
    local_max_length = 0
    valid_peak_count = 0

    for start, end in zip(peak_starts, peak_ends):
        segment_length = end - start

        if segment_length < MIN_PEAK_WIDTH:
            continue

        print(f"    - 山を検出: フレーム {start}-{end} (長さ: {segment_length}F)")

        if segment_length > local_max_length:
            local_max_length = segment_length

        valid_peak_count += 1

    print(f"  > 完了: {valid_peak_count}個の有効な山を発見。このファイルの最大長: {local_max_length}F")
    return local_max_length


# --- ★★★ 3. メイン実行部 (調査モード) ★★★ ---
print(f"--- 調査モード開始: {INPUT_DIR} ---")
csv_files_to_process = glob.glob(os.path.join(INPUT_DIR, "prediction_results_*.csv"))

if not csv_files_to_process:
    print(f"エラー: '{INPUT_DIR}' に 'prediction_results_...' で始まるCSVファイルが見つかりません。")
else:
    global_max_length = 0

    for input_file in csv_files_to_process:
        base_name = os.path.basename(input_file)
        m = re.search(r'_(GX\d+)_(?:front|right|left)_windows_flat\.csv$', base_name)
        if m is None or m.group(1) not in POSE_NAME_TO_LABEL_MAP:
            print(f"警告: {base_name} は辞書にないか不正なため、調査をスキップします。")
            continue

        file_max_len = investigate_peaks(input_file)

        if file_max_len > global_max_length:
            global_max_length = file_max_len

    print(f"\n--- {INPUT_DIR} の調査完了 ---")
    print(f"★☆★ このフォルダ（{INPUT_DIR}）の最大長は: {global_max_length} フレームでした ★☆★")

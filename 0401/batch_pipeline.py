"""
batch_pipeline.py
AlphaPose完了後の全下流処理を順番に実行する。

実行順:
  1. jsontocsv.py     — JSON → 手のランドマークCSV
  2. pivot_all_csv.py — CSV → スライディングウィンドウ (npy + flat csv)
  3. segment_extractor.py — 各動画の5ポーズ区間を検出
  4. build_dataset.py — 学習用 dataset_X.npy / dataset_y.npy を構築
  5. train_transformer.py — Transformer を学習
"""
import subprocess
import sys
import os
from datetime import datetime

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
PYTHON = sys.executable

STEPS = [
    ("JSON → CSV変換",        "jsontocsv.py"),
    ("ウィンドウ生成",          "pivot_all_csv.py"),
    ("セグメント検出",          "segment_extractor.py"),
    ("データセット構築",        "build_dataset.py"),
    ("Transformer学習",        "train_transformer.py"),
]

def run_step(name, script):
    path = os.path.join(SCRIPTS_DIR, script)
    print(f"\n{'='*60}")
    print(f"▶  {name}  ({script})")
    print(f"{'='*60}")
    start = datetime.now()
    result = subprocess.run([PYTHON, path], cwd=SCRIPTS_DIR)
    elapsed = datetime.now() - start
    if result.returncode != 0:
        print(f"\n❌ {name} が失敗しました (終了コード: {result.returncode})")
        print("パイプラインを中断します。")
        sys.exit(result.returncode)
    print(f"\n✅ {name} 完了  (所要時間: {elapsed})")

print(f"{'='*60}")
print(f"  下流パイプライン開始: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"{'='*60}")

for name, script in STEPS:
    run_step(name, script)

end_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
print(f"\n{'='*60}")
print(f"  全工程完了！ {end_time}")
print(f"{'='*60}")

# Gmail通知
try:
    import smtplib
    from email.mime.text import MIMEText
    from email.mime.multipart import MIMEMultipart

    GMAIL_USER = "taisei.yaku0512@gmail.com"
    GMAIL_APP_PASSWORD = "lipcimlgbbkiwtzc"

    # データセット情報を取得
    try:
        import numpy as np
        X = np.load(os.path.join(SCRIPTS_DIR, 'dataset_X.npy'))
        y = np.load(os.path.join(SCRIPTS_DIR, 'dataset_y.npy'))
        dataset_info = (f"dataset_X: {X.shape}\n"
                        f"dataset_y: {y.shape}\n"
                        f"クラス数: {len(np.unique(y))}")
    except Exception as e:
        dataset_info = f"データセット情報取得失敗: {e}"

    body = f"""=== 下流パイプライン 完了通知 ===

完了時刻: {end_time}

実行した処理:
  1. JSON → CSV変換
  2. ウィンドウ生成
  3. セグメント検出
  4. データセット構築
  5. Transformer学習

データセット情報:
{dataset_info}

ログ: /mnt/c/Users/s1290020/Desktop/202601/0401/pipeline.log
"""
    msg = MIMEMultipart()
    msg['From']    = GMAIL_USER
    msg['To']      = GMAIL_USER
    msg['Subject'] = "【完了】下流パイプライン処理が終わりました"
    msg.attach(MIMEText(body, 'plain', 'utf-8'))

    with smtplib.SMTP("smtp.gmail.com", 587) as server:
        server.starttls()
        server.login(GMAIL_USER, GMAIL_APP_PASSWORD)
        server.sendmail(GMAIL_USER, GMAIL_USER, msg.as_string())
    print("✅ Gmail通知送信完了")
except Exception as e:
    print(f"⚠️  Gmail通知失敗: {e}")

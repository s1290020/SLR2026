"""
notify_dwpose.py
3時間おとにDWPose処理の進捗をメールで通知する。
完了（3300本）したら完了メールを送って終了。

Usage: python -u scripts/notify_dwpose.py &
"""
import os
import time
import smtplib
import subprocess
from datetime import datetime
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

GMAIL_USER     = "taisei.yaku0512@gmail.com"
GMAIL_APP_PASSWORD = "lipcimlgbbkiwtzc"
TO             = "taisei.yaku0512@gmail.com"
INTERVAL       = 3 * 60 * 60   # 3時間
TOTAL          = 3300
JSON_BASE      = "/mnt/c/Users/s1290020/Desktop/202601/0419/output/json"
LOG_PATH       = "/mnt/c/Users/s1290020/Desktop/202601/0419/output/batch_dwpose.log"


def send_email(subject, body):
    msg = MIMEMultipart()
    msg['From']    = GMAIL_USER
    msg['To']      = TO
    msg['Subject'] = subject
    msg.attach(MIMEText(body, 'plain', 'utf-8'))
    with smtplib.SMTP("smtp.gmail.com", 587) as server:
        server.starttls()
        server.login(GMAIL_USER, GMAIL_APP_PASSWORD)
        server.sendmail(GMAIL_USER, TO, msg.as_string())


def count_json():
    total = 0
    for cam in ['FRONT', 'LEFT', 'RIGHT']:
        d = os.path.join(JSON_BASE, cam)
        if os.path.isdir(d):
            total += len([f for f in os.listdir(d) if f.endswith('.json')])
    return total


def is_process_alive():
    result = subprocess.run(
        ["pgrep", "-f", "batch_dwpose.py"],
        capture_output=True, text=True
    )
    return result.returncode == 0


def get_last_log():
    try:
        result = subprocess.run(
            ["grep", "OK", LOG_PATH],
            capture_output=True, text=True
        )
        lines = result.stdout.strip().splitlines()
        return "\n".join(lines[-3:]) if lines else "（ログなし）"
    except Exception:
        return "（ログ取得失敗）"


def build_body(done, alive):
    pct  = done / TOTAL * 100
    last = get_last_log()
    status = "稼働中" if alive else "⚠️ プロセス停止"
    return (
        f"=== DWPose バッチ処理 進捗通知 ===\n\n"
        f"進捗  : {done} / {TOTAL} 本 ({pct:.1f}%)\n"
        f"状態  : {status}\n"
        f"通知時刻: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        f"--- 直近ログ ---\n{last}\n"
    )


def main():
    print(f"通知スクリプト開始: {INTERVAL//3600}時間おとにメール送信")
    while True:
        time.sleep(INTERVAL)

        done  = count_json()
        alive = is_process_alive()
        now   = datetime.now().strftime('%m/%d %H:%M')

        if done >= TOTAL:
            body = (
                f"=== DWPose バッチ処理 完了！ ===\n\n"
                f"全 {TOTAL} 本の処理が完了しました。\n"
                f"完了時刻: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            )
            send_email("【完了】DWPose バッチ処理が終わりました", body)
            print("完了メール送信 → 通知スクリプト終了")
            break

        subject = f"【DWPose進捗 {now}】{done}/{TOTAL}本完了"
        if not alive:
            subject = f"【⚠️警告】DWPoseプロセス停止 {now}"

        body = build_body(done, alive)
        try:
            send_email(subject, body)
            print(f"メール送信: {subject}")
        except Exception as e:
            print(f"メール送信失敗: {e}")


if __name__ == '__main__':
    main()

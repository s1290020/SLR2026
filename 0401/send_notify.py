import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import subprocess
from datetime import datetime

GMAIL_USER = "taisei.yaku0512@gmail.com"
GMAIL_APP_PASSWORD = "lipcimlgbbkiwtzc"
TO = "taisei.yaku0512@gmail.com"

def send_email(subject, body):
    msg = MIMEMultipart()
    msg['From'] = GMAIL_USER
    msg['To'] = TO
    msg['Subject'] = subject
    msg.attach(MIMEText(body, 'plain', 'utf-8'))

    with smtplib.SMTP("smtp.gmail.com", 587) as server:
        server.starttls()
        server.login(GMAIL_USER, GMAIL_APP_PASSWORD)
        server.sendmail(GMAIL_USER, TO, msg.as_string())

# 進捗サマリーを作成
def get_summary():
    lines = ["=== AlphaPose バッチ処理 完了通知 ===", ""]
    total_done = 0
    for cam in ['FRONT', 'LEFT', 'RIGHT']:
        for pid in range(1, 12):
            p = f"{pid:02d}"
            out = f"/mnt/d/{cam}/Word/{p}_results/json/"
            try:
                count = len([f for f in __import__('os').listdir(out) if f.endswith('.json')])
                lines.append(f"  {cam}/{p}: {count}本")
                total_done += count
            except FileNotFoundError:
                pass
    lines.append("")
    lines.append(f"合計完了: {total_done}本")
    lines.append(f"完了時刻: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    return "\n".join(lines)

if __name__ == "__main__":
    body = get_summary()
    send_email("【完了】AlphaPose バッチ処理が終わりました", body)
    print("メール送信完了")

#!/bin/bash
TRAIN_PID=711205
LOG=/mnt/c/Users/s1290020/Desktop/202601/0401/train_v7.log

while true; do
    sleep 10800
    LOG_TAIL=$(tail -30 "$LOG" 2>/dev/null)
    PROC=$(ps -p $TRAIN_PID -o pid,etime,%cpu,stat 2>/dev/null || echo "プロセス終了済み")
    python3 -c "
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime

body = '''=== 定期進捗レポート（3時間ごと）===
確認時刻: $(date '+%Y-%m-%d %H:%M:%S')

【プロセス状態 (PID: $TRAIN_PID)】
$PROC

【train_v5.log（末尾30行）】
$LOG_TAIL
'''

msg = MIMEMultipart()
msg['From'] = msg['To'] = 'taisei.yaku0512@gmail.com'
msg['Subject'] = '【定期報告】学習進捗レポート (train_v5)'
msg.attach(MIMEText(body, 'plain', 'utf-8'))
with smtplib.SMTP('smtp.gmail.com', 587) as s:
    s.starttls()
    s.login('taisei.yaku0512@gmail.com', 'lipcimlgbbkiwtzc')
    s.sendmail('taisei.yaku0512@gmail.com', 'taisei.yaku0512@gmail.com', msg.as_string())
print('送信完了')
"
done

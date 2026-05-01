"""
make_slides_v4.py
Transformerを用いた手話100クラス分類の精度向上 — 10枚構成
"""
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

C_BG     = RGBColor(0x1E, 0x1E, 0x2E)
C_CARD   = RGBColor(0x31, 0x32, 0x44)
C_DARK   = RGBColor(0x1A, 0x1B, 0x2B)
C_ACCENT = RGBColor(0x89, 0xB4, 0xFA)
C_GREEN  = RGBColor(0xA6, 0xE3, 0xA1)
C_YELLOW = RGBColor(0xF9, 0xE2, 0xAF)
C_RED    = RGBColor(0xF3, 0x8B, 0xA8)
C_WHITE  = RGBColor(0xFF, 0xFF, 0xFF)
C_SUB    = RGBColor(0xBA, 0xC2, 0xDE)
C_PURPLE = RGBColor(0xCB, 0xA6, 0xF7)
C_TEAL   = RGBColor(0x94, 0xE2, 0xD5)

SLIDE_W = Inches(13.33)
SLIDE_H = Inches(7.5)

prs = Presentation()
prs.slide_width  = SLIDE_W
prs.slide_height = SLIDE_H
blank = prs.slide_layouts[6]


# ── ヘルパー ───────────────────────────────────────────────────────

def new_slide():
    s = prs.slides.add_slide(blank)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = C_BG
    return s

def box(slide, x, y, w, h, fill=C_CARD, lc=None, lw=1.2):
    sh = slide.shapes.add_shape(1, x, y, w, h)
    sh.fill.solid(); sh.fill.fore_color.rgb = fill
    if lc: sh.line.color.rgb = lc; sh.line.width = Pt(lw)
    else:   sh.line.fill.background()
    return sh

def tf_set(shape, lines, size=13, bold=False, color=C_WHITE,
           align=PP_ALIGN.LEFT, italic=False,
           mt=6, mb=6, ml=10, mr=8):
    tf = shape.text_frame; tf.word_wrap = True
    tf.margin_top=Pt(mt); tf.margin_bottom=Pt(mb)
    tf.margin_left=Pt(ml); tf.margin_right=Pt(mr)
    first = True
    for line in lines:
        t,c,s,b = (line,color,size,bold) if isinstance(line,str) else line
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False; p.alignment = align
        r = p.add_run()
        r.text=t; r.font.size=Pt(s); r.font.bold=b
        r.font.italic=italic; r.font.color.rgb=c

def header(slide, slide_num, title, subtitle=None, accent=C_ACCENT):
    # 左端のカラーバー
    box(slide, Inches(0), Inches(0), Inches(0.08), SLIDE_H, fill=accent)
    # スライド番号
    nb = box(slide, Inches(0.15), Inches(0.18), Inches(0.55), Inches(0.52), fill=accent)
    tf_set(nb, [(str(slide_num), C_BG, 18, True)], align=PP_ALIGN.CENTER, mt=6)
    # タイトル
    tb = box(slide, Inches(0.82), Inches(0.18), Inches(12.3), Inches(0.52), fill=C_BG)
    tf_set(tb, [(title, accent, 22, True)], mt=8)
    # サブタイトル
    if subtitle:
        sb = box(slide, Inches(0.82), Inches(0.72), Inches(12.3), Inches(0.28), fill=C_BG)
        tf_set(sb, [(subtitle, C_SUB, 11, False)], mt=4, italic=True)

def card(slide, x, y, w, h, title, items,
         tc=C_ACCENT, bc=C_WHITE, ts=13, bs=12, fill=C_CARD, lc=None):
    sh = box(slide, x, y, w, h, fill=fill, lc=lc)
    tf = sh.text_frame; tf.word_wrap=True
    tf.margin_top=Pt(8); tf.margin_left=Pt(12); tf.margin_right=Pt(8)
    p = tf.paragraphs[0]; r = p.add_run()
    r.text=title; r.font.size=Pt(ts); r.font.bold=True; r.font.color.rgb=tc
    tf.add_paragraph().add_run().text=""
    for item in items:
        p2=tf.add_paragraph(); r2=p2.add_run()
        r2.text=item; r2.font.size=Pt(bs); r2.font.color.rgb=bc

def bignum(slide, x, y, w, h, num, label, nc=C_GREEN, fill=C_CARD):
    sh = box(slide, x, y, w, h, fill=fill)
    tf = sh.text_frame; tf.margin_top=Pt(16)
    p = tf.paragraphs[0]; p.alignment=PP_ALIGN.CENTER
    r = p.add_run(); r.text=num; r.font.size=Pt(40); r.font.bold=True; r.font.color.rgb=nc
    p2=tf.add_paragraph(); p2.alignment=PP_ALIGN.CENTER
    r2=p2.add_run(); r2.text=label; r2.font.size=Pt(11); r2.font.color.rgb=C_SUB

def bullet_row(slide, x, y, w, h, icon, text, col=C_WHITE, fill=C_CARD, size=14):
    sh = box(slide, x, y, w, h, fill=fill)
    tf = sh.text_frame; tf.word_wrap=True
    tf.margin_left=Pt(12); tf.margin_top=Pt(9)
    p = tf.paragraphs[0]
    r1=p.add_run(); r1.text=icon+"  "; r1.font.size=Pt(size+2)
    r2=p.add_run(); r2.text=text; r2.font.size=Pt(size); r2.font.bold=True; r2.font.color.rgb=col

def divider(slide, y, color=C_ACCENT, alpha=0.4):
    ln = box(slide, Inches(0.82), y, Inches(12.3), Inches(0.025), fill=color)


# ══════════════════════════════════════════════════════════════════
# Slide 1: タイトル
# ══════════════════════════════════════════════════════════════════
s = new_slide()
box(s, Inches(0), Inches(0), Inches(0.08), SLIDE_H, fill=C_ACCENT)

# メインタイトル
t = box(s, Inches(0.6), Inches(1.6), Inches(12.1), Inches(1.5), fill=C_BG)
tf_set(t, [("Transformerを用いた", C_WHITE, 34, True),
           ("手話100クラス分類の精度向上", C_ACCENT, 38, True)],
       align=PP_ALIGN.CENTER, mt=10)

# サブタイトル
st = box(s, Inches(0.6), Inches(3.15), Inches(12.1), Inches(0.5), fill=C_BG)
tf_set(st, [("Sign Language Recognition — From 3.9% to 94.4% Accuracy", C_SUB, 15, False)],
       align=PP_ALIGN.CENTER, italic=True)

# 3つの数値
for i,(num,lbl,col) in enumerate([("3.9%","改善前",C_RED),("→","",C_SUB),("94.4%","改善後",C_GREEN)]):
    bx = box(s, Inches(1.9+i*3.15), Inches(4.0), Inches(2.9), Inches(1.8))
    tf = bx.text_frame; tf.margin_top=Pt(18)
    p=tf.paragraphs[0]; p.alignment=PP_ALIGN.CENTER
    r=p.add_run(); r.text=num; r.font.size=Pt(40 if num!="→" else 30)
    r.font.bold=True; r.font.color.rgb=col
    p2=tf.add_paragraph(); p2.alignment=PP_ALIGN.CENTER
    r2=p2.add_run(); r2.text=lbl; r2.font.size=Pt(13); r2.font.color.rgb=C_SUB

# フッター
ft = box(s, Inches(0.6), Inches(6.8), Inches(12.1), Inches(0.35), fill=C_BG)
tf_set(ft, [("100クラス  |  11名  |  3カメラ(FRONT/LEFT/RIGHT)  |  AlphaPose + Transformer Encoder", C_SUB, 11, False)],
       align=PP_ALIGN.CENTER)


# ══════════════════════════════════════════════════════════════════
# Slide 2: 研究背景
# ══════════════════════════════════════════════════════════════════
s = new_slide()
header(s, 2, "研究背景", "長回しデータに含まれる5回反復動作の課題", accent=C_ACCENT)

# 動画の構造説明
card(s, Inches(0.3), Inches(1.15), Inches(4.5), Inches(5.95),
     "データの構造", [
         "・対象: 日本手話 100単語クラス",
         "・参加者: 11名",
         "・カメラ: 3方向 (FRONT/LEFT/RIGHT)",
         "・動画総数: 3,300本",
         "",
         "【1本の動画の中身】",
         "  待機 → 手話×5回 → 待機",
         "  ↑長回し録画 (~1,700フレーム/本)",
         "",
         "・AlphaPoseで骨格推定",
         "  → 21点×両手×3軸 = 126次元",
     ], tc=C_ACCENT, bs=12)

# タイムライン図
tl_y = Inches(1.5)
tl_h = Inches(0.8)
segments = [
    (0.0, 0.15, "待機",  C_DARK, C_SUB),
    (0.15,0.30, "動作①", C_GREEN, C_DARK),
    (0.30,0.42, "待機",  C_DARK, C_SUB),
    (0.42,0.57, "動作②", C_GREEN, C_DARK),
    (0.57,0.68, "待機",  C_DARK, C_SUB),
    (0.68,0.82, "動作③", C_GREEN, C_DARK),
    (0.82,0.90, "待機",  C_DARK, C_SUB),
    (0.90,1.00, "動作④⑤", C_GREEN, C_DARK),
]
tl_x0, tl_w = Inches(5.1), Inches(7.9)
lbl = box(s, tl_x0, Inches(1.15), tl_w, Inches(0.35), fill=C_BG)
tf_set(lbl, [("1本の動画タイムライン (~1,700フレーム)", C_SUB, 11, False)], italic=True)
for (r0,r1,name,fc,tc2) in segments:
    bx = box(s, tl_x0+tl_w*r0, Inches(1.55), tl_w*(r1-r0)-Inches(0.03), tl_h, fill=fc)
    tf_set(bx, [(name, tc2, 10, True)], align=PP_ALIGN.CENTER, mt=22)

# 課題
card(s, Inches(5.1), Inches(2.6), Inches(7.9), Inches(4.5),
     "課題 — なぜ難しいか",
     ["① 待機時間がノイズとして混入",
      "   → 手が静止したフレームも学習データに",
      "",
      "② 動作区間の境界が動画ごとに異なる",
      "   → 固定ウィンドウでは捉えきれない",
      "",
      "③ 5回の動作を個別サンプルとして扱えない",
      "   → 単純な分割では動作の境界が曖昧",
      "",
      "→ 正確な動作区間の自動抽出が必要"],
     tc=C_YELLOW, bs=12)


# ══════════════════════════════════════════════════════════════════
# Slide 3: 初期の壁
# ══════════════════════════════════════════════════════════════════
s = new_slide()
header(s, 3, "初期の壁", "バグとノイズにより精度3.9%からのスタート", accent=C_RED)

bignum(s, Inches(0.3), Inches(1.15), Inches(3.5), Inches(2.2),
       "3.9%", "初期 Val Accuracy\n(100クラス・ランダム比=1%)", nc=C_RED)

card(s, Inches(4.1), Inches(1.15), Inches(4.3), Inches(2.2),
     "Bug 1: 特徴量インデックスの誤り",
     ["pivot後の実際の列順:",
      "  Left_x_0, Right_x_0, Left_y_0 ... (interleaved)",
      "コードの仮定 (誤): [0:21]=Left_x全点",
      "→ 手首補正がデータを完全に破壊"],
     tc=C_RED, bs=11)

card(s, Inches(8.65), Inches(1.15), Inches(4.3), Inches(2.2),
     "Bug 2: StandardScalerの誤適用",
     ["誤: X.reshape(N, T*F)  → 3780個の統計",
      "   時刻tとt+1が別々にスケーリング",
      "正: X.reshape(N*T, F)  → 126個の統計",
      "   全サンプル・全時刻で一貫したスケール"],
     tc=C_RED, bs=11)

# 旧パイプラインの問題
card(s, Inches(0.3), Inches(3.55), Inches(12.7), Inches(3.55),
     "旧パイプラインの問題点（Sliding Window方式）",
     ["① WINDOW_SIZE=30, STRIDE=1 で大量のウィンドウを生成",
      "   → 待機中の「手が動いていない30フレーム」も学習データとして混入",
      "",
      "② セグメント内から5個をランダムサンプリング",
      "   → 動作の断片(途中・終わり際)を学習してしまう",
      "",
      "③ ピーク検出はしていたが、区間幅が固定 ±250フレーム",
      "   → 動作本体より待機時間の方が多く含まれるケースも",
      "",
      "→ 上記2バグ + ノイズまみれのデータの組み合わせで 3.9% に"],
     tc=C_RED, bs=12)


# ══════════════════════════════════════════════════════════════════
# Slide 4: 改善フェーズ1
# ══════════════════════════════════════════════════════════════════
s = new_slide()
header(s, 4, "改善フェーズ1", "バグ修正とLabel Smoothingによる89.6%への到達", accent=C_YELLOW)

bignum(s, Inches(0.3), Inches(1.15), Inches(3.2), Inches(2.0),
       "89.6%", "修正後 Val Accuracy\n(train_v4)", nc=C_YELLOW)

# 矢印
arr = box(s, Inches(3.7), Inches(1.7), Inches(0.6), Inches(0.7), fill=C_BG)
tf_set(arr, [("→", C_SUB, 28, True)], align=PP_ALIGN.CENTER, mt=8)

bignum(s, Inches(4.5), Inches(1.15), Inches(3.2), Inches(2.0),
       "+85.7pt", "バグ修正だけで\n3.9% → 89.6%", nc=C_GREEN)

card(s, Inches(8.1), Inches(1.15), Inches(4.9), Inches(2.0),
     "追加: Label Smoothing",
     ["CrossEntropyLoss(label_smoothing=0.1)",
      "過学習を抑制し汎化性能を向上",
      "学習後半のval_acc安定化に貢献"],
     tc=C_YELLOW, bs=12)

# 修正内容詳細
card(s, Inches(0.3), Inches(3.35), Inches(6.1), Inches(3.85),
     "Bug 1 修正: 正しい特徴量インデックス",
     ["# pivot後の実際の構造:",
      "# k*6+0: Left_x_k  k*6+1: Right_x_k",
      "# k*6+2: Left_y_k  k*6+3: Right_y_k",
      "",
      "left_x_idx  = [k*6+0 for k in range(21)]",
      "left_y_idx  = [k*6+2 for k in range(21)]",
      "right_x_idx = [k*6+1 for k in range(21)]",
      "right_y_idx = [k*6+3 for k in range(21)]",
      "",
      "X[:,:,left_x_idx]  -= X[:,:,[0]]  # 手首基準"],
     tc=C_GREEN, bs=11)

card(s, Inches(6.6), Inches(3.35), Inches(6.4), Inches(3.85),
     "Bug 2 修正: 正しい正規化",
     ["# 修正前 (誤): 時刻×特徴を独立に正規化",
      "X_flat = X.reshape(N, -1)          # (N, T*F)",
      "scaler.fit_transform(X_flat)",
      "# → 3780個の統計 ← 誤り",
      "",
      "# 修正後 (正): 特徴量次元で正規化",
      "X_2d = X.reshape(N*T, F)           # (N*T, F)",
      "scaler.fit_transform(X_2d)",
      "# → 126個の統計 ← 正しい"],
     tc=C_GREEN, bs=11)


# ══════════════════════════════════════════════════════════════════
# Slide 5: 新たな課題
# ══════════════════════════════════════════════════════════════════
s = new_slide()
header(s, 5, "新たな課題", "類似動作（クラス23と72等）の混同と精度の頭打ち", accent=C_YELLOW)

bignum(s, Inches(0.3), Inches(1.15), Inches(3.2), Inches(2.0),
       "89.6%", "train_v4の天井\n300Epoch学習後", nc=C_YELLOW)

card(s, Inches(3.8), Inches(1.15), Inches(9.2), Inches(2.0),
     "混同行列の分析結果 (train_v4)",
     ["最大誤分類: クラス72→クラス23 / クラス98→クラス80  (各8回)",
      "クラス23↔72 が相互に混同  → 動作が類似している可能性",
      "ワースト正答率: クラス25 = 76.1%  (学習が偏っている証拠)"],
     tc=C_YELLOW, bs=13)

card(s, Inches(0.3), Inches(3.35), Inches(6.1), Inches(3.85),
     "問題①: Sliding Windowの根本的な限界",
     ["WINDOW_SIZE=30フレーム = 約1秒",
      "→ 手話1動作(平均 120〜160フレーム)の",
      "  わずか1/5〜1/4しか見ていない",
      "",
      "動作の「開始・中盤・終わり」の",
      "どの断片が選ばれるかはランダム",
      "→ モデルが動作の全体構造を学習できない",
      "",
      "→ 類似した「部分動作」を持つクラスを",
      "  区別できなくなる"],
     tc=C_RED, bs=12)

card(s, Inches(6.6), Inches(3.35), Inches(6.4), Inches(3.85),
     "問題②: 待機時間の混入",
     ["セグメント区間 = ピーク ± 250フレーム",
      "→ 動作前後の待機フレームが大量混入",
      "",
      "「手が太もものの上にある」フレームを",
      "学習データとして誤って使用",
      "",
      "→ クラスに無関係な特徴(手の静止位置)",
      "  を学習してしまう",
      "→ 汎化性能が頭打ちに"],
     tc=C_RED, bs=12)


# ══════════════════════════════════════════════════════════════════
# Slide 6: 提案手法
# ══════════════════════════════════════════════════════════════════
s = new_slide()
header(s, 6, "提案手法", "Action Localization — 動作区間の自動抽出", accent=C_PURPLE)

# 中央のコンセプト図
concept = box(s, Inches(3.9), Inches(1.15), Inches(5.5), Inches(1.4), fill=C_PURPLE, lc=None)
tf_set(concept, [("Action Localization", C_BG, 26, True)], align=PP_ALIGN.CENTER, mt=14)

card(s, Inches(0.3), Inches(2.75), Inches(4.2), Inches(4.45),
     "Why: なぜ必要か",
     ["手話認識の本質は",
      "「動作の全体的な変化」",
      "",
      "待機中の静止フレームは",
      "クラスの識別に無関係",
      "",
      "動作の「始まり〜終わり」を",
      "正確に切り出すことで:",
      "・ノイズの排除",
      "・動作全体の学習が可能に",
      "・サンプル品質の向上"],
     tc=C_PURPLE, bs=12)

card(s, Inches(4.8), Inches(2.75), Inches(4.1), Inches(4.45),
     "How: 実装方法",
     ["① フレーム間移動量を計算",
      "   velocity = |frame[t] - frame[t-1]|",
      "",
      "② 移動量を平滑化 (window=15)",
      "",
      "③ find_peaks で5回のピーク検出",
      "   distance=80, prominence=0.05",
      "",
      "④ 閾値(peak×0.15)で",
      "   動作の開始・終了を決定",
      "",
      "⑤ 60フレームにダウンサンプリング"],
     tc=C_PURPLE, bs=12)

card(s, Inches(9.1), Inches(2.75), Inches(3.9), Inches(4.45),
     "Result: 何が変わったか",
     ["1動画5サンプルを",
      "正確に切り出し",
      "",
      "クラス別サンプル数:",
      "min 163 / max 165",
      "(ほぼ完全に均一!)",
      "",
      "ピーク検出成功率:",
      "3,300本中3,298本",
      "(99.9%)",
      "",
      "→ データ品質が劇的に向上"],
     tc=C_GREEN, bs=12)


# ══════════════════════════════════════════════════════════════════
# Slide 7: 実装詳細
# ══════════════════════════════════════════════════════════════════
s = new_slide()
header(s, 7, "実装詳細", "手首の速度（Velocity）ベースのピーク検知と60フレームサンプリング", accent=C_TEAL)

# コード
code_lines = [
    "def detect_action_segments(frames):  # frames: (n_frames, 126)",
    "    # ① フレーム間差分 → 移動量(velocity)",
    "    diff     = np.abs(np.diff(frames, axis=0)).sum(axis=1)",
    "    movement = smooth(diff, window=15)          # 平滑化",
    "    movement_norm = movement / movement.max()    # 0〜1正規化",
    "",
    "    # ② ピーク検出 (5回の手話動作)",
    "    peaks, _ = find_peaks(movement_norm,",
    "                          distance=80,          # 最小間隔80f",
    "                          prominence=0.05)      # 最小突出度",
    "",
    "    # ③ 動作の開始・終了をthresholdで決定",
    "    for peak_idx in peaks:",
    "        threshold = movement_norm[peak_idx] * 0.15",
    "        start = peak_idx",
    "        while start > 0 and movement_norm[start] > threshold:",
    "            start -= 1   # 後退して動作開始点を探す",
    "        end = peak_idx",
    "        while end < len-1 and movement_norm[end] > threshold:",
    "            end   += 1   # 前進して動作終了点を探す",
    "",
    "def downsample(seg_frames, target=60):",
    "    idx = np.linspace(0, len-1, target, dtype=int)",
    "    return seg_frames[idx]           # 等間隔60点を選択",
]
cb = box(s, Inches(0.3), Inches(1.15), Inches(7.7), Inches(6.0), fill=C_DARK)
tf = cb.text_frame; tf.word_wrap=True
tf.margin_top=Pt(10); tf.margin_left=Pt(12); tf.margin_right=Pt(8)
first=True
for line in code_lines:
    col = C_TEAL if line.startswith("def ") else (C_GREEN if "#" in line else C_WHITE)
    if "#" in line and not line.startswith("def"):
        parts = line.split("#",1)
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first=False
        r1=p.add_run(); r1.text=parts[0]; r1.font.size=Pt(9.5); r1.font.color.rgb=C_WHITE
        r2=p.add_run(); r2.text="#"+parts[1]; r2.font.size=Pt(9.5); r2.font.color.rgb=C_GREEN
    else:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first=False
        r=p.add_run(); r.text=line; r.font.size=Pt(9.5); r.font.color.rgb=col

# 右側: パラメータと結果
card(s, Inches(8.3), Inches(1.15), Inches(4.7), Inches(2.8),
     "パラメータ設定",
     ["SMOOTH_WINDOW    = 15",
      "PEAK_DISTANCE    = 80 フレーム",
      "PEAK_PROMINENCE  = 0.05",
      "VALLEY_THRESHOLD = 0.15 (閾値率)",
      "TARGET_FRAMES    = 60",
      "TARGET_PEAKS     = 5"],
     tc=C_TEAL, bs=12)

card(s, Inches(8.3), Inches(4.15), Inches(4.7), Inches(3.0),
     "データセット変化",
     ["旧 (Sliding Window):",
      "  (86,074, 30, 126)",
      "  クラス別: 780〜945サンプル",
      "",
      "新 (Action Localization):",
      "  (16,497, 60, 126)",
      "  クラス別: 163〜165サンプル",
      "  → 均一でノイズのない高品質データ"],
     tc=C_GREEN, bs=12)


# ══════════════════════════════════════════════════════════════════
# Slide 8: 実験結果
# ══════════════════════════════════════════════════════════════════
s = new_slide()
header(s, 8, "実験結果", "精度94.4%達成 — Epoch 6で68%という爆速の立ち上がり", accent=C_GREEN)

for i,(num,lbl,col) in enumerate([
    ("94.4%", "最高 Val Accuracy\n(train_v7)", C_GREEN),
    ("16,497","総サンプル数\n(N, 60, 126)",    C_ACCENT),
    ("Ep.6",  "val_acc 68%達成\n(爆速立ち上がり)", C_YELLOW),
    ("300",   "学習エポック数\n(seed=42固定)", C_WHITE),
]):
    bignum(s, Inches(0.3+i*3.25), Inches(1.15), Inches(3.1), Inches(2.0),
           num, lbl, nc=col)

# 学習曲線（擬似）
lc_x, lc_y = Inches(0.3), Inches(3.35)
lc_w, lc_h = Inches(6.4), Inches(3.85)
lc_bg = box(s, lc_x, lc_y, lc_w, lc_h, fill=C_DARK)
tf_set(lc_bg, [("学習曲線 (val_acc)", C_SUB, 11, False)], mt=6, ml=12, italic=True)

# 代表エポックのテーブル
milestones = [
    ("Epoch 1",  "8.1%",  "←スタート時点で既に旧最高値(3.9%)の2倍"),
    ("Epoch 6",  "68.3%", "←わずか6エポックで68%突破"),
    ("Epoch 72", "91.0%", "←初めて91%を突破"),
    ("Epoch 102","92.3%", "←92%台に到達"),
    ("Epoch 300","94.4%", "←最終値・最高値"),
]
for i,(ep,acc,note) in enumerate(milestones):
    ry = lc_y + Inches(0.6) + i*Inches(0.6)
    eb = box(s, lc_x+Inches(0.2), ry, Inches(1.2), Inches(0.52), fill=C_CARD)
    tf_set(eb, [(ep, C_SUB, 11, False)], align=PP_ALIGN.CENTER, mt=10)
    ab = box(s, lc_x+Inches(1.55), ry, Inches(1.1), Inches(0.52), fill=C_GREEN if float(acc.replace('%',''))>90 else C_CARD)
    col = C_DARK if float(acc.replace('%',''))>90 else C_GREEN
    tf_set(ab, [(acc, col, 13, True)], align=PP_ALIGN.CENTER, mt=8)
    nb = box(s, lc_x+Inches(2.8), ry, Inches(3.45), Inches(0.52), fill=C_DARK)
    tf_set(nb, [(note, C_SUB, 10, False)], mt=10, ml=6, italic=True)

card(s, Inches(7.0), Inches(3.35), Inches(6.0), Inches(3.85),
     "train_v7 学習設定",
     ["Optimizer  : Adam (lr=3e-4)",
      "Scheduler  : CosineAnnealingLR",
      "Loss       : CrossEntropyLoss (smoothing=0.1)",
      "Batch size : 128",
      "Epochs     : 300  (seed=42)",
      "d_model    : 256  |  nhead: 8",
      "num_layers : 6    |  ffn: 1024",
      "Sampler    : WeightedRandomSampler",
      "Augment    : Gaussian Noise + TimeStretch",
      "             (弱点クラス10個に適用)",
      "Workers    : num_workers=4, pin_memory=True"],
     tc=C_ACCENT, bs=11)


# ══════════════════════════════════════════════════════════════════
# Slide 9: 弱点分析
# ══════════════════════════════════════════════════════════════════
s = new_slide()
header(s, 9, "弱点分析", "ワーストクラスの底上げ（最低76.1% → 81.5%）と混同の激減", accent=C_YELLOW)

# 比較テーブル
comparisons = [
    ("最高 val_acc",        "89.6%",  "94.4%",  C_GREEN),
    ("最大誤分類数",         "8回",    "3回",    C_GREEN),
    ("ワースト正答率",       "76.1%",  "81.5%",  C_GREEN),
    ("混同ペアのクラス",     "23↔72\n(8回×2方向)", "23↔72\n(3回×2方向)", C_YELLOW),
]
hdr_y = Inches(1.15)
cols_x = [Inches(0.3), Inches(4.5), Inches(7.7), Inches(10.5)]
cols_w = [Inches(4.1), Inches(3.1), Inches(2.7), Inches(2.5)]
hdrs   = ["指標", "train_v4", "train_v7", "変化"]
for j,(h2,cx,cw) in enumerate(zip(hdrs,cols_x,cols_w)):
    b=box(s,cx,hdr_y,cw,Inches(0.45),fill=C_CARD)
    tf_set(b,[(h2,C_ACCENT,12,True)],align=PP_ALIGN.CENTER,mt=8)
for i,(metric,v4,v7,col) in enumerate(comparisons):
    ry = hdr_y+Inches(0.5)+i*Inches(0.65)
    for val,cx,cw in zip([metric,v4,v7,"↑改善"],[*cols_x],[*cols_w]):
        fc = col if val=="↑改善" else C_DARK
        tc2= C_DARK if val=="↑改善" else (col if val in [v7] else C_WHITE)
        b=box(s,cx,ry,cw,Inches(0.58),fill=fc)
        tf_set(b,[(val,tc2,11,val=="↑改善")],align=PP_ALIGN.CENTER,mt=10)

# ワースト10比較
card(s, Inches(0.3), Inches(4.0), Inches(6.1), Inches(3.2),
     "ワーストクラス 正答率比較",
     ["train_v4 ワースト",
      "  1位: クラス25  76.1%",
      "  2位: クラス06  80.5%",
      "  3位: クラス63  81.4%",
      "",
      "train_v7 ワースト",
      "  1位: クラス51  81.5%  (+5.4pt)",
      "  2位: クラス48  81.6%",
      "  3位: クラス92  82.1%"],
     tc=C_YELLOW, bs=12)

card(s, Inches(6.6), Inches(4.0), Inches(6.4), Inches(3.2),
     "残る課題: クラス23↔72の相互混同",
     ["両バージョンで同じペアが混同",
      "→ 動作そのものが酷似している可能性",
      "",
      "考えられる原因:",
      "・手首の軌跡が類似",
      "・指の形状が判別に必要だが",
      "  AlphaPoseで検出困難なケース",
      "",
      "→ 動画を実際に確認して原因特定が必要"],
     tc=C_RED, bs=12)


# ══════════════════════════════════════════════════════════════════
# Slide 10: 今後の展望
# ══════════════════════════════════════════════════════════════════
s = new_slide()
header(s, 10, "今後の展望", "未知話者テストおよびリアルタイムシステムへの応用", accent=C_ACCENT)

roadmap = [
    ("🔬", "未知話者テスト (Leave-One-Subject-Out)",
     "11名のうち1名を検証用に分離し残り10名で学習。",
     "参加者間の汎化性能を定量評価する。", C_ACCENT),
    ("🔗", "3カメラアンサンブル (FRONT / LEFT / RIGHT)",
     "各カメラの予測確率を結合し最終判定。",
     "単一カメラより5〜10%の精度向上を期待。", C_PURPLE),
    ("🔍", "クラス23・72の類似動作分析",
     "混同しやすいペアの動作を可視化。",
     "追加特徴量(指の曲げ角度等)の検討。", C_YELLOW),
    ("⚡", "リアルタイム推論システムの実装",
     "Webカメラ入力 → Action Localization → Transformer推論。",
     "目標レイテンシ: 200ms以内。", C_GREEN),
    ("📄", "論文・発表資料の作成",
     "Action Localizationの有効性を定量的に示す実験設計。",
     "比較手法(CNN/LSTM/GCN)との性能比較。", C_TEAL),
]

for i,(icon,title,desc1,desc2,col) in enumerate(roadmap):
    y = Inches(1.25+i*1.18)
    ib = box(s, Inches(0.3), y, Inches(0.7), Inches(1.0), fill=C_DARK)
    tf_set(ib, [(icon, col, 26, False)], align=PP_ALIGN.CENTER, mt=22)
    tb2 = box(s, Inches(1.1), y, Inches(11.9), Inches(0.42), fill=col, lc=None)
    tf_set(tb2, [(title, C_BG, 14, True)], mt=8, ml=12)
    db = box(s, Inches(1.1), y+Inches(0.44), Inches(11.9), Inches(0.55), fill=C_DARK)
    tf_set(db, [(desc1+"  "+desc2, C_SUB, 11, False)], mt=10, ml=14)

# フッター
ft = box(s, Inches(0.3), Inches(7.1), Inches(12.7), Inches(0.28), fill=C_BG)
tf_set(ft, [("目標: 未知話者でも90%以上を維持し、リアルタイムシステムに組み込む", C_SUB, 11, False)],
       align=PP_ALIGN.CENTER, italic=True)


# ══════════════════════════════════════════════════════════════════
OUT = "/mnt/c/Users/s1290020/Desktop/202601/0401/sign_language_report.pptx"
prs.save(OUT)
print(f"保存完了: {OUT}")
print(f"スライド数: {len(prs.slides)} 枚")

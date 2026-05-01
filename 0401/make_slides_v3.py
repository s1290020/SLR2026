"""
make_slides_v3.py
手話認識システム — 精度改善レポート (3.9% → 94.4%)
"""
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

# ── カラーパレット ─────────────────────────────────────────────────
C_BG     = RGBColor(0x1E, 0x1E, 0x2E)
C_CARD   = RGBColor(0x31, 0x32, 0x44)
C_DARK   = RGBColor(0x28, 0x29, 0x3A)
C_ACCENT = RGBColor(0x89, 0xB4, 0xFA)
C_GREEN  = RGBColor(0xA6, 0xE3, 0xA1)
C_YELLOW = RGBColor(0xF9, 0xE2, 0xAF)
C_RED    = RGBColor(0xF3, 0x8B, 0xA8)
C_WHITE  = RGBColor(0xFF, 0xFF, 0xFF)
C_SUB    = RGBColor(0xBA, 0xC2, 0xDE)

SLIDE_W = Inches(13.33)
SLIDE_H = Inches(7.5)

prs = Presentation()
prs.slide_width  = SLIDE_W
prs.slide_height = SLIDE_H
blank = prs.slide_layouts[6]


# ── ヘルパー関数 ───────────────────────────────────────────────────

def new_slide():
    s = prs.slides.add_slide(blank)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = C_BG
    return s


def box(slide, x, y, w, h, fill=C_CARD, line_color=None):
    sh = slide.shapes.add_shape(1, x, y, w, h)
    sh.fill.solid(); sh.fill.fore_color.rgb = fill
    if line_color:
        sh.line.color.rgb = line_color; sh.line.width = Pt(1.2)
    else:
        sh.line.fill.background()
    return sh


def txt(shape, lines, size=13, bold=False, color=C_WHITE,
        align=PP_ALIGN.LEFT, italic=False):
    tf = shape.text_frame
    tf.word_wrap = True
    tf.margin_top = Pt(6); tf.margin_bottom = Pt(6)
    tf.margin_left = Pt(10); tf.margin_right = Pt(8)
    first = True
    for line in lines:
        if isinstance(line, str):
            t, c, s, b = line, color, size, bold
        else:
            t, c, s, b = line
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.alignment = align
        r = p.add_run()
        r.text = t; r.font.size = Pt(s)
        r.font.bold = b; r.font.italic = italic
        r.font.color.rgb = c


def header(slide, text, sub=None):
    h = box(slide, Inches(0.3), Inches(0.15), Inches(12.73), Inches(0.82), fill=C_CARD)
    txt(h, [(text, C_ACCENT, 24, True)], align=PP_ALIGN.LEFT)
    if sub:
        s2 = box(slide, Inches(0.3), Inches(0.97), Inches(12.73), Inches(0.3), fill=C_BG)
        txt(s2, [(sub, C_SUB, 11, False)], italic=True)


def card(slide, x, y, w, h, title, items,
         tc=C_ACCENT, bc=C_WHITE, ts=13, bs=12):
    sh = box(slide, x, y, w, h)
    tf = sh.text_frame; tf.word_wrap = True
    tf.margin_top = Pt(8); tf.margin_left = Pt(10); tf.margin_right = Pt(8)
    p = tf.paragraphs[0]; r = p.add_run()
    r.text = title; r.font.size = Pt(ts); r.font.bold = True; r.font.color.rgb = tc
    tf.add_paragraph().add_run().text = ""
    for item in items:
        p2 = tf.add_paragraph(); r2 = p2.add_run()
        r2.text = item; r2.font.size = Pt(bs); r2.font.color.rgb = bc


def big_number(slide, x, y, w, h, num, label, nc=C_GREEN):
    sh = box(slide, x, y, w, h)
    tf = sh.text_frame; tf.word_wrap = True; tf.margin_top = Pt(14)
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = num
    r.font.size = Pt(44); r.font.bold = True; r.font.color.rgb = nc
    p2 = tf.add_paragraph(); p2.alignment = PP_ALIGN.CENTER
    r2 = p2.add_run(); r2.text = label
    r2.font.size = Pt(11); r2.font.color.rgb = C_SUB


def row_item(slide, x, y, w, h, icon, text, color):
    sh = box(slide, x, y, w, h)
    tf = sh.text_frame; tf.word_wrap = True
    tf.margin_left = Pt(10); tf.margin_top = Pt(8)
    p = tf.paragraphs[0]
    r1 = p.add_run(); r1.text = icon + "  "
    r1.font.size = Pt(16)
    r2 = p.add_run(); r2.text = text
    r2.font.size = Pt(14); r2.font.bold = True; r2.font.color.rgb = color


# ══════════════════════════════════════════════════════════════════
# Slide 1: タイトル
# ══════════════════════════════════════════════════════════════════
s = new_slide()

h = box(s, Inches(0.5), Inches(1.2), Inches(12.3), Inches(1.4), fill=C_BG)
txt(h, [("手話認識システム — 精度改善レポート", C_ACCENT, 36, True)],
    align=PP_ALIGN.CENTER)

sub = box(s, Inches(0.5), Inches(2.6), Inches(12.3), Inches(0.6), fill=C_BG)
txt(sub, [("Sign Language Recognition — Accuracy Improvement Report", C_SUB, 16, False)],
    align=PP_ALIGN.CENTER, italic=True)

# メイン達成値
for i, (num, lbl, col) in enumerate([
    ("3.9%",  "改善前\nVal Accuracy",  C_RED),
    ("→",     "",                      C_SUB),
    ("94.4%", "改善後\nVal Accuracy",  C_GREEN),
]):
    bx = box(s, Inches(1.8 + i * 3.3), Inches(3.5), Inches(3.0), Inches(2.0))
    tf = bx.text_frame; tf.margin_top = Pt(16)
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = num
    r.font.size = Pt(42 if num != "→" else 36); r.font.bold = True; r.font.color.rgb = col
    p2 = tf.add_paragraph(); p2.alignment = PP_ALIGN.CENTER
    r2 = p2.add_run(); r2.text = lbl
    r2.font.size = Pt(12); r2.font.color.rgb = C_SUB

foot = box(s, Inches(0.5), Inches(6.8), Inches(12.3), Inches(0.4), fill=C_BG)
txt(foot, [("100クラス × 11名 × 3カメラ  |  AlphaPose + Transformer Encoder  |  Action Localization", C_SUB, 11, False)],
    align=PP_ALIGN.CENTER)

# ══════════════════════════════════════════════════════════════════
# Slide 2: プロジェクト概要
# ══════════════════════════════════════════════════════════════════
s = new_slide()
header(s, "プロジェクト概要")

card(s, Inches(0.3), Inches(1.35), Inches(3.9), Inches(5.9),
     "データ規模", [
         "単語クラス数: 100クラス",
         "参加者: 11名",
         "カメラ: FRONT / LEFT / RIGHT",
         "動画総数: 3,300本",
         "1動画に同一手話を5回収録",
         "1本あたり約1,700フレーム",
         "特徴量: 21点×両手×3軸 = 126次元",
     ], tc=C_ACCENT, bs=13)

card(s, Inches(4.4), Inches(1.35), Inches(4.2), Inches(5.9),
     "処理パイプライン", [
         "① AlphaPose でキーポイント抽出",
         "   (Halpe 136 keypoints)",
         "② JSON → CSV変換",
         "   (両手ランドマーク抽出)",
         "③ Action Localization",
         "   (5回の動作区間を自動検出)",
         "④ 60フレームにダウンサンプリング",
         "⑤ Transformer Encoder で分類",
     ], tc=C_GREEN, bs=13)

card(s, Inches(8.8), Inches(1.35), Inches(4.2), Inches(5.9),
     "モデル構成 (最終版)", [
         "入力: (N, 60, 126)",
         "d_model: 256",
         "nhead: 8",
         "num_layers: 6",
         "dim_feedforward: 1024",
         "Global Average Pooling",
         "→ 100クラス分類",
         "Label Smoothing: 0.1",
     ], tc=C_YELLOW, bs=13)

# ══════════════════════════════════════════════════════════════════
# Slide 3: 精度改善の経緯
# ══════════════════════════════════════════════════════════════════
s = new_slide()
header(s, "精度改善の経緯", "初期3.9%から94.4%まで — 何が問題だったか")

versions = [
    ("train_v2\n(初期)", "3.9%",  C_RED,    "バグあり"),
    ("train_v4\n(修正)", "89.6%", C_YELLOW, "バグ修正\n+Label Smoothing"),
    ("train_v6\n(強化)", "途中",  C_SUB,    "WeightedSampler\n+データ拡張"),
    ("train_v7\n(最終)", "94.4%", C_GREEN,  "Action Localization\n+全改善"),
]

for i, (ver, acc, col, note) in enumerate(versions):
    x = Inches(0.4 + i * 3.2)
    # バー
    bh_full = Inches(3.2)
    try:
        ratio = float(acc.replace('%','')) / 100
    except:
        ratio = 0.5
    bh_actual = bh_full * ratio
    by = Inches(1.4) + bh_full - bh_actual
    bar = box(s, x + Inches(0.5), by, Inches(2.1), bh_actual, fill=col)
    # 精度ラベル
    lbl = box(s, x + Inches(0.3), by - Inches(0.4), Inches(2.5), Inches(0.38), fill=C_BG)
    txt(lbl, [(acc, col, 20, True)], align=PP_ALIGN.CENTER)
    # バージョン名
    vb = box(s, x + Inches(0.3), Inches(4.7), Inches(2.5), Inches(0.55), fill=C_DARK)
    txt(vb, [(ver, C_WHITE, 11, True)], align=PP_ALIGN.CENTER)
    # 注記
    nb = box(s, x + Inches(0.3), Inches(5.35), Inches(2.5), Inches(0.75), fill=C_CARD)
    txt(nb, [(note, C_SUB, 10, False)], align=PP_ALIGN.CENTER)
    # 矢印
    if i < len(versions)-1:
        arr = box(s, x + Inches(2.85), Inches(2.7), Inches(0.45), Inches(0.5), fill=C_BG)
        txt(arr, [("→", C_SUB, 22, True)], align=PP_ALIGN.CENTER)

# ══════════════════════════════════════════════════════════════════
# Slide 4: 発見されたバグ
# ══════════════════════════════════════════════════════════════════
s = new_slide()
header(s, "精度3.9%の原因 — 2つの致命的バグ", "バグ修正だけで 3.9% → 89.6% に改善")

card(s, Inches(0.3), Inches(1.35), Inches(6.1), Inches(5.9),
     "Bug 1: 手首補正のインデックスが完全に間違い",
     [
         "【前提】pivot後の実際の列順:",
         "  k*6+0: Left_x_k",
         "  k*6+1: Right_x_k",
         "  k*6+2: Left_y_k ...(以下繰り返し)",
         "",
         "【コードの仮定】(誤り)",
         "  [0:21]  = Left_x_0〜Left_x_20 (連続)",
         "  [21:42] = Left_y_0〜Left_y_20 (連続)",
         "",
         "【結果】Left手首X値を、Left/Right混在の",
         "  x/y/z全列に誤って引いてデータ破壊",
         "",
         "【修正後】",
         "  left_x_idx = [k*6+0 for k in range(21)]",
         "  X[:,:,left_x_idx] -= X[:,:,[0]]",
     ], tc=C_RED, bs=11)

card(s, Inches(6.6), Inches(1.35), Inches(6.4), Inches(5.9),
     "Bug 2: StandardScalerの適用方式が間違い",
     [
         "【誤った方式】",
         "  X.reshape(N, -1)",
         "  → shape: (86074, 3780)",
         "  → 時刻×特徴量ごとに3780個の統計",
         "  → 時刻tとt+1が別々に正規化される",
         "",
         "【正しい方式】",
         "  X.reshape(N*T, F)",
         "  → shape: (2,582,220, 126)",
         "  → 特徴量126次元ごとに統計",
         "  → 全サンプル・全時刻で一貫したスケール",
         "",
         "【影響】誤方式では入力がランダムノイズ",
         "  同然になり学習が全く進まなかった",
     ], tc=C_RED, bs=11)

# ══════════════════════════════════════════════════════════════════
# Slide 5: 改善手法一覧
# ══════════════════════════════════════════════════════════════════
s = new_slide()
header(s, "適用した改善手法", "バグ修正後さらに89.6% → 94.4%へ")

improvements = [
    ("Label Smoothing",
     C_ACCENT,
     ["CrossEntropyLoss(label_smoothing=0.1)",
      "過学習を抑制し汎化性能を向上",
      "Epoch後半のval_acc安定化に貢献"]),
    ("WeightedRandomSampler",
     C_YELLOW,
     ["弱点クラスの逆精度を重みに設定",
      "苦手クラス(≤85%)を高頻度サンプリング",
      "クラス間の学習バランスを改善"]),
    ("データ拡張",
     C_GREEN,
     ["弱点クラス10個に適用:",
      "・Gaussian Noise (std=0.02)",
      "・時間軸伸縮 ±10% (F.interpolate)",
      "PyTorch Tensor演算で高速化"]),
    ("Action Localization",
     C_RED,
     ["最大の改善要因",
      "待機時間(手が太もも)を完全に除去",
      "動作ピーク検出で5区間を正確切り出し",
      "30f断片 → 動作全体60fに変更"]),
]

for i, (title, col, items) in enumerate(improvements):
    x = Inches(0.3 + (i % 2) * 6.5)
    y = Inches(1.35 + (i // 2) * 3.1)
    card(s, x, y, Inches(6.2), Inches(2.9), title, items, tc=col, bs=12)

# ══════════════════════════════════════════════════════════════════
# Slide 6: Action Localization 詳細
# ══════════════════════════════════════════════════════════════════
s = new_slide()
header(s, "Action Localization — 最大の改善要因",
       "「連続30フレームの断片」から「動作全体60フレーム」への転換")

# 旧方式
card(s, Inches(0.3), Inches(1.35), Inches(5.8), Inches(5.9),
     "旧方式 (Sliding Window)",
     ["WINDOW_SIZE=30, STRIDE=1",
      "↓",
      "1動画から数百〜数千個のウィンドウを生成",
      "(大半は待機時間 or 動作の断片)",
      "↓",
      "セグメント内から5個ランダム選択",
      "↓",
      "「手が動いていない30フレーム」も",
      "学習データとして混入",
      "↓",
      "モデルが動作の特徴を学べない"], tc=C_RED, bs=12)

# 新方式
card(s, Inches(6.4), Inches(1.35), Inches(6.6), Inches(5.9),
     "新方式 (Action Localization)",
     ["フレーム間移動量を計算・平滑化",
      "scipy.find_peaks で5回の動作ピーク検出",
      "↓",
      "ピーク前後の閾値(VALLEY_THRESHOLD=0.15)",
      "で動作開始〜終了を正確に切り出し",
      "↓",
      "待機時間(手が太もも)を完全に排除",
      "↓",
      "60フレームに等間隔ダウンサンプリング",
      "↓",
      "1セグメント = 1サンプル (1動画5サンプル)",
      "クラス別サンプル数 min163/max165 (均一!)"], tc=C_GREEN, bs=12)

# ══════════════════════════════════════════════════════════════════
# Slide 7: 最終結果
# ══════════════════════════════════════════════════════════════════
s = new_slide()
header(s, "最終結果 — train_v7 (Action Localization版)")

for i, (num, lbl, col) in enumerate([
    ("94.4%",  "最高 Val Accuracy",      C_GREEN),
    ("16,497", "総サンプル数\n(N, 60, 126)", C_ACCENT),
    ("300",    "学習エポック数",           C_YELLOW),
    ("100",    "クラス数",                 C_WHITE),
]):
    big_number(s, Inches(0.3 + i * 3.25), Inches(1.35), Inches(3.1), Inches(2.1),
               num, lbl, nc=col)

card(s, Inches(0.3), Inches(3.65), Inches(6.1), Inches(3.6),
     "学習設定 (train_v7)",
     ["Optimizer: Adam (lr=3e-4)",
      "Scheduler: CosineAnnealingLR",
      "Loss: CrossEntropyLoss (label_smoothing=0.1)",
      "Batch: 128, Epochs: 300, seed: 42",
      "num_workers=4, pin_memory=True",
      "WeightedRandomSampler (弱点クラス優先)",
      "Data Augmentation (弱点10クラスに適用)"],
     tc=C_ACCENT, bs=12)

card(s, Inches(6.6), Inches(3.65), Inches(6.4), Inches(3.6),
     "改善の推移",
     ["train_v2 (初期・バグあり):    3.9%",
      "train_v4 (バグ修正):          89.6%",
      "train_v7 (Action Loc.):       94.4%  ★",
      "",
      "バグ修正: +85.7pt",
      "Action Localization: + 4.8pt",
      "合計改善: +90.5pt"],
     tc=C_GREEN, bs=12)

# ══════════════════════════════════════════════════════════════════
# Slide 8: 混同行列・弱点分析
# ══════════════════════════════════════════════════════════════════
s = new_slide()
header(s, "混同行列による弱点分析 (train_v7 / 94.4%)")

card(s, Inches(0.3), Inches(1.35), Inches(6.1), Inches(2.6),
     "最も間違えやすいクラスペア Top5",
     ["1位: クラス98 → クラス80   (3回)",
      "2位: クラス23 → クラス72   (3回)",
      "3位: クラス51 → クラス72   (3回)",
      "4位: クラス72 → クラス23   (3回)  ← 相互混同",
      "5位: クラス16 → クラス27   (2回)"],
     tc=C_YELLOW, bs=12)

card(s, Inches(6.6), Inches(1.35), Inches(6.4), Inches(2.6),
     "train_v4 との比較",
     ["train_v4: 最大誤分類 8回",
      "train_v7: 最大誤分類 3回  (-62.5%)",
      "",
      "クラス23↔72の相互混同は残存",
      "→ 動きが類似した手話ペアの可能性"],
     tc=C_ACCENT, bs=12)

card(s, Inches(0.3), Inches(4.15), Inches(6.1), Inches(3.1),
     "クラス別正答率 ワースト10",
     ["クラス51: 81.5%  (22/27)",
      "クラス48: 81.6%  (31/38)",
      "クラス92: 82.1%  (23/28)",
      "クラス53: 82.2%  (37/45)",
      "クラス97: 83.9%  (26/31)",
      "クラス42: 84.8%  (28/33)  ...以下略"],
     tc=C_RED, bs=12)

card(s, Inches(6.6), Inches(4.15), Inches(6.4), Inches(3.1),
     "改善傾向",
     ["train_v4 ワースト: クラス25 = 76.1%",
      "train_v7 ワースト: クラス51 = 81.5%",
      "",
      "全クラスの底上げに成功",
      "ワースト値が +5.4pt 向上",
      "→ WeightedSampler + Action Loc. の効果"],
     tc=C_GREEN, bs=12)

# ══════════════════════════════════════════════════════════════════
# Slide 9: 今後の展望
# ══════════════════════════════════════════════════════════════════
s = new_slide()
header(s, "今後の展望")

items = [
    ("✅", "Action Localization によるデータセット再構築完了", C_GREEN),
    ("✅", "Transformer Encoder 94.4% 達成", C_GREEN),
    ("✅", "混同行列による弱点クラス特定完了", C_GREEN),
    ("🔜", "クラス23・72・51 等の類似動作の可視化・原因分析", C_YELLOW),
    ("🔜", "Leave-one-subject-out 交差検証 (参加者間汎化の評価)", C_YELLOW),
    ("🔜", "3カメラ (FRONT/LEFT/RIGHT) のアンサンブル学習", C_ACCENT),
    ("🔜", "リアルタイム推論スクリプトの実装", C_ACCENT),
]

for i, (icon, text, col) in enumerate(items):
    row_item(s, Inches(0.3), Inches(1.35 + i * 0.78), Inches(12.73), Inches(0.7),
             icon, text, col)

# ══════════════════════════════════════════════════════════════════
# 保存
# ══════════════════════════════════════════════════════════════════
OUT = "/mnt/c/Users/s1290020/Desktop/202601/0401/improvement_report.pptx"
prs.save(OUT)
print(f"保存完了: {OUT}")
print(f"スライド数: {len(prs.slides)} 枚")

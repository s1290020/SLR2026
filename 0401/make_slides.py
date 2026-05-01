"""
make_slides.py  v2
テキストを図形に直接埋め込む方式。Google Slidesで選択・編集しやすい。
"""
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.oxml.ns import qn
from lxml import etree

C_BG     = RGBColor(0x1E, 0x1E, 0x2E)
C_ACCENT = RGBColor(0x89, 0xB4, 0xFA)
C_GREEN  = RGBColor(0xA6, 0xE3, 0xA1)
C_YELLOW = RGBColor(0xF9, 0xE2, 0xAF)
C_RED    = RGBColor(0xF3, 0x8B, 0xA8)
C_WHITE  = RGBColor(0xFF, 0xFF, 0xFF)
C_SUB    = RGBColor(0xBA, 0xC2, 0xDE)
C_CARD   = RGBColor(0x31, 0x32, 0x44)
C_DARK   = RGBColor(0x28, 0x29, 0x3A)

SLIDE_W = Inches(13.33)
SLIDE_H = Inches(7.5)

prs = Presentation()
prs.slide_width  = SLIDE_W
prs.slide_height = SLIDE_H
blank = prs.slide_layouts[6]


def new_slide():
    s = prs.slides.add_slide(blank)
    fill = s.background.fill
    fill.solid()
    fill.fore_color.rgb = C_BG
    return s


def add_shape(slide, x, y, w, h, fill=C_CARD, line=False):
    """塗り色の四角形を追加して返す（テキストはあとから shape.text_frame で入れる）"""
    shape = slide.shapes.add_shape(1, x, y, w, h)
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    if line:
        shape.line.color.rgb = C_ACCENT
        shape.line.width = Pt(1)
    else:
        shape.line.fill.background()
    return shape


def set_text(shape, lines, size=14, bold=False, color=C_WHITE,
             align=PP_ALIGN.LEFT, italic=False, spacing_before=0):
    """shape.text_frame にテキストをセット。linesはstr or (str,color,size,bold)のリスト。"""
    tf = shape.text_frame
    tf.word_wrap = True
    # 上下パディング
    tf.margin_top    = Pt(6)
    tf.margin_bottom = Pt(6)
    tf.margin_left   = Pt(8)
    tf.margin_right  = Pt(8)

    first = True
    for line in lines:
        if isinstance(line, str):
            text, c, s, b = line, color, size, bold
        else:
            text, c, s, b = line

        if first:
            p = tf.paragraphs[0]
            first = False
        else:
            p = tf.add_paragraph()

        p.alignment = align
        if spacing_before:
            p.space_before = Pt(spacing_before)
        run = p.add_run()
        run.text = text
        run.font.size  = Pt(s)
        run.font.bold  = b
        run.font.italic = italic
        run.font.color.rgb = c


def title_shape(slide, text, x, y, w, h, size=28, color=C_ACCENT,
                fill=C_CARD, bold=True, align=PP_ALIGN.LEFT):
    s = add_shape(slide, x, y, w, h, fill=fill)
    set_text(s, [(text, color, size, bold)], align=align)
    return s


def card(slide, x, y, w, h, title, items,
         title_color=C_ACCENT, body_color=C_WHITE,
         title_size=14, body_size=12):
    """タイトル行 + 箇条書きを1つの図形にまとめたカード"""
    s = add_shape(slide, x, y, w, h, fill=C_CARD)
    tf = s.text_frame
    tf.word_wrap = True
    tf.margin_top    = Pt(8)
    tf.margin_bottom = Pt(6)
    tf.margin_left   = Pt(10)
    tf.margin_right  = Pt(8)

    # タイトル行
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    r = p.add_run()
    r.text = title
    r.font.size  = Pt(title_size)
    r.font.bold  = True
    r.font.color.rgb = title_color

    # 区切り線的な空行
    sep = tf.add_paragraph()
    sep.add_run().text = ""
    sep.space_before = Pt(2)
    sep.space_after  = Pt(2)

    for item in items:
        p2 = tf.add_paragraph()
        p2.alignment = PP_ALIGN.LEFT
        r2 = p2.add_run()
        r2.text = item
        r2.font.size  = Pt(body_size)
        r2.font.color.rgb = body_color

    return s


def progress_bar(slide, x, y, w, h, ratio, label):
    """進捗バーを描画"""
    bg = add_shape(slide, x, y, w, h, fill=C_DARK)
    fg = add_shape(slide, x, y, int(w * ratio), h, fill=C_GREEN)
    lbl = add_shape(slide, x, y + h + Inches(0.05), w, Inches(0.3), fill=C_BG)
    set_text(lbl, [label], size=11, color=C_SUB)


# ============================================================
# Slide 1: タイトル
# ============================================================
s = new_slide()

title_shape(s, "手話認識システム 開発進捗報告",
            Inches(0.5), Inches(1.5), Inches(12.3), Inches(1.2),
            size=38, fill=C_BG, align=PP_ALIGN.CENTER)

title_shape(s, "Sign Language Recognition — Progress Report",
            Inches(0.5), Inches(2.7), Inches(12.3), Inches(0.6),
            size=17, color=C_SUB, fill=C_BG, bold=False, align=PP_ALIGN.CENTER)

card(s, Inches(1.5), Inches(3.5), Inches(10.3), Inches(3.5),
     "プロジェクト概要", [
         "▸  対象手話: 100単語クラス",
         "▸  参加者: 11名",
         "▸  カメラ: FRONT / LEFT / RIGHT (3方向)",
         "▸  動画総数: 3,300本 (100単語 × 11名 × 3カメラ)",
         "▸  手法: AlphaPose (Halpe 136 keypoints) + Transformer Encoder",
         "▸  目標: 100クラス リアルタイム手話認識システムの構築",
     ], title_color=C_ACCENT, body_size=15)

# ============================================================
# Slide 2: プロジェクト概要
# ============================================================
s = new_slide()
title_shape(s, "プロジェクト概要 — データ規模・環境",
            Inches(0.3), Inches(0.2), Inches(12.7), Inches(0.9),
            size=26, fill=C_CARD)

card(s, Inches(0.3), Inches(1.3), Inches(4.1), Inches(5.9),
     "データ規模", [
         "単語クラス数: 100クラス",
         "参加者: 11名",
         "カメラ: FRONT / LEFT / RIGHT",
         "動画総数: 3,300本",
         "1動画: 同一手話を5回収録",
         "フレーム数/本: 約1,700フレーム",
     ], title_color=C_ACCENT)

card(s, Inches(4.6), Inches(1.3), Inches(4.1), Inches(5.9),
     "AlphaPose 設定", [
         "モデル: Halpe 136 keypoints",
         "Backbone: ResNet-50",
         "入力解像度: 256×192",
         "Detector: YOLO",
         "出力: JSON (フレームごと)",
         "手のキーポイント: 21点 × 両手",
     ], title_color=C_GREEN)

card(s, Inches(8.9), Inches(1.3), Inches(4.1), Inches(5.9),
     "環境", [
         "OS: WSL2 (Ubuntu on Windows)",
         "GPU: NVIDIA (CUDA)",
         "カメラ: GoPro",
         "解像度: 1280×1280",
         "フレームレート: ~30fps",
         "venv: .venv/bin/python",
     ], title_color=C_YELLOW)

# ============================================================
# Slide 3: 今週の成果
# ============================================================
s = new_slide()
title_shape(s, "今週の主な成果",
            Inches(0.3), Inches(0.2), Inches(12.7), Inches(0.9),
            size=26, fill=C_CARD)

card(s, Inches(0.3), Inches(1.3), Inches(6.2), Inches(2.8),
     "① データ整備", [
         "GoPro命名形式 → 標準命名規則に一括変換",
         "  例: GX010001.MP4 → 01_00001.MP4",
         "macOS隠しファイル (._*.MP4) 13本を除去",
         "処理対象: 3,300本を確定",
     ], title_color=C_ACCENT)

card(s, Inches(6.8), Inches(1.3), Inches(6.2), Inches(2.8),
     "② パイプライン構築", [
         "AlphaPose → CSV → ウィンドウ生成",
         "→ セグメント検出 → データセット構築 → 学習",
         "全工程を自動化スクリプト化",
         "Gmail自動通知機能も実装",
     ], title_color=C_GREEN)

card(s, Inches(0.3), Inches(4.3), Inches(6.2), Inches(2.8),
     "③ セグメント自動検出", [
         "1動画に含まれる5回の手話を動き信号で自動分割",
         "scipy find_peaks (distance=200, prominence=0.1)",
         "100動画中 82本が正確に5ピーク検出 (成功率82%)",
     ], title_color=C_YELLOW)

card(s, Inches(6.8), Inches(4.3), Inches(6.2), Inches(2.8),
     "④ バッチ処理の自動化", [
         "33フォルダ × 100本を無人実行",
         "処理済みJSONはスキップ (再実行対応)",
         "現在: 2,200 / 3,300本 処理完了 (67%)",
         "FRONT・LEFT完了、RIGHT処理中",
     ], title_color=C_RED)

# ============================================================
# Slide 4: 試作モデルの結果
# ============================================================
s = new_slide()
title_shape(s, "試作モデルの結果 — 1名分データによる100クラス分類",
            Inches(0.3), Inches(0.2), Inches(12.7), Inches(0.9),
            size=24, fill=C_CARD)

# 3つの大きな数字カード
for i, (num, label, color) in enumerate([
    ("85.1%", "検証精度\nValidation Accuracy", C_GREEN),
    ("2,580", "学習サンプル数\n(1名分のみ)",      C_ACCENT),
    ("Ep. 88", "最良モデル\nエポック数",           C_YELLOW),
]):
    sh = add_shape(s, Inches(0.3 + i * 4.35), Inches(1.3), Inches(4.1), Inches(2.6), fill=C_CARD)
    tf = sh.text_frame
    tf.word_wrap = True
    tf.margin_top = Pt(12)
    tf.margin_left = Pt(6)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = num
    r.font.size = Pt(48); r.font.bold = True; r.font.color.rgb = color
    p2 = tf.add_paragraph(); p2.alignment = PP_ALIGN.CENTER
    r2 = p2.add_run(); r2.text = label
    r2.font.size = Pt(12); r2.font.color.rgb = C_SUB

card(s, Inches(0.3), Inches(4.1), Inches(6.2), Inches(3.1),
     "モデル構成", [
         "アーキテクチャ: Transformer Encoder",
         "入力: 30フレーム × 126次元",
         "  (両手 21keypoints × 3軸)",
         "d_model=128, nhead=8, layers=4",
         "Global Average Pooling → 100クラス出力",
         "正規化: StandardScaler",
         "最適化: Adam + CosineAnnealingLR",
     ], title_color=C_ACCENT)

card(s, Inches(6.8), Inches(4.1), Inches(6.2), Inches(3.1),
     "今後の期待値", [
         "全11名データ投入後:",
         "  ~82,500サンプル (現在の約32倍)",
         "3カメラアンサンブルで精度向上見込み",
         "参加者間汎化 (Leave-one-out) で評価予定",
         "",
         "→ 85.1% は最低ラインとして妥当",
     ], title_color=C_GREEN)

# ============================================================
# Slide 5: パイプライン全体図
# ============================================================
s = new_slide()
title_shape(s, "処理パイプライン全体図",
            Inches(0.3), Inches(0.2), Inches(12.7), Inches(0.9),
            size=26, fill=C_CARD)

steps = [
    ("①\n動画\n(MP4)",           C_ACCENT,  ""),
    ("②\nAlphaPose\nJSON生成",    C_ACCENT,  "batch_mp4tojson.py"),
    ("③\nランドマーク\nCSV変換",  C_GREEN,   "jsontocsv.py"),
    ("④\nウィンドウ\n生成(npy)",  C_GREEN,   "pivot_all_csv.py"),
    ("⑤\nセグメント\n検出",       C_YELLOW,  "segment_extractor.py"),
    ("⑥\nデータセット\n構築",     C_YELLOW,  "build_dataset.py"),
    ("⑦\nTransformer\n学習",      C_RED,     "train_transformer.py"),
]

bw = Inches(1.6)
bh = Inches(1.6)
gap = Inches(0.22)
by = Inches(1.35)
sx = Inches(0.25)

for i, (label, color, script) in enumerate(steps):
    x = sx + i * (bw + gap)
    sh = add_shape(s, x, by, bw, bh, fill=C_CARD)
    tf = sh.text_frame; tf.word_wrap = True
    tf.margin_top = Pt(6); tf.margin_left = Pt(4)
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = label
    r.font.size = Pt(11); r.font.bold = True; r.font.color.rgb = color

    # スクリプト名
    if script:
        sc = add_shape(s, x, by + bh + Inches(0.05), bw, Inches(0.35), fill=C_BG)
        set_text(sc, [script], size=8, color=C_SUB, align=PP_ALIGN.CENTER, italic=True)

    # 矢印
    if i < len(steps) - 1:
        ax = x + bw + Inches(0.02)
        arr = add_shape(s, ax, by + Inches(0.55), gap - Inches(0.02), Inches(0.5), fill=C_BG)
        set_text(arr, ["→"], size=20, bold=True, color=C_SUB, align=PP_ALIGN.CENTER)

# 完了バナー
done = add_shape(s, sx, Inches(3.1), bw * 2 + gap, Inches(0.35), fill=C_GREEN)
set_text(done, ["✅  ①②完了"], size=11, bold=True, color=C_DARK, align=PP_ALIGN.CENTER)

# 進捗バー
pbg = add_shape(s, Inches(0.3), Inches(3.65), Inches(12.7), Inches(0.35), fill=C_DARK)
pfg = add_shape(s, Inches(0.3), Inches(3.65), Inches(12.7 * 2200/3300), Inches(0.35), fill=C_GREEN)
lbl = add_shape(s, Inches(0.3), Inches(3.55), Inches(12.7), Inches(0.25), fill=C_BG)
set_text(lbl, ["AlphaPose 処理進捗: 2,200 / 3,300本  (67%)"], size=11, color=C_SUB)

# 進捗テーブル
headers = ["カメラ", "動画数", "状態"]
col_x = [Inches(0.3), Inches(4.5), Inches(7.5)]
col_w = [Inches(4.0), Inches(2.8), Inches(5.2)]
rows = [
    ("FRONT  (11名分)", "1,100本", "✅  完了",  C_GREEN),
    ("LEFT   (11名分)", "1,100本", "✅  完了",  C_GREEN),
    ("RIGHT  (11名分)", "1,100本", "⏳  処理中", C_YELLOW),
]
hy = Inches(4.1)
for j, (hdr, cx, cw) in enumerate(zip(headers, col_x, col_w)):
    sh = add_shape(s, cx, hy, cw, Inches(0.45), fill=C_CARD)
    set_text(sh, [hdr], size=13, bold=True, color=C_ACCENT, align=PP_ALIGN.CENTER)

for i, (cam, cnt, status, sc) in enumerate(rows):
    ry = hy + Inches(0.45) + i * Inches(0.48)
    for val, cx, cw in zip([cam, cnt, status], col_x, col_w):
        clr = sc if val == status else C_WHITE
        sh = add_shape(s, cx, ry, cw, Inches(0.45), fill=C_DARK)
        set_text(sh, [val], size=12, color=clr, align=PP_ALIGN.CENTER,
                 bold=(val == status))

# ============================================================
# Slide 6: 今後の予定
# ============================================================
s = new_slide()
title_shape(s, "今後の予定 — ロードマップ",
            Inches(0.3), Inches(0.2), Inches(12.7), Inches(0.9),
            size=26, fill=C_CARD)

card(s, Inches(0.3), Inches(1.3), Inches(4.1), Inches(5.9),
     "Phase 1  （完了次第）", [
         "全カメラJSON → CSVランドマーク変換",
         "スライディングウィンドウ生成",
         "全33フォルダのセグメント自動検出",
         "統合データセット構築",
         "",
         "期待サンプル数:",
         "  ~82,500サンプル",
     ], title_color=C_GREEN)

card(s, Inches(4.6), Inches(1.3), Inches(4.1), Inches(5.9),
     "Phase 2  （学習・評価）", [
         "全11名データでTransformer再学習",
         "3カメラ個別モデル vs 統合モデル比較",
         "Leave-one-subject-out 交差検証",
         "  → 参加者間汎化性能の評価",
         "",
         "精度目標: 90% 以上",
     ], title_color=C_ACCENT)

card(s, Inches(8.9), Inches(1.3), Inches(4.1), Inches(5.9),
     "Phase 3  （発展）", [
         "推論スクリプト実装",
         "3カメラアンサンブル",
         "リアルタイム認識の実装",
         "カメラ角度の有効性比較",
         "",
         "論文・報告書向け",
         "実験設計",
     ], title_color=C_YELLOW)

# ============================================================
# Slide 7: まとめ
# ============================================================
s = new_slide()
title_shape(s, "まとめ",
            Inches(0.3), Inches(0.2), Inches(12.7), Inches(0.9),
            size=28, fill=C_CARD)

rows_summary = [
    ("✅", "3,300本の動画データ整備・バッチ処理パイプライン構築完了",              C_GREEN),
    ("✅", "手話5回分のセグメント自動検出アルゴリズム実装（成功率 82%）",           C_GREEN),
    ("✅", "100クラス Transformer 分類器の試作 → 検証精度 85.1%（1名分）",        C_GREEN),
    ("⏳", "AlphaPose バッチ処理: 2,200 / 3,300本（RIGHT 処理中）",               C_YELLOW),
    ("🔜", "全参加者データでの Transformer 再学習・精度評価",                      C_ACCENT),
    ("🔜", "リアルタイム推論 / 3カメラアンサンブル / 論文向け実験",                 C_ACCENT),
]

for i, (icon, text, color) in enumerate(rows_summary):
    y = Inches(1.3 + i * 0.88)
    sh = add_shape(s, Inches(0.3), y, Inches(12.7), Inches(0.78), fill=C_CARD)
    tf = sh.text_frame; tf.word_wrap = True
    tf.margin_left = Pt(8); tf.margin_top = Pt(10)
    p = tf.paragraphs[0]
    r1 = p.add_run(); r1.text = icon + "  "
    r1.font.size = Pt(18)
    r2 = p.add_run(); r2.text = text
    r2.font.size = Pt(15); r2.font.color.rgb = color; r2.font.bold = True

foot = add_shape(s, Inches(0.3), Inches(7.1), Inches(12.7), Inches(0.3), fill=C_BG)
set_text(foot, ["1名分 85.1% は最低ライン — 全データ投入で大幅向上が見込まれる"],
         size=12, italic=True, color=C_SUB, align=PP_ALIGN.CENTER)

# ============================================================
out = "/mnt/c/Users/s1290020/Desktop/202601/0401/progress_report.pptx"
prs.save(out)
print(f"保存完了: {out}")

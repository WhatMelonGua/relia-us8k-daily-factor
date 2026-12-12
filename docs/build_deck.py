"""Build the "what does this task take in, what must it hand back" deck.

    python docs/build_deck.py        # -> docs/task_io.pptx

Kept as code (not a binary someone has to edit by hand) so the numbers stay in sync with
agent/FACTS.md and can be regenerated after every milestone.
"""
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

OUT = Path(__file__).with_name("task_io.pptx")

# ---------------------------------------------------------------- style tokens
NAVY = RGBColor(0x1B, 0x24, 0x3B)
INK = RGBColor(0x2B, 0x33, 0x42)
MUTED = RGBColor(0x6B, 0x72, 0x80)
ACCENT = RGBColor(0x2F, 0x6F, 0xEB)
ACCENT_SOFT = RGBColor(0xE8, 0xEF, 0xFD)
PAPER = RGBColor(0xF6, 0xF7, 0xF9)
LINE = RGBColor(0xD8, 0xDE, 0xE7)
RED = RGBColor(0xC0, 0x39, 0x2B)
RED_SOFT = RGBColor(0xFB, 0xEC, 0xEA)
GREEN = RGBColor(0x0F, 0x7B, 0x4F)
GREEN_SOFT = RGBColor(0xE7, 0xF4, 0xEE)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Microsoft YaHei"
MONO = "Consolas"

W, H = Inches(13.333), Inches(7.5)


def _run(run, size, bold=False, color=INK, font=FONT, italic=False):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    run.font.name = font
    rpr = run._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        node = rpr.find(qn(tag))
        if node is None:
            node = etree.SubElement(rpr, qn(tag))
        node.set("typeface", font)


def slide(prs, title, kicker=None):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, Inches(0.09))
    bar.fill.solid(); bar.fill.fore_color.rgb = ACCENT; bar.line.fill.background()
    y = Inches(0.42)
    if kicker:
        tb = s.shapes.add_textbox(Inches(0.75), y, Inches(11.8), Inches(0.3))
        tf = tb.text_frame; tf.text = ""
        _run(tf.paragraphs[0].add_run(), 11, True, ACCENT)
        tf.paragraphs[0].runs[0].text = kicker.upper()
        y = Inches(0.72)
    tb = s.shapes.add_textbox(Inches(0.75), y, Inches(11.8), Inches(0.62))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run(); r.text = title
    _run(r, 27, True, NAVY)
    return s


def text(s, x, y, w, h, body, size=15, bold=False, color=INK, align=PP_ALIGN.LEFT,
         font=FONT, spacing=1.15):
    tb = s.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.02)
    tf.vertical_anchor = MSO_ANCHOR.TOP
    lines = body.split("\n") if isinstance(body, str) else body
    for index, line in enumerate(lines):
        p = tf.paragraphs[0] if index == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        r = p.add_run(); r.text = line
        _run(r, size, bold, color, font)
    return tb


def bullets(s, x, y, w, h, items, size=15, color=INK, spacing=1.3, gap=6):
    """items: str or (str, level) or dict(text=,level=,bold=,color=)."""
    tb = s.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.02)
    first = True
    for item in items:
        if isinstance(item, str):
            item = {"text": item}
        elif isinstance(item, tuple):
            item = {"text": item[0], "level": item[1]}
        level = item.get("level", 0)
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.line_spacing = spacing
        p.space_after = Pt(gap)
        marker = item.get("marker", "▸" if level == 0 else "·")
        head = f"{'    ' * level}{marker}  "
        r = p.add_run(); r.text = head
        _run(r, size, False, ACCENT if level == 0 else MUTED)
        r2 = p.add_run(); r2.text = item["text"]
        _run(r2, item.get("size", size - 1.5 * level), item.get("bold", False),
             item.get("color", color))
    return tb


def panel(s, x, y, w, h, fill=PAPER, line=None, radius=True):
    shape = s.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE, x, y, w, h)
    shape.fill.solid(); shape.fill.fore_color.rgb = fill
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line; shape.line.width = Pt(1)
    if radius:
        shape.adjustments[0] = 0.06
    shape.text_frame.text = ""
    return shape


def box(s, x, y, w, h, body, size=13, bold=True, fill=ACCENT_SOFT, color=NAVY,
        outline=None, font=FONT):
    shape = panel(s, x, y, w, h, fill=fill, line=outline)
    tf = shape.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.08)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    lines = body.split("\n")
    for index, line in enumerate(lines):
        p = tf.paragraphs[0] if index == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        p.line_spacing = 1.05
        r = p.add_run(); r.text = line
        _run(r, size if index == 0 else size - 2, bold if index == 0 else False,
             color if index == 0 else MUTED, font)
    return shape


def arrow(s, x, y, w, h=Inches(0.22), color=ACCENT):
    shape = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, x, y, w, h)
    shape.fill.solid(); shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    return shape


def table(s, x, y, w, rows, widths, size=12.5, header_fill=NAVY, row_h=Inches(0.36)):
    n_rows, n_cols = len(rows), len(rows[0])
    shape = s.shapes.add_table(n_rows, n_cols, x, y, w, row_h * n_rows)
    tbl = shape.table
    total = sum(widths)
    for index, width in enumerate(widths):
        tbl.columns[index].width = Emu(int(w * width / total))
    for r_index, row in enumerate(rows):
        tbl.rows[r_index].height = row_h
        for c_index, value in enumerate(row):
            cell = tbl.cell(r_index, c_index)
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = header_fill if r_index == 0 else (
                WHITE if r_index % 2 else PAPER)
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c_index == 0 else PP_ALIGN.CENTER
            r = p.add_run(); r.text = str(value)
            _run(r, size, r_index == 0,
                 WHITE if r_index == 0 else INK,
                 MONO if (r_index > 0 and c_index == 0 and " " not in str(value)
                          and "." in str(value)) else FONT)
    return tbl


def note(s, x, y, w, body, kind="info", size=13):
    fill, color = (ACCENT_SOFT, NAVY) if kind == "info" else (RED_SOFT, RED)
    if kind == "good":
        fill, color = GREEN_SOFT, GREEN
    shape = panel(s, x, y, w, Inches(0.62), fill=fill)
    shape.adjustments[0] = 0.12
    tf = shape.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.16); tf.margin_right = Inches(0.16)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.line_spacing = 1.1
    r = p.add_run(); r.text = body
    _run(r, size, False, color)
    return shape


# ------------------------------------------------------------------- the deck
def build():
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H

    # 1 ---------------------------------------------------------------- cover
    s = prs.slides.add_slide(prs.slide_layouts[6])
    band = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.28), H)
    band.fill.solid(); band.fill.fore_color.rgb = ACCENT; band.line.fill.background()

    text(s, Inches(0.95), Inches(1.55), Inches(11.4), Inches(0.4),
         "RELIA · BUILD A FACTOR FROM COMPANY FILINGS", 12, True, ACCENT)
    text(s, Inches(0.95), Inches(2.05), Inches(11.4), Inches(1.5),
         "这道题要你交什么", 46, True, NAVY)
    text(s, Inches(0.95), Inches(3.15), Inches(10.6), Inches(1.0),
         "输入：18,727 份带精确公开时间的 8-K 文本\n输出：一张 2026 年「每只股票每天一个数」的表",
         19, False, MUTED, spacing=1.35)

    x0 = Inches(0.95)
    for index, (label, value) in enumerate([
        ("参赛形式", "Solo"), ("截止", "2027-01-07 23:59 (UTC+8)"), ("当前进度", "第 1 / 5 步"),
    ]):
        x = x0 + Inches(3.55) * index
        text(s, x, Inches(4.9), Inches(3.2), Inches(0.3), label, 10.5, True, MUTED)
        text(s, x, Inches(5.2), Inches(3.2), Inches(0.4), value, 15, True, NAVY)

    note(s, Inches(0.95), Inches(6.15), Inches(11.4),
         "一句话：把「公开了什么」翻译成「明天这只股票会比同板块的同行强还是弱」。", "info", 14)

    # 2 ------------------------------------------------------- one sentence
    s = slide(prs, "整道题只有三段", "overview")
    stages = [
        ("IN", "输入", "8-K 文本 + 精确公开时间\n（价格要自己准备）", ACCENT_SOFT, NAVY),
        ("F", "你造的因子", "每只股票、每个交易日\n一个可比较的数", PAPER, NAVY),
        ("OUT", "输出", "factor.csv\n+ 可复现的代码", GREEN_SOFT, GREEN),
    ]
    for index, (tag, head, body, fill, color) in enumerate(stages):
        x = Inches(0.95) + Inches(4.05) * index
        box(s, x, Inches(1.95), Inches(3.35), Inches(1.9), f"{head}\n{body}", 15, True, fill, color)
        if index < 2:
            arrow(s, x + Inches(3.45), Inches(2.72), Inches(0.5))

    text(s, Inches(0.95), Inches(4.35), Inches(11.4), Inches(0.35),
         "决定分数的是三件事，跟代码写得多漂亮无关", 13, True, MUTED)
    bullets(s, Inches(0.95), Inches(4.8), Inches(11.0), Inches(2.0), [
        {"text": "时间对齐：某一天能用的信息，截止到那天 16:00 纽约时间", "bold": True},
        {"text": "覆盖：2026 每个交易日至少 100 只股票（我们铺满 494 只）"},
        {"text": "排序：分数只看「谁比谁强」，不看数值大小和量纲"},
    ], size=15)

    # 3 ------------------------------------------------------------- inputs
    s = slide(prs, "输入一：数据包里有四个文件", "input")
    table(s, Inches(0.95), Inches(1.6), Inches(11.4), [
        ["文件", "内容", "规模", "用在哪"],
        ["filings_train.jsonl.gz", "2024-01-02 → 2025-12-31 的 8-K", "12,691 份 · 494 只", "训练 / 调参"],
        ["filings_test.jsonl.gz", "2026-01-02 → 2026-11-30 的 8-K", "6,036 份 · 499 只", "只跑一次"],
        ["companies.csv", "ticker 与所属板块", "499 只 · 11 板块", "板块内比较"],
        ["score.py", "官方评分脚本（标准库）", "97 行", "自己量分"],
    ], [3.2, 4.2, 2.6, 1.8], size=12.5)
    note(s, Inches(0.95), Inches(4.15), Inches(11.4),
         "关键分界：2024–2025 可以随便试，2026 是考卷，方法定型后只能跑一次。", "warn", 14)
    bullets(s, Inches(0.95), Inches(5.0), Inches(11.2), Inches(1.8), [
        {"text": "训练期 12,691 份、测试期 6,036 份；两份都是同一批公司、同一套字段"},
        {"text": "11 个板块里最大的是 Industrials（83 家）、IT（76）、Financials（76），最小 Energy（21）"},
        {"text": "分数是在板块内比较，所以「整个板块涨」这件事对你没用"},
    ], size=14)

    # 4 ------------------------------------------------------- one filing
    s = slide(prs, "输入二：一条 filing 长什么样", "input")
    panel(s, Inches(0.95), Inches(1.55), Inches(11.4), Inches(1.72), fill=NAVY, radius=True)
    code = (
        '{"ticker": "MMM", "sector": "Industrials",\n'
        ' "accepted": "2024-01-23T11:35:03.000Z",   ← 最早能被读到的时刻（UTC）\n'
        ' "items": "2.02,9.01",                      ← 业绩 + 附件\n'
        ' "documents": [ {"type": "8-K",    "text": "…"},      ← 正文（封面样板）\n'
        '                {"type": "EX-99.1","text": "…"} ]}   ← 新闻稿（真信息）'
    )
    text(s, Inches(1.15), Inches(1.72), Inches(11.0), Inches(1.5), code, 11.5, False, WHITE, font=MONO)

    text(s, Inches(0.95), Inches(3.5), Inches(11.4), Inches(0.3),
         "三个实测出来的事实，直接决定你怎么读文本", 13, True, MUTED)
    cards = [
        ("每份截断 30,000 字符", "文档长度中位 5,966 字符，p90 顶到上限——拿不到全文"),
        ("8-K 正文是样板", "12,688 / 12,691 份都是同一套 SEC 封面；真信息在 EX-99 新闻稿"),
        ("条目结构很不均", "9.01 附件 10,149 · 2.02 业绩 4,146 · 8.01 其他 3,228 · 7.01 2,947 · 5.02 高管 2,496"),
    ]
    for index, (head, body) in enumerate(cards):
        x = Inches(0.95) + Inches(3.85) * index
        panel(s, x, Inches(3.9), Inches(3.6), Inches(1.55), fill=PAPER)
        text(s, x + Inches(0.18), Inches(4.02), Inches(3.25), Inches(0.4), head, 13.5, True, NAVY)
        text(s, x + Inches(0.18), Inches(4.45), Inches(3.25), Inches(0.95), body, 11.5, False, MUTED)

    note(s, Inches(0.95), Inches(5.75), Inches(11.4),
         "2.02 业绩有 99% 带新闻稿，5.02 高管变动只有 42%——文本策略必须按条目分支。", "info", 13.5)

    # 5 ----------------------------------------------------------- timestamp
    s = slide(prs, "输入三：真正的主角是那个时间戳", "input")
    text(s, Inches(0.95), Inches(1.5), Inches(11.4), Inches(0.85),
         "accepted = 这份备案被 SEC 接受的瞬间，精确到秒。它是「任何人最早能读到它」的时刻——"
         "也正好是这道题的防作弊机制。", 15, False, INK, spacing=1.35)

    panel(s, Inches(0.95), Inches(2.55), Inches(11.4), Inches(2.1), fill=PAPER)
    text(s, Inches(1.2), Inches(2.72), Inches(5.2), Inches(0.35),
         "公开时间在全天有两个尖峰", 13.5, True, NAVY)
    bullets(s, Inches(1.2), Inches(3.12), Inches(4.9), Inches(1.4), [
        "10–13Z：美东清晨，盘前（4,165 份）",
        "20–22Z：美东收盘后，最集中的一波（7,265 份）",
        "只有 37.9% 落在 16:00Z 之前",
    ], size=12.5, spacing=1.25)

    text(s, Inches(6.6), Inches(2.72), Inches(5.4), Inches(0.35),
         "规则怎么用它", 13.5, True, NAVY)
    bullets(s, Inches(6.6), Inches(3.12), Inches(5.4), Inches(1.4), [
        "date = d 的因子值，只能用 16:00 纽约时间(d) 之前公开的东西",
        "价格也一样：不能用那一刻之后的任何价格或收益",
        "违规 → 评审读代码 + 重跑，直接移出榜单",
    ], size=12.5, spacing=1.25)

    note(s, Inches(0.95), Inches(4.95), Inches(11.4),
         "推论（必须记住）：公告当天的涨跌，永远出现在你能用它的前一天。你只能预测「公告之后」。",
         "warn", 14)
    text(s, Inches(0.95), Inches(5.85), Inches(11.4), Inches(0.9),
         "这就是为什么单纯的「标题情绪打一分」几乎拿不到分——它想抓的那段收益，在你拿到文本时已经过去了。",
         13, False, MUTED, spacing=1.3)

    # 6 ----------------------------------------------------------- timeline
    s = slide(prs, "时间对齐：一天的可用窗口", "how it lines up")
    base_y = Inches(3.35)
    axis = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.95), base_y, Inches(11.4), Inches(0.03))
    axis.fill.solid(); axis.fill.fore_color.rgb = LINE; axis.line.fill.background()

    ticks = [
        (0.00, "d-1 收盘", MUTED),
        (0.22, "16:00 ET(d-1)", ACCENT),
        (0.45, "d 开盘", MUTED),
        (0.68, "d 收盘 = 16:00 ET(d)", ACCENT),
        (0.90, "d+1 收盘", MUTED),
    ]
    for frac, label, color in ticks:
        x = Inches(0.95) + Inches(11.4) * frac
        tick = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, base_y - Inches(0.09),
                                  Inches(0.02), Inches(0.22))
        tick.fill.solid(); tick.fill.fore_color.rgb = color; tick.line.fill.background()
        text(s, x - Inches(0.75), base_y + Inches(0.22), Inches(1.5), Inches(0.5), label,
             10.5, True, color, PP_ALIGN.CENTER)

    # usable window band
    win = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.95) + Inches(11.4) * 0.22,
                             base_y - Inches(1.15), Inches(11.4) * 0.46, Inches(0.55))
    win.fill.solid(); win.fill.fore_color.rgb = ACCENT_SOFT
    win.line.color.rgb = ACCENT; win.line.width = Pt(1)
    tf = win.text_frame; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    r = tf.paragraphs[0].add_run(); r.text = "这个窗口内的 filing 才能进 date=d 的因子"
    tf.paragraphs[0].alignment = PP_ALIGN.CENTER
    _run(r, 12, True, ACCENT)

    # prediction band
    pred = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.95) + Inches(11.4) * 0.68,
                              base_y + Inches(0.85), Inches(11.4) * 0.22, Inches(0.55))
    pred.fill.solid(); pred.fill.fore_color.rgb = GREEN_SOFT
    pred.line.color.rgb = GREEN; pred.line.width = Pt(1)
    tf = pred.text_frame; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    r = tf.paragraphs[0].add_run(); r.text = "要预测的收益：d 收盘 → d+1 收盘"
    tf.paragraphs[0].alignment = PP_ALIGN.CENTER
    _run(r, 12, True, GREEN)

    # the reaction, already gone
    react = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.95) + Inches(11.4) * 0.45,
                               base_y + Inches(0.85), Inches(11.4) * 0.23, Inches(0.55))
    react.fill.solid(); react.fill.fore_color.rgb = RED_SOFT
    react.line.color.rgb = RED; react.line.width = Pt(1)
    tf = react.text_frame; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    r = tf.paragraphs[0].add_run(); r.text = "新闻的首日反应在这里，吃不到"
    tf.paragraphs[0].alignment = PP_ALIGN.CENTER
    _run(r, 11.5, True, RED)

    note(s, Inches(0.95), Inches(5.5), Inches(11.4),
         "所以能吃的只有「事件之后的漂移」——但反过来，首日反应本身是合法输入（d 收盘时已知），"
         "可以拿它预测后面几天。", "good", 13.5)

    # 7 -------------------------------------------------------------- output
    s = slide(prs, "期待输出：一张三列的 CSV", "output")
    panel(s, Inches(0.95), Inches(1.55), Inches(5.1), Inches(1.55), fill=NAVY, radius=True)
    code = ("date,ticker,value\n"
            "2026-01-02,MMM,0.312\n"
            "2026-01-02,AOS,-0.084\n"
            "… 约 11 万行")
    text(s, Inches(1.15), Inches(1.72), Inches(4.7), Inches(1.3), code, 12, False, WHITE, font=MONO)

    bullets(s, Inches(6.35), Inches(1.55), Inches(6.0), Inches(1.9), [
        {"text": "value 的量纲无所谓，只有排序有意义", "bold": True},
        {"text": "同一天里，值高的股票应当跑赢同板块的同行"},
        {"text": "每天 494 行（494 只股票各一个数）"},
    ], size=13.5)

    table(s, Inches(0.95), Inches(3.4), Inches(11.4), [
        ["硬性要求", "数值", "违反的后果"],
        ["覆盖 2026 每个交易日", "2026-01-02 → 11-30", "直接不合格"],
        ["每天至少 100 只", "我们做 494", "直接不合格"],
        ["无 NaN / 无空值", "—", "score.py 直接崩"],
        ["无重复 (date, ticker)", "—", "记分不可靠"],
        ["只跑一次测试期", "1 次", "取消资格"],
    ], [3.0, 3.4, 3.0], size=12.5, row_h=Inches(0.34))

    note(s, Inches(0.95), Inches(6.15), Inches(11.4),
         "外加三样：仓库（含这条命令）、README 写明重建方式、一页 write-up（想法 / 两年分数 / 失败尝试）。",
         "info", 13.5)

    # 8 ------------------------------------------------------------- scoring
    s = slide(prs, "分数怎么算：四步，每天都在重复", "scoring")
    steps = [
        ("1", "取交集", "当天同时有\n因子值和收益的股票\n少于 30 只就跳过这天"),
        ("2", "各自排名", "因子和收益\n都在全样本内\n换成名次"),
        ("3", "减板块均值", "两边都减掉\n自己板块的均值"),
        ("4", "算相关", "对这两列\n求皮尔逊相关\n= 当天 rank IC"),
    ]
    for index, (num, head, body) in enumerate(steps):
        x = Inches(0.85) + Inches(3.15) * index
        card = panel(s, x, Inches(1.62), Inches(2.8), Inches(2.25), fill=WHITE, line=LINE)
        circle = s.shapes.add_shape(MSO_SHAPE.OVAL, x + Inches(0.2), Inches(1.78),
                                    Inches(0.42), Inches(0.42))
        circle.fill.solid(); circle.fill.fore_color.rgb = ACCENT; circle.line.fill.background()
        tf = circle.text_frame; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = num; _run(r, 13, True, WHITE)
        text(s, x + Inches(0.72), Inches(1.82), Inches(1.95), Inches(0.35), head, 14, True, NAVY)
        text(s, x + Inches(0.2), Inches(2.35), Inches(2.45), Inches(1.4), body, 11.5, False, MUTED,
             spacing=1.25)
        if index < 3:
            arrow(s, x + Inches(2.88), Inches(2.62), Inches(0.22), Inches(0.16))

    panel(s, Inches(0.95), Inches(4.15), Inches(11.4), Inches(0.85), fill=ACCENT_SOFT)
    text(s, Inches(1.2), Inches(4.3), Inches(11.0), Inches(0.6),
         "分数 = 被评分交易日 IC 的平均（训练期 501 天 · 测试期 230 天）      "
         "stability = 均值 ÷ 日标准差      share>0 = 天数占比", 13.5, True, ACCENT)

    bullets(s, Inches(0.95), Inches(5.25), Inches(11.2), Inches(1.7), [
        {"text": "板块内减均值，意味着「整个板块一起涨」完全不贡献分数——只有板块内的相对强弱算数"},
        {"text": "所以：板块级新闻（行业利好、美联储、油价）对你无效；只有个股层面的差异有效"},
        {"text": "stability 偏好「每天都对一点」，而不是「某天暴赚、其他天乱猜」"},
    ], size=13.5)

    # 9 ------------------------------------------------------------ baselines
    s = slide(prs, "多少分算好：先看基线", "calibration")
    table(s, Inches(0.95), Inches(1.58), Inches(5.6), [
        ["参照物", "IC（2024–2025）"],
        ["随机信号", "0.0012"],
        ["21 日动量", "−0.0084"],
        ["63 日动量", "0.0078"],
        ["126 日动量", "0.0176"],
        ["252 日动量", "0.0255"],
    ], [3.0, 2.2], size=12.5, row_h=Inches(0.4))

    note(s, Inches(6.9), Inches(1.6), Inches(5.4),
         "0.0255 就是要打过的线。\n一个「像样的文本因子」得像样地超过它。", "good", 14)

    text(s, Inches(6.9), Inches(2.75), Inches(5.4), Inches(0.3), "我们目前的位置", 13, True, MUTED)
    table(s, Inches(6.9), Inches(3.12), Inches(5.4), [
        ["候选信号", "去动量后 IC"],
        ["事件日反应", "0.0021"],
        ["8-K/A 修订", "0.0154"],
        ["8.01 其他事件", "0.0086"],
        ["语气 p_neg", "0.0002"],
    ], [2.8, 2.4], size=12, header_fill=RED, row_h=Inches(0.36))

    note(s, Inches(0.95), Inches(4.55), Inches(11.4),
         "第一轮体检的结论：没有一个单信号打得过 252 日动量；最好的「事件日反应」扣掉动量只剩 0.0021——"
         "它基本在复述动量。", "warn", 14)
    text(s, Inches(0.95), Inches(5.45), Inches(11.4), Inches(1.2),
         "这不是坏消息，是校准：它把「文本应该很赚钱」的假设换成了「文本信号在这个大市值样本上很弱，"
         "得靠组合才可能站住」。下一步是条件结构与 LightGBM。", 13, False, MUTED, spacing=1.35)

    # 10 --------------------------------------------------------- deliverables
    s = slide(prs, "交付物：四样，缺一不可", "deliverable")
    items = [
        ("factor.csv", "2026 全年，date/ticker/value", GREEN_SOFT, GREEN),
        ("仓库", "含生成它的代码，一条命令重建", ACCENT_SOFT, ACCENT),
        ("README", "写明重建命令；评审会照着跑", PAPER, NAVY),
        ("一页 write-up", "想法 / 两年分数 / 失败尝试", PAPER, NAVY),
    ]
    for index, (head, body, fill, color) in enumerate(items):
        x = Inches(0.95) + Inches(2.95) * index
        box(s, x, Inches(1.7), Inches(2.65), Inches(1.5), f"{head}\n{body}", 14, True, fill, color)

    text(s, Inches(0.95), Inches(3.55), Inches(11.4), Inches(0.35),
         "write-up 必须回答四个问题，最后一个是评委真正在看的", 13, True, MUTED)
    bullets(s, Inches(0.95), Inches(3.98), Inches(11.2), Inches(2.4), [
        {"text": "你的因子是什么、为什么它该有效"},
        {"text": "训练年（2024–2025）与 2026 的分数分别是多少"},
        {"text": "你试过什么、什么没成、为什么"},
        {"text": "用了哪些模型和外部数据集（含预训练截止期）——规则单独列举了这一条", "bold": True},
        {"text": "我们已在代码里做门禁：2026 只能被显式放行一次，且自动记日志"},
    ], size=14)

    # 11 -------------------------------------------------------------- pipeline
    s = slide(prs, "我们这边这条链", "pipeline")
    stages = [
        ("原始数据", "8-K 包\n+ 自备价格"),
        ("时间对齐", "16:00 ET\n→ 交易日"),
        ("特征", "条目结构\n文本语气\n事件反应"),
        ("三层合成", "A 慢状态\nB 事件增量\nC 稠密底仓"),
        ("factor.csv", "2026\n每个交易日"),
        ("评分", "官方\nscore.py"),
    ]
    n = len(stages)
    width = Inches(1.72)
    gap = Inches(0.22)
    x = Inches(0.95)
    for index, (head, body) in enumerate(stages):
        fill = GREEN_SOFT if index >= 4 else WHITE
        outline = GREEN if index >= 4 else LINE
        box(s, x, Inches(1.95), width, Inches(1.05), head, 13, True, fill, NAVY, outline=outline)
        text(s, x, Inches(3.08), width, Inches(0.9), body, 10.5, False, MUTED,
             PP_ALIGN.CENTER, spacing=1.2)
        if index < n - 1:
            arrow(s, x + width + Inches(0.03), Inches(2.4), Inches(0.16), Inches(0.16))
        x += width + gap

    panel(s, Inches(0.95), Inches(4.35), Inches(11.4), Inches(2.05), fill=PAPER)
    text(s, Inches(1.2), Inches(4.5), Inches(11.0), Inches(0.3),
         "这条链上已经跑通的部分", 13, True, NAVY)
    bullets(s, Inches(1.2), Inches(4.88), Inches(5.3), Inches(1.4), [
        "数据 / 价格 / 日历 / 收益 / 评分回路全通",
        "一条命令能重建产物，且逐字节可复现",
        "38 个单元测试（含夏令时、盘后、合规段落）",
    ], size=12, spacing=1.2, gap=3)
    bullets(s, Inches(6.7), Inches(4.88), Inches(5.4), Inches(1.4), [
        "FinBERT 语气缓存：18,727 份，13 分钟",
        "信号体检第一轮：13 个信号，全部未达线",
        "下一步：条件结构 + LightGBM",
    ], size=12, spacing=1.2, gap=3)

    # 12 ---------------------------------------------------------------- close
    s = prs.slides.add_slide(prs.slide_layouts[6])
    band = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.28), H)
    band.fill.solid(); band.fill.fore_color.rgb = ACCENT; band.line.fill.background()
    text(s, Inches(0.95), Inches(1.5), Inches(11.4), Inches(0.45),
         "所以，真正被考的是什么", 13, True, ACCENT)
    text(s, Inches(0.95), Inches(1.95), Inches(11.4), Inches(2.25),
         "不是「你能不能读文本」，\n而是「你能不能把一个模糊的信息变成可排序的数，并且诚实」。",
         31, True, NAVY, spacing=1.35)
    bullets(s, Inches(0.95), Inches(4.45), Inches(11.2), Inches(2.2), [
        {"text": "把 8-K 变成因子，本质是「翻译」——同一个新闻，对不同公司、不同板块、不同时点的含义不同"},
        {"text": "评分函数决定了什么有效：板块内相对强弱、日频、覆盖要广"},
        {"text": "诚实是硬规则，不是加分项：2026 只跑一次，模型要申报，代码会被重跑"},
    ], size=15, spacing=1.35)

    prs.save(OUT)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB, {len(prs.slides)} slides)")
    return OUT


if __name__ == "__main__":
    build()

"""Audit a deck for the two failures a renderer would show: text overflowing its box,
and shapes running off the slide or sitting on top of each other.

    python docs/audit_deck.py [path.pptx]

No renderer on this machine (no LibreOffice, COM is unreliable under the sandbox), so the
check is arithmetic: estimate how many lines each paragraph needs from the box width and
the glyph widths, then compare against the box height.

CJK glyphs are about square (width ~= font size); Latin glyphs about 0.55 of it.  A 12%
slack keeps quiet about rounding.
"""
import sys
from pathlib import Path

from pptx import Presentation
from pptx.util import Emu

SLACK = 1.12
CJK_RANGES = ((0x2E80, 0x9FFF), (0xF900, 0xFAFF), (0xFF00, 0xFFEF), (0x3000, 0x303F))


def is_cjk(ch: str) -> bool:
    code = ord(ch)
    return any(low <= code <= high for low, high in CJK_RANGES)


def glyph_units(text: str) -> float:
    """Width in 'font-size' units: 1.0 per CJK glyph, 0.55 per Latin glyph."""
    return sum(1.0 if is_cjk(c) else 0.55 for c in text)


def estimate_height(shape) -> tuple[float, float]:
    """(needed_height_pt, box_height_pt)."""
    tf = shape.text_frame
    width_pt = Emu(shape.width).pt
    margin = Emu(tf.margin_left).pt + Emu(tf.margin_right).pt
    usable = max(width_pt - margin, 24.0)
    total = 0.0
    for p in tf.paragraphs:
        text = "".join(r.text for r in p.runs)
        if not text:
            total += 6.0
            continue
        size = max((r.font.size.pt for r in p.runs if r.font.size), default=12.0)
        spacing = p.line_spacing if isinstance(p.line_spacing, float) else 1.15
        lines = max(1, int(glyph_units(text) * size / usable) + (1 if glyph_units(text) * size % usable else 0))
        total += lines * size * spacing * 1.22
        total += Emu(p.space_after).pt if p.space_after else 0.0
    return total, Emu(shape.height).pt


def audit(path: Path) -> int:
    prs = Presentation(path)
    slide_w, slide_h = prs.slide_width, prs.slide_height
    problems = 0
    for index, slide in enumerate(prs.slides, 1):
        issues = []
        boxes = []
        for shape in slide.shapes:
            left, top = shape.left or 0, shape.top or 0
            width, height = shape.width or 0, shape.height or 0
            if left < 0 or top < 0 or left + width > slide_w + 2000 or top + height > slide_h + 2000:
                issues.append(f"off-slide: {shape.shape_type} at "
                              f"({Emu(left).inches:.2f},{Emu(top).inches:.2f}) "
                              f"{Emu(width).inches:.2f}x{Emu(height).inches:.2f}")
            if shape.has_text_frame and shape.text_frame.text.strip():
                needed, have = estimate_height(shape)
                if needed > have * SLACK:
                    preview = shape.text_frame.text.strip().replace("\n", " ")[:28]
                    issues.append(f"text overflow: needs ~{needed:.0f}pt, box {have:.0f}pt  "
                                  f"[{preview!r}]")
            if shape.has_table:
                needed = sum(Emu(r.height or 0).pt for r in shape.table.rows)
                if Emu(top).pt + needed > Emu(slide_h).pt - 6:
                    issues.append(f"table runs past the slide bottom by "
                                  f"{Emu(top).pt + needed - Emu(slide_h).pt:.0f}pt")
            boxes.append(shape)

        # filled panels overlapping heavily = one panel hidden behind another
        fills = [b for b in boxes if not b.has_text_frame or not b.text_frame.text.strip()]
        for i in range(len(fills)):
            for j in range(i + 1, len(fills)):
                a, b = fills[i], fills[j]
                ox = min(a.left + a.width, b.left + b.width) - max(a.left, b.left)
                oy = min(a.top + a.height, b.top + b.height) - max(a.top, b.top)
                if ox > 0 and oy > 0:
                    area = ox * oy
                    smaller = min(a.width * a.height, b.width * b.height)
                    if area / smaller > 0.35:
                        issues.append("panels overlap >35% "
                                      f"(top {Emu(a.top).inches:.1f}in vs {Emu(b.top).inches:.1f}in)")

        if issues:
            problems += len(issues)
            print(f"\nslide {index}:")
            for issue in issues:
                print(f"  - {issue}")

    print(f"\n{problems} issue(s) across {len(prs.slides)} slides")
    return 0 if problems == 0 else 1


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("task_io.pptx")
    raise SystemExit(audit(target))

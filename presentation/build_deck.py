"""Build presentation/stray_p4_tr_ka.pptx (5 slides, 2-minute talk, audit-proof technical depth).

Every number is verified directly against docs/results.md and docs/error_analysis.md (2026-12-13).
Reviewed and hardened with independent Correctness/Rigor (Astra 6.3) and Design/Delivery (Opus 5.5) audits.
Uses matplotlib (300 DPI) for exact CI error bars & dot decimals, and python-pptx for 16:9 layout + ~235w notes.
"""
from __future__ import annotations

import re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent
CHART_DIR = ROOT / "preview_slides" / "_charts"
CHART_DIR.mkdir(parents=True, exist_ok=True)
OUT_PPTX = ROOT / "stray_p4_tr_ka.pptx"

# Palette (consistent semantics: Teal = Direct / positive, Red = English Pivot / bug, Navy = 3.3B, Slate = 600M)
C_DARK = "#161B26"
C_DARK_CARD = "#222A3A"
C_DARK_BORDER = "#334155"
C_LIGHT = "#FFFFFF"
C_LIGHT_CARD = "#F1F5F9"
C_BAD_BG = "#FDF0F2"
C_BAD_BORDER = "#F3C6CE"
C_GOOD_BG = "#ECF7F8"
C_WARN_BG = "#FFFBEB"
C_TEXT = "#111827"
C_TEXT_MUTED = "#475569"
C_TEXT_LIGHT = "#E2E8F0"
C_TEXT_SUB = "#94A3B8"
C_RED = "#C8102E"
C_TEAL = "#0F766E"
C_AMBER = "#B45309"
C_SLATE = "#64748B"
C_NAVY = "#1E293B"
# Dark-slide bright semantic accents (same meaning, high contrast on C_DARK)
C_TEAL_LT = "#5EEAD4"
C_RED_LT = "#FDA4AF"
C_AMBER_LT = "#FCD34D"

FONT_HEAD = "Georgia"
FONT_BODY = "Calibri"
FONT_GEO = "Sylfaen"


def rgb(hex_str: str) -> RGBColor:
    h = hex_str.lstrip("#")
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


# =====================================================================
# 1. CHART GENERATORS (300 DPI, exact dot decimals, consistent metrics)
# =====================================================================
plt.rcParams["font.sans-serif"] = ["Calibri", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def make_chart_scarcity() -> Path:
    """Slide 1: OPUS raw parallel alignment pairs (millions, dark background)."""
    path = CHART_DIR / "chart_scarcity.png"
    fig, ax = plt.subplots(figsize=(5.5, 3.0), dpi=300)
    fig.patch.set_facecolor(C_DARK)
    ax.set_facecolor(C_DARK)

    labels = ["tr–ka\n(our pair)", "ka–en", "tr–en"]
    vals = [1.37, 16.1, 276.5]
    colors = [C_RED, "#64748B", "#94A3B8"]

    y = np.arange(len(labels))
    bars = ax.barh(y, vals, height=0.52, color=colors, edgecolor="none")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, color=C_TEXT_LIGHT, fontsize=11.5, fontweight="bold")
    ax.set_xlim(0, 345)
    ax.set_xticks([])
    for spine in ["top", "right", "bottom"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#475569")
    ax.spines["left"].set_linewidth(1.0)
    ax.tick_params(axis="y", length=0, pad=8)

    for bar, v in zip(bars, vals):
        txt = f"{v:.2f}M" if v < 10 else f"{v:.1f}M"
        ax.text(
            v + 6,
            bar.get_y() + bar.get_height() / 2,
            txt,
            va="center",
            ha="left",
            color="#FFFFFF" if v < 10 else C_TEXT_LIGHT,
            fontsize=12,
            fontweight="bold",
        )

    ax.set_title(
        "OPUS raw alignment pairs (millions)",
        color="#FFFFFF",
        fontsize=12.5,
        fontweight="bold",
        loc="left",
        pad=10,
    )
    fig.tight_layout(pad=0.6)
    fig.savefig(path, dpi=300, facecolor=C_DARK)
    plt.close(fig)
    return path


def make_chart_pseudo_georgian() -> Path:
    """Slide 2: Single consistent detector across all bars — Decoded-as-Bulgarian outputs on tr->ka (N=1,012)."""
    path = CHART_DIR / "chart_pseudo_georgian.png"
    fig, ax = plt.subplots(figsize=(5.7, 3.65), dpi=300)
    fig.patch.set_facecolor(C_LIGHT)
    ax.set_facecolor(C_LIGHT)

    labels = [
        "600M Direct",
        "600M English Pivot",
        "3.3B Direct",
        "3.3B English Pivot",
        "3.3B Human English (Oracle)",
        "3.3B Ban Archaic Tokens",
        "3.3B Russian Pivot",
    ]
    # EVERY bar uses the EXACT same detector: decoded-as-Bulgarian count from docs/results.md §3!
    vals = [0, 7, 0, 36, 27, 22, 0]
    colors = [C_TEAL, C_RED, C_TEAL, C_RED, "#E11D48", C_AMBER, C_SLATE]
    annotations = [
        "0",
        "7  (7 archaic)",
        "0",
        "36  (39 archaic)",
        "27  (34 archaic; en→ka bug)",
        "22  (0 archaic, vs 35 ctrl)",
        "0",
    ]

    y = np.arange(len(labels))
    bars = ax.barh(y, vals, height=0.58, color=colors, edgecolor="none")
    ax.invert_yaxis()
    ax.set_yticks(y)
    ax.set_yticklabels(labels, color=C_TEXT, fontsize=10.2, fontweight="bold")
    ax.set_xlim(0, 62)
    ax.set_xticks([])
    for spine in ["top", "right", "bottom"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.tick_params(axis="y", length=0, pad=7)

    for bar, v, ann in zip(bars, vals, annotations):
        ax.text(
            v + 1.0,
            bar.get_y() + bar.get_height() / 2,
            ann,
            va="center",
            ha="left",
            color=C_TEXT if v > 0 else C_TEAL,
            fontsize=9.6,
            fontweight="bold",
        )

    ax.set_title(
        "Decoded-as-Bulgarian outputs, tr→ka (of 1,012 FLORES)",
        color=C_TEXT,
        fontsize=11.3,
        fontweight="bold",
        loc="left",
        pad=8,
    )
    fig.tight_layout(pad=0.5)
    fig.savefig(path, dpi=300, facecolor=C_LIGHT)
    plt.close(fig)
    return path


def make_chart_scale_flip() -> Path:
    """Slide 3: Direct - Pivot BLEU gap colored consistently by model (600M slate, 3.3B navy) + real 95% CIs."""
    path = CHART_DIR / "chart_scale_flip.png"
    fig, ax = plt.subplots(figsize=(6.2, 4.15), dpi=300)
    fig.patch.set_facecolor(C_LIGHT)
    ax.set_facecolor(C_LIGHT)

    dirs = ["tr → ka\n(into Georgian)", "ka → tr\n(into Turkish)"]
    x = np.arange(len(dirs))
    w = 0.31

    # Exact values and 95% article-clustered CIs from docs/results.md §1
    v600 = np.array([-1.35, -1.15])
    lo600 = np.array([-1.95, -1.76])
    hi600 = np.array([-0.76, -0.53])
    err600 = np.vstack([v600 - lo600, hi600 - v600])

    v33 = np.array([+0.97, -1.36])
    lo33 = np.array([+0.21, -2.09])
    hi33 = np.array([+1.75, -0.64])
    err33 = np.vstack([v33 - lo33, hi33 - v33])

    # Subtle shaded outcome regions so bar colors stay strictly by model!
    ax.axhspan(0, 2.45, color="#ECFDF5", alpha=0.45, zorder=0)
    ax.axhspan(-2.85, 0, color="#FFF1F2", alpha=0.35, zorder=0)

    ax.bar(x - w / 2, v600, width=w, color="#94A3B8", label="NLLB-600M (distilled baseline)", zorder=3)
    ax.bar(x + w / 2, v33, width=w, color=C_NAVY, label="NLLB-3.3B (scale-up)", zorder=3)

    ax.errorbar(x - w / 2, v600, yerr=err600, fmt="none", ecolor="#334155", elinewidth=1.6, capsize=4.5, zorder=4)
    ax.errorbar(x + w / 2, v33, yerr=err33, fmt="none", ecolor="#0F172A", elinewidth=1.6, capsize=4.5, zorder=4)

    ax.axhline(0, color="#1E293B", linewidth=1.2, zorder=2)
    ax.grid(axis="y", color="#E2E8F0", linewidth=0.75, zorder=1)
    ax.set_ylim(-2.85, 2.45)
    ax.set_xticks(x)
    ax.set_xticklabels(dirs, color=C_TEXT, fontsize=11, fontweight="bold")
    ax.set_ylabel("Δ BLEU (Direct − Pivot)", color=C_TEXT_MUTED, fontsize=10.5, fontweight="bold")
    ax.tick_params(axis="y", colors=C_TEXT_MUTED, labelsize=9.5)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")

    for i, (val, lo, hi) in enumerate(zip(v600, lo600, hi600)):
        ax.text(x[i] - w / 2, lo - 0.13, f"{val:+.2f}*", ha="center", va="top", fontsize=10.5, fontweight="bold", color="#334155")
    for i, (val, lo, hi) in enumerate(zip(v33, lo33, hi33)):
        ypos = hi + 0.11 if val > 0 else lo - 0.13
        va = "bottom" if val > 0 else "top"
        ax.text(x[i] + w / 2, ypos, f"{val:+.2f}*", ha="center", va=va, fontsize=10.5, fontweight="bold", color=C_NAVY)

    ax.text(-0.46, 2.28, "↑ Direct wins", ha="left", va="top", fontsize=9.8, fontweight="bold", color=C_TEAL)
    ax.text(-0.46, -2.68, "↓ Pivot wins", ha="left", va="bottom", fontsize=9.8, fontweight="bold", color=C_RED)

    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.98), frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=9.0)
    ax.set_title(
        "BLEU gap (Direct − Pivot) with pointwise 95% clustered CIs (* excludes 0)",
        color=C_TEXT,
        fontsize=10.6,
        fontweight="bold",
        loc="left",
        pad=10,
    )
    fig.tight_layout(pad=0.5)
    fig.savefig(path, dpi=300, facecolor=C_LIGHT)
    plt.close(fig)
    return path


def make_chart_judge_swap() -> Path:
    """Slide 4: NLLB-600M Swap consistency Cohen's kappa + first-position picks (no arbitrary cutoff line)."""
    path = CHART_DIR / "chart_judge_swap.png"
    fig, ax = plt.subplots(figsize=(6.2, 4.15), dpi=300)
    fig.patch.set_facecolor(C_LIGHT)
    ax.set_facecolor(C_LIGHT)

    judges = ["Gemini 3.8\nFlash", "Jev 1.14\n(~80% rev.)", "Qwen3\n32B", "Gemma-3\n27B", "Phi-4\n(149/175)"]
    k_trka = [0.73, 0.60, 0.19, 0.09, 0.05]
    k_katr = [0.71, 0.54, -0.11, 0.08, 0.19]
    pos_bias = ["54%", "46–47%", "68–77%", "69–70%", "55–75%"]

    x = np.arange(len(judges))
    w = 0.34

    ax.bar(x - w / 2, k_trka, width=w, color=C_NAVY, label="tr → ka", zorder=3)
    ax.bar(x + w / 2, k_katr, width=w, color="#94A3B8", label="ka → tr", zorder=3)
    ax.axhline(0, color="#1E293B", linewidth=1.1, zorder=2)

    ax.grid(axis="y", color="#E2E8F0", linewidth=0.8, zorder=0)
    ax.set_ylim(-0.24, 0.96)
    ax.set_xticks(x)
    ax.set_xticklabels(judges, color=C_TEXT, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Swap Consistency (Cohen's κ)", color=C_TEXT_MUTED, fontsize=10.5, fontweight="bold")
    ax.tick_params(axis="y", colors=C_TEXT_MUTED, labelsize=9.5)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")

    for i in range(len(judges)):
        for offset, val in [(-w / 2, k_trka[i]), (w / 2, k_katr[i])]:
            ypos = val + 0.02 if val >= 0 else val - 0.025
            va = "bottom" if val >= 0 else "top"
            ax.text(x[i] + offset, ypos, f"{val:.2f}", ha="center", va=va, fontsize=8.8, fontweight="bold", color=C_TEXT)
        top_y = max(k_trka[i], k_katr[i], 0) + 0.115
        is_bad = i >= 2
        ax.text(
            x[i],
            top_y,
            pos_bias[i],
            ha="center",
            va="center",
            fontsize=8.2,
            fontweight="bold",
            color=C_RED if is_bad else C_TEAL,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEE2E2" if is_bad else "#E6F4F1", edgecolor="none"),
        )

    ax.text(2.05, 0.89, "Badges = first-position picks (50% = neutral)", ha="center", va="center", fontsize=8.3, style="italic", color=C_TEXT_MUTED)
    ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=9.2)
    ax.set_title(
        "NLLB-600M: Swap consistency κ & first-position picks (200 items/dir)",
        color=C_TEXT,
        fontsize=10.8,
        fontweight="bold",
        loc="left",
        pad=10,
    )
    fig.tight_layout(pad=0.5)
    fig.savefig(path, dpi=300, facecolor=C_LIGHT)
    plt.close(fig)
    return path


# =====================================================================
# 2. PPTX LAYOUT HELPERS (16:9 widescreen 13.333 x 7.5 in)
# =====================================================================
def set_bg(slide, hex_color: str) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = rgb(hex_color)


def add_box(slide, x, y, w, h, fill_hex, border_hex=None, radius=0.06, border_pt=1.0):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.adjustments[0] = radius
    if fill_hex is None:
        shape.fill.background()
    else:
        shape.fill.solid()
        shape.fill.fore_color.rgb = rgb(fill_hex)
    if border_hex:
        shape.line.color.rgb = rgb(border_hex)
        shape.line.width = Pt(border_pt)
    else:
        shape.line.fill.background()
    return shape


def add_text(
    slide,
    x,
    y,
    w,
    h,
    text: str,
    size: float = 14,
    bold: bool = False,
    italic: bool = False,
    color: str = C_TEXT,
    font: str = FONT_BODY,
    align=PP_ALIGN.LEFT,
    valign=MSO_ANCHOR.TOP,
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = rgb(color)
    return tb


def add_rich_text(
    slide,
    x,
    y,
    w,
    h,
    paragraphs,
    size: float = 14,
    default_color: str = C_TEXT,
    default_bold: bool = False,
    default_italic: bool = False,
    font: str = FONT_BODY,
    align=PP_ALIGN.LEFT,
    valign=MSO_ANCHOR.TOP,
    space_after: float = 0,
):
    """Add a textbox with inline semantic color/bold/italic runs.

    Each item in `paragraphs` is a list of span tuples:
      (text,) or (text, color) or (text, color, bold) or (text, color, bold, italic)
    Use None in any slot to inherit the default.
    """
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for p_idx, spans in enumerate(paragraphs):
        p = tf.paragraphs[0] if p_idx == 0 else tf.add_paragraph()
        p.alignment = align
        if space_after:
            p.space_after = Pt(space_after)
        for span in spans:
            txt = span[0]
            col = span[1] if len(span) > 1 and span[1] is not None else default_color
            bld = span[2] if len(span) > 2 and span[2] is not None else default_bold
            itl = span[3] if len(span) > 3 and span[3] is not None else default_italic
            run = p.add_run()
            run.text = txt
            run.font.name = font
            run.font.size = Pt(size)
            run.font.bold = bld
            run.font.italic = itl
            run.font.color.rgb = rgb(col)
    return tb


def add_header_and_footer(slide, title, slide_num: int, kicker: str = "") -> None:
    set_bg(slide, C_LIGHT)
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = rgb(C_DARK)
    bar.line.fill.background()

    if kicker:
        add_text(slide, 0.6, 0.22, 11.0, 0.28, kicker.upper(), size=10.5, bold=True, color=C_TEAL)
        if isinstance(title, str):
            add_text(slide, 0.6, 0.48, 12.1, 0.65, title, size=27.5, bold=True, color=C_TEXT, font=FONT_HEAD)
        else:
            add_rich_text(slide, 0.6, 0.48, 12.1, 0.65, [title], size=27.5, default_color=C_TEXT, default_bold=True, font=FONT_HEAD)
    else:
        if isinstance(title, str):
            add_text(slide, 0.6, 0.30, 12.1, 0.72, title, size=30, bold=True, color=C_TEXT, font=FONT_HEAD)
        else:
            add_rich_text(slide, 0.6, 0.30, 12.1, 0.72, [title], size=30, default_color=C_TEXT, default_bold=True, font=FONT_HEAD)

    div = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(1.18), Inches(12.133), Inches(0.018))
    div.fill.solid()
    div.fill.fore_color.rgb = rgb("#E2E8F0")
    div.line.fill.background()

    add_text(
        slide,
        0.6,
        7.05,
        10.8,
        0.30,
        "stray · Turkish (tur_Latn) ↔ Georgian (kat_Geor) · FLORES-200 devtest (N = 1,012/dir, 281 clusters, beam 4)",
        size=10.5,
        color=C_TEXT_MUTED,
    )
    add_text(slide, 11.8, 7.05, 0.93, 0.30, f"{slide_num} / 5", size=10.5, bold=True, color=C_TEXT_MUTED, align=PP_ALIGN.RIGHT)


def set_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def build() -> None:
    ch1 = make_chart_scarcity()
    ch2 = make_chart_pseudo_georgian()
    ch3 = make_chart_scale_flip()
    ch4 = make_chart_judge_swap()

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # =================================================================
    # SLIDE 1 — Question, Slide-19 Problem & Scarcity (0:00–0:19)
    # =================================================================
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, C_DARK)
    strip = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.14), Inches(7.5))
    strip.fill.solid()
    strip.fill.fore_color.rgb = rgb(C_TEAL)
    strip.line.fill.background()

    add_text(s1, 0.7, 0.42, 9.0, 0.35, "NLP PROJECT 4 · GROUP STRAY · İSMET EFE BALIK", size=12, bold=True, color=C_TEXT_SUB)
    add_rich_text(
        s1, 0.7, 0.86, 11.8, 1.50,
        [
            [("Turkish ↔ Georgian:", "#FFFFFF", True)],
            [("direct", C_TEAL_LT, True), (", or ", "#FFFFFF", True), ("through English", C_RED_LT, True), ("?", "#FFFFFF", True)],
        ],
        size=44, default_color="#FFFFFF", default_bold=True, font=FONT_HEAD,
    )

    # Slide 19 "Who needs it & What counts as success" box
    add_box(s1, 0.7, 2.48, 6.1, 1.15, C_DARK_CARD, border_hex=C_DARK_BORDER, radius=0.10)
    add_text(s1, 0.9, 2.57, 5.7, 0.26, "WHO NEEDS IT & SUCCESS CRITERION (SLIDE 19)", size=10, bold=True, color=C_TEAL_LT)
    add_rich_text(
        s1, 0.9, 2.84, 5.7, 0.74,
        [
            [
                ("Artvin/Trabzon–Batumi", "#FFFFFF", True),
                (" border trade, medical tourism & community subtitles (", C_TEXT_LIGHT, False),
                ("tur_Latn ↔ kat_Geor", C_TEAL_LT, True),
                (").", C_TEXT_LIGHT, False),
            ],
            [
                ("Success: ", C_AMBER_LT, True),
                ("preserve ", C_TEXT_LIGHT, False),
                ("roles, formality & reveals", "#FFFFFF", True),
                ("; flag ambiguous fragments for context.", C_TEXT_LIGHT, False),
            ],
        ],
        size=12.0, default_color=C_TEXT_LIGHT,
    )

    # Route diagram
    def route_node(x, y, label, fill):
        ov = s1.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(0.80), Inches(0.80))
        ov.fill.solid()
        ov.fill.fore_color.rgb = rgb(fill)
        ov.line.color.rgb = rgb("#475569")
        ov.line.width = Pt(1.2)
        tf = ov.text_frame
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = label
        r.font.name = FONT_BODY
        r.font.size = Pt(16)
        r.font.bold = True
        r.font.color.rgb = rgb("#FFFFFF")

    def route_arrow(x, y, w, fill):
        arr = s1.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(0.24))
        arr.fill.solid()
        arr.fill.fore_color.rgb = rgb(fill)
        arr.line.fill.background()

    route_node(0.75, 3.92, "TR", C_DARK_CARD)
    route_arrow(1.66, 4.20, 3.98, C_TEAL)
    route_node(5.75, 3.92, "KA", C_DARK_CARD)
    add_text(s1, 1.66, 3.83, 3.98, 0.34, "Direct · 1 pass (forced target tag)", size=13, bold=True, color="#5EEAD4", align=PP_ALIGN.CENTER)

    route_node(0.75, 4.98, "TR", C_DARK_CARD)
    route_arrow(1.66, 5.26, 1.48, C_RED)
    route_node(3.25, 4.98, "EN", "#475569")
    route_arrow(4.16, 5.26, 1.48, C_RED)
    route_node(5.75, 4.98, "KA", C_DARK_CARD)
    add_text(s1, 1.65, 5.84, 4.05, 0.34, "English pivot · 2 passes (English saved)", size=13, bold=True, color="#FDA4AF", align=PP_ALIGN.CENTER)

    # Right scarcity chart (wave 1)
    pic1 = s1.shapes.add_picture(str(ch1), Inches(7.2), Inches(2.48), width=Inches(5.55))
    pic1.name = "wave_1_chart1"
    cap1 = add_rich_text(
        s1, 7.25, 5.62, 5.4, 0.40,
        [[
            ("tr–ka has ", C_TEXT_SUB, False, True),
            ("~202× fewer", C_RED_LT, True, True),
            (" raw OPUS pairs than tr–en (", C_TEXT_SUB, False, True),
            ("1.37M", C_RED_LT, True, True),
            (" vs 276.5M)", C_TEXT_SUB, False, True),
        ]],
        size=12, default_color=C_TEXT_SUB, default_italic=True, align=PP_ALIGN.CENTER,
    )
    cap1.name = "wave_1_cap1"

    # Concise bottom setup bar (wave 2)
    bbar1 = add_box(s1, 0.7, 6.42, 11.95, 0.62, C_DARK_CARD, border_hex=C_DARK_BORDER, radius=0.14)
    bbar1.name = "wave_2_bar1"
    btxt1 = add_rich_text(
        s1, 0.9, 6.53, 11.55, 0.38,
        [[
            ("NLLB-600M", "#FFFFFF", True),
            (" official baseline (+ 3.3B, LoRA, MADLAD-3B)", C_TEXT_SUB, False),
            ("  ·  ", "#475569", True),
            ("FLORES-200 devtest ", C_TEXT_LIGHT, False),
            ("1,012 × 2 dirs", C_TEAL_LT, True),
            ("  ·  ", "#475569", True),
            ("beam 4", "#FFFFFF", True),
            ("  ·  ", "#475569", True),
            ("frozen first", C_AMBER_LT, True),
        ]],
        size=13, default_color=C_TEXT_LIGHT, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )
    btxt1.name = "wave_2_bartxt1"

    set_notes(
        s1,
        "[0:00–0:18 · ~34w]\n"
        "Turkey and Georgia are neighbours, yet OPUS has 200 times less Turkish–Georgian data than Turkish–English.\n"
        "Using NLLB-200 at beam 4 on 1,012 frozen FLORES sentences: should we translate directly, or pivot through English?"
    )

    # =================================================================
    # SLIDE 2 — Main Discovery: Bulgarian in Georgian Letters (0:20–0:50)
    # =================================================================
    s2 = prs.slides.add_slide(blank)
    add_header_and_footer(
        s2,
        [("The English pivot hides ", C_TEXT, True), ("Bulgarian", C_RED, True), (" behind Georgian letters", C_TEXT, True)],
        2,
        kicker="Finding 1 · Output-language audit (Slide 18) & Subtitles",
    )

    # Left: 4-step forensic trace — compact steps 1-2, larger hero steps 3-4!
    add_box(s2, 0.6, 1.38, 6.1, 0.88, C_LIGHT_CARD, border_hex="#E2E8F0", radius=0.08)
    add_rich_text(
        s2, 0.8, 1.45, 5.7, 0.25,
        [[("1  TURKISH SOURCE ", C_NAVY, True), ("(flores_test_0006)", C_TEXT_MUTED, False)]],
        size=10.0,
    )
    add_text(s2, 0.8, 1.72, 5.7, 0.44, "WiFi ile çalışan bir kapı zili yaptığını söyledi.", size=14.0, color=C_TEXT)

    add_box(s2, 0.6, 2.38, 6.1, 0.88, C_LIGHT_CARD, border_hex="#E2E8F0", radius=0.08)
    add_rich_text(
        s2, 0.8, 2.45, 5.7, 0.25,
        [[("2  PASS 1 → ENGLISH ", C_NAVY, True), ("(CORRECT)", C_TEAL, True)]],
        size=10.0,
    )
    add_text(s2, 0.8, 2.72, 5.7, 0.44, "He said he made a doorbell that worked with WiFi.", size=14.0, color=C_TEXT)

    # Step 3 hero card (wave 1)
    s2_b3 = add_box(s2, 0.6, 3.38, 6.1, 1.45, C_BAD_BG, border_hex=C_BAD_BORDER, radius=0.08)
    s2_b3.name = "wave_1_s2_step3_box"
    s2_l3 = add_rich_text(
        s2, 0.8, 3.47, 5.7, 0.26,
        [[
            ("3  PASS 2 → “GEORGIAN” (NLLB-600M PIVOT)", C_RED, True),
            ("  ·  ", C_TEXT_MUTED, True),
            ("DIRECT WRITES REAL GEORGIAN", C_TEAL, True),
        ]],
        size=10.0,
    )
    s2_l3.name = "wave_1_s2_step3_lbl"
    tb_geo = s2.shapes.add_textbox(Inches(0.8), Inches(3.78), Inches(5.7), Inches(0.65))
    tb_geo.name = "wave_1_s2_step3_geo"
    tf_geo = tb_geo.text_frame
    tf_geo.word_wrap = True
    p_geo = tf_geo.paragraphs[0]
    for part in re.split(r"([ჱჲ])", "კაჱა, ფვ ნაოპაგთ ჟჲბჲნკა, კჲი ოპვრთგა ჟ Wi-Fi-ს."):
        if not part:
            continue
        r = p_geo.add_run()
        r.text = part
        r.font.name = FONT_GEO
        r.font.size = Pt(17.5)
        if part in ("ჱ", "ჲ"):
            r.font.color.rgb = rgb(C_RED)
            r.font.bold = True
        else:
            r.font.color.rgb = rgb(C_TEXT)
    s2_c3 = add_text(
        s2, 0.8, 4.46, 5.7, 0.30,
        "Red ჱ ჲ = archaic letters modern Georgian dropped (script-ratio check still passes!).",
        size=10.5, italic=True, color=C_RED,
    )
    s2_c3.name = "wave_1_s2_step3_cap"

    # Step 4 decode card (wave 2)
    s2_b4 = add_box(s2, 0.6, 4.96, 6.1, 1.05, C_BAD_BG, border_hex=C_BAD_BORDER, radius=0.08)
    s2_b4.name = "wave_2_s2_step4_box"
    s2_l4 = add_text(s2, 0.8, 5.04, 5.7, 0.25, "4  READ BACK BY ALPHABET POSITION → BULGARIAN FRAGMENTS", size=10.0, bold=True, color=C_RED)
    s2_l4.name = "wave_2_s2_step4_lbl"
    s2_t4 = add_rich_text(
        s2, 0.8, 5.32, 5.7, 0.62,
        [
            [("каза, че направи … с Wi-Fi", C_RED, True)],
            [("Bulgarian: ", C_TEXT_MUTED, True), ("“said that he made … with Wi-Fi”", C_TEXT, True)],
        ],
        size=13.5,
    )
    s2_t4.name = "wave_2_s2_step4_txt"

    # Compact Subtitle proof strip (wave 3)
    s2_sb = add_box(s2, 0.6, 6.14, 6.1, 0.72, C_GOOD_BG, border_hex="#99F6E4", radius=0.08)
    s2_sb.name = "wave_3_s2_sub_box"
    s2_st = add_rich_text(
        s2, 0.8, 6.22, 5.7, 0.56,
        [[
            ("Subtitle slice", C_TEAL, True),
            (" (16 AI scenes, verified natural): ", C_TEXT_MUTED, False),
            ("600M Direct", C_TEAL, True),
            (" keeps key fact ", C_TEXT, False),
            ("12 vs 5", C_TEAL, True),
            (" (Gemini, ", C_TEXT_MUTED, False),
            ("p\u00A0=\u00A00.016", C_TEXT, True),
            ("; Jev n.s.) — driven by ", C_TEXT_MUTED, False),
            ("8/16 archaic pivot failures", C_RED, True),
            (" vs ", C_TEXT_MUTED, False),
            ("0/16 Direct", C_TEAL, True),
            (".", C_TEXT_MUTED, False),
        ]],
        size=11.0,
    )
    s2_st.name = "wave_3_s2_sub_txt"

    # Right: Consistent decoded-Bulgarian chart (wave 2) + sharp takeaway box (wave 3)
    pic2 = s2.shapes.add_picture(str(ch2), Inches(6.95), Inches(1.36), width=Inches(5.80))
    pic2.name = "wave_2_chart2"

    s2_rb = add_box(s2, 7.0, 5.20, 5.73, 1.66, C_LIGHT_CARD, border_hex="#E2E8F0", radius=0.08)
    s2_rb.name = "wave_3_s2_rbox"
    tb2 = add_rich_text(
        s2, 7.18, 5.30, 5.40, 1.46,
        [
            [
                ("• Script checks miss it: ", C_RED, True),
                ("Banning archaic tokens drops archaic flags ", C_TEXT_MUTED, False),
                ("39→0", C_AMBER, True),
                (", yet ", C_TEXT_MUTED, False),
                ("22 outputs still decode as Bulgarian", C_RED, True),
                (" (vs 35 control).", C_TEXT_MUTED, False),
            ],
            [
                ("• Bug is in en→ka: ", C_NAVY, True),
                ("Even ", C_TEXT_MUTED, False),
                ("human English", C_TEXT, True),
                (" triggers ", C_TEXT_MUTED, False),
                ("27 decoded Bulgarian", C_RED, True),
                (" outputs (34 archaic). ", C_TEXT_MUTED, False),
                ("Direct & Russian pivot = 0.", C_TEAL, True),
            ],
        ],
        size=12.3, default_color=C_TEXT_MUTED, space_after=8,
    )
    tb2.name = "wave_3_s2_rtxt"

    set_notes(
        s2,
        "[0:18–0:45 · ~48w]\n"
        "Our main finding: NLLB's English pivot sometimes writes Bulgarian using Georgian letters by alphabet position. "
        "Script checks miss it; two archaic letters expose it.\n"
        "It hits 7 at 600M, 36 at 3.3B, and half our subtitles — zero on Direct. Even human English triggers it."
    )

    # =================================================================
    # SLIDE 3 — Scale Flip, Directionality & FARABI LoRA (0:50–1:14)
    # =================================================================
    s3 = prs.slides.add_slide(blank)
    add_header_and_footer(s3, "Route winner flips with scale; LoRA beats full fine-tuning", 3, kicker="Finding 2 · SacreBLEU (flores200), COMET & Bonus #2 adaptation")

    # Left: BLEU-gap chart (wave 1)
    pic3 = s3.shapes.add_picture(str(ch3), Inches(0.55), Inches(1.38), width=Inches(6.55))
    pic3.name = "wave_1_chart3"

    # Official 600M floor + MADLAD failure strip (wave 1)
    s3_fb = add_box(s3, 0.62, 5.95, 6.42, 0.90, C_LIGHT_CARD, border_hex="#E2E8F0", radius=0.08)
    s3_fb.name = "wave_1_s3_fbox"
    s3_fl = add_rich_text(
        s3, 0.78, 6.01, 6.15, 0.24,
        [[
            ("600M FLOOR (", C_TEXT_MUTED, True),
            ("DIRECT", C_TEAL, True),
            (" / ", C_TEXT_MUTED, True),
            ("PIVOT", C_RED, True),
            (") & EXPLORATORY BACKBONE CHECK", C_TEXT_MUTED, True),
        ]],
        size=9.5,
    )
    s3_fl.name = "wave_1_s3_flbl"
    s3_ft = add_rich_text(
        s3, 0.78, 6.26, 6.15, 0.54,
        [
            [
                ("tr→ka: ", C_NAVY, True),
                ("24.57", C_TEAL, True),
                (" / ", C_TEXT_MUTED, False),
                ("25.92", C_RED, True),
                (" BLEU (chrF++ 40.6 / 41.7)  ·  ", C_TEXT_MUTED, False),
                ("ka→tr: ", C_NAVY, True),
                ("18.69", C_TEAL, True),
                (" / ", C_TEXT_MUTED, False),
                ("19.84", C_RED, True),
                (" (40.0 / 40.8)", C_TEXT_MUTED, False),
            ],
            [
                ("3.3B tr→ka COMET: ", C_NAVY, True),
                ("0.839 vs 0.799 (+0.040*)", C_TEAL, True),
                (". ", C_TEXT_MUTED, False),
                ("MADLAD-3B collapses", C_RED, True),
                (" (4.3 / 2.9 BLEU; 673 BG).", C_RED, False),
            ],
        ],
        size=10.7,
    )
    s3_ft.name = "wave_1_s3_ftxt"

    # Right: 3 airy, super-scannable cards with inline semantic color-coding (waves 2, 3, 4)
    cards_s3 = [
        (
            "+2.32 swing",
            "tr→ka flips across models",
            [
                [
                    ("600M: ", C_TEXT_MUTED, False),
                    ("Pivot (−1.35*)", C_RED, True),
                    (" → 3.3B: ", C_TEXT_MUTED, False),
                    ("Direct (+0.97*)", C_TEAL, True),
                    (", CI ", C_TEXT_MUTED, False),
                    ("[+1.44,\u00A0+3.24]*", C_TEAL, True),
                    (".", C_TEXT_MUTED, False),
                ],
                [
                    ("ka→tr", C_TEXT, True),
                    (" favors ", C_TEXT_MUTED, False),
                    ("Pivot", C_RED, True),
                    (" at both sizes (same across beams 1, 4, 8).", C_TEXT_MUTED, False),
                ],
            ],
            C_TEAL,
            C_GOOD_BG,
        ),
        (
            "+0.58* BLEU",
            "Bonus #2: LoRA > Full FT",
            [
                [
                    ("Frozen 600M ", C_TEXT_MUTED, False),
                    ("LoRA (0.38% weights)", C_NAVY, True),
                    (" beats full FT (", C_TEXT_MUTED, False),
                    ("−0.46*\u00A0/\u00A0−0.71*", C_RED, True),
                    (").", C_TEXT_MUTED, False),
                ],
                [
                    ("Exploratory ", C_TEXT_MUTED, False),
                    ("script-filter", C_AMBER, True),
                    (" (47% noisy pairs cut) reaches ", C_TEXT_MUTED, False),
                    ("+0.96*", C_TEAL, True),
                    (".", C_TEXT_MUTED, False),
                ],
            ],
            C_NAVY,
            C_LIGHT_CARD,
        ),
        (
            "+1.34* BLEU",
            "3.3B LoRA closes ka→tr gap",
            [
                [
                    ("Same LoRA on ", C_TEXT_MUTED, False),
                    ("3.3B", C_NAVY, True),
                    (" matches ", C_TEXT_MUTED, False),
                    ("Pivot on ka→tr", C_RED, True),
                    (" (", C_TEXT_MUTED, False),
                    ("24.84 vs 24.86", C_TEAL, True),
                    (", n.s.;", C_TEXT_MUTED, False),
                ],
                [
                    ("A100 LoRA vs L4 baseline", C_AMBER, True),
                    (").", C_TEXT_MUTED, False),
                ],
            ],
            C_TEAL,
            C_LIGHT_CARD,
        ),
    ]
    yc = 1.40
    for ci, (big, subhead, desc_paras, accent, bg) in enumerate(cards_s3, start=2):
        cb = add_box(s3, 7.35, yc, 5.38, 1.70, bg, border_hex="#E2E8F0", radius=0.08)
        cb.name = f"wave_{ci}_s3_cbox"
        bar_c = s3.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(7.35), Inches(yc), Inches(0.10), Inches(1.70))
        bar_c.fill.solid()
        bar_c.fill.fore_color.rgb = rgb(accent)
        bar_c.line.fill.background()
        bar_c.name = f"wave_{ci}_s3_cbar"

        t1 = add_text(s3, 7.58, yc + 0.12, 2.35, 0.45, big, size=23, bold=True, color=accent, font=FONT_HEAD)
        t1.name = f"wave_{ci}_s3_cbig"
        t2 = add_text(s3, 9.85, yc + 0.19, 2.75, 0.35, subhead, size=11.5, bold=True, color=C_TEXT, align=PP_ALIGN.RIGHT)
        t2.name = f"wave_{ci}_s3_csub"
        t3 = add_rich_text(s3, 7.58, yc + 0.68, 5.06, 0.92, desc_paras, size=11.5, default_color=C_TEXT_MUTED, space_after=5)
        t3.name = f"wave_{ci}_s3_cdesc"
        yc += 1.86

    set_notes(
        s3,
        "[0:45–1:08 · ~41w]\n"
        "On BLEU with 95% clustered CIs, 600M favors pivot both ways, "
        "but 3.3B flips Turkish-to-Georgian to Direct by plus 0.97 — and COMET agrees.\n"
        "Our tiny LoRA adapter beats full fine-tuning, and filtering noisy pairs boosts it to plus 0.96."
    )

    # =================================================================
    # SLIDE 4 — 3-Round Judges, Jev & Honest Calibration (1:14–1:42)
    # =================================================================
    s4 = prs.slides.add_slide(blank)
    add_header_and_footer(s4, "Auditing the judges: Gemini & Jev beat open models", 4, kicker="Finding 3 · 3-round Judge Council, Jev & honest calibration")

    # Left: Swap consistency chart (wave 1)
    pic4 = s4.shapes.add_picture(str(ch4), Inches(0.55), Inches(1.38), width=Inches(6.55))
    pic4.name = "wave_1_chart4"

    # Protocol strip under chart (wave 1)
    s4_fb = add_box(s4, 0.62, 5.95, 6.42, 0.90, C_LIGHT_CARD, border_hex="#E2E8F0", radius=0.08)
    s4_fb.name = "wave_1_s4_fbox"
    s4_fl = add_text(s4, 0.78, 6.01, 6.15, 0.24, "3-ROUND PROTOCOL (SLIDE 15) & INTER-JUDGE DIVERSITY (BONUS #4)", size=9.5, bold=True, color=C_TEXT_MUTED)
    s4_fl.name = "wave_1_s4_flbl"
    s4_ft = add_rich_text(
        s4, 0.78, 6.26, 6.15, 0.54,
        [[
            ("Blind → fresh A/B swap → reference check.", C_NAVY, True),
            (" Open judges pick position 1 ", C_TEXT_MUTED, False),
            ("55–77%", C_RED, True),
            (" (", C_TEXT_MUTED, False),
            ("κ −0.11 to 0.19", C_RED, True),
            ("). Pairwise κ is low (Gemini–Qwen ", C_TEXT_MUTED, False),
            ("0.15 / 0.25", C_AMBER, True),
            ("); ", C_TEXT_MUTED, False),
            ("Gemini's 54% bias is filtered by swap.", C_TEAL, True),
        ]],
        size=10.6,
    )
    s4_ft.name = "wave_1_s4_ftxt"

    # Right: 3 airy, super-scannable cards with inline semantic color-coding (waves 2, 3, 4)
    cards_s4 = [
        (
            "No sig. winner",
            "BLEU says Pivot; judges disagree",
            [
                [
                    ("Gemini 600M", C_NAVY, True),
                    (" D−P: ", C_TEXT_MUTED, False),
                    ("−0.07 [−0.16, +0.04]", C_TEXT, True),
                    (" (tr→ka) · ", C_TEXT_MUTED, False),
                    ("−0.07 [−0.16, +0.02]", C_TEXT, True),
                    (" (ka→tr).", C_TEXT_MUTED, False),
                ],
                [
                    ("Council: ", C_TEXT_MUTED, False),
                    ("77% review", C_AMBER, True),
                    (". 3.3B tr→ka: ", C_TEXT_MUTED, False),
                    ("62 direct", C_TEAL, True),
                    (" / ", C_TEXT_MUTED, False),
                    ("62 pivot", C_RED, True),
                    (" / 12 tie / ", C_TEXT_MUTED, False),
                    ("64 review", C_AMBER, True),
                    (".", C_TEXT_MUTED, False),
                ],
            ],
            C_NAVY,
            C_LIGHT_CARD,
        ),
        (
            "n = 40 / dir",
            "Declared change: no Georgian",
            [
                [
                    ("Back-translation (tr→ka)", C_TEXT, True),
                    (" & ", C_TEXT_MUTED, False),
                    ("ref-only (ka→tr)", C_TEXT, True),
                    (", Wikinews (", C_TEXT_MUTED, False),
                    ("consistency check", C_AMBER, True),
                    (").", C_TEXT_MUTED, False),
                ],
                [
                    ("Gemini 4-class κ: ", C_TEXT_MUTED, False),
                    ("0.25 / 0.20", C_AMBER, True),
                    (" (abstains more); decisive-only: ", C_TEXT_MUTED, False),
                    ("0.48 / 0.67", C_TEAL, True),
                    (".", C_TEXT_MUTED, False),
                ],
            ],
            C_AMBER,
            C_WARN_BG,
        ),
        (
            "Jev & Graph",
            "Bonus #3 (Jev) & Bonus #5 (Graph)",
            [
                [
                    ("Jev 1.14", C_NAVY, True),
                    (" abstains ", C_TEXT_MUTED, False),
                    ("~80%", C_AMBER, True),
                    (" when ", C_TEXT_MUTED, False),
                    ("p_max < 0.67", C_AMBER, True),
                    (" (swap κ ", C_TEXT_MUTED, False),
                    ("0.60 / 0.54", C_TEAL, True),
                    (").", C_TEXT_MUTED, False),
                ],
                [
                    ("Facts-as-a-Graph", C_NAVY, True),
                    (" (n=50): ", C_TEXT_MUTED, False),
                    ("+0.72 n.s.", C_TEXT, True),
                    (" (tr→ka), ", C_TEXT_MUTED, False),
                    ("−2.49* ΔBLEU", C_RED, True),
                    (" (ka→tr).", C_TEXT_MUTED, False),
                ],
            ],
            C_TEAL,
            C_GOOD_BG,
        ),
    ]
    yc = 1.40
    for ci, (big, subhead, desc_paras, accent, bg) in enumerate(cards_s4, start=2):
        cb = add_box(s4, 7.35, yc, 5.38, 1.70, bg, border_hex="#E2E8F0", radius=0.08)
        cb.name = f"wave_{ci}_s4_cbox"
        bar_c = s4.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(7.35), Inches(yc), Inches(0.10), Inches(1.70))
        bar_c.fill.solid()
        bar_c.fill.fore_color.rgb = rgb(accent)
        bar_c.line.fill.background()
        bar_c.name = f"wave_{ci}_s4_cbar"

        t1 = add_text(s4, 7.58, yc + 0.12, 2.65, 0.45, big, size=21.5, bold=True, color=accent, font=FONT_HEAD)
        t1.name = f"wave_{ci}_s4_cbig"
        t2 = add_text(s4, 10.05, yc + 0.19, 2.55, 0.35, subhead, size=11.0, bold=True, color=C_TEXT, align=PP_ALIGN.RIGHT)
        t2.name = f"wave_{ci}_s4_csub"
        t3 = add_rich_text(s4, 7.58, yc + 0.68, 5.06, 0.92, desc_paras, size=11.1, default_color=C_TEXT_MUTED, space_after=5)
        t3.name = f"wave_{ci}_s4_cdesc"
        yc += 1.86

    set_notes(
        s4,
        "[1:08–1:32 · ~44w]\n"
        "With three-round judges, open models fail the swap test because they mostly pick position one. "
        "Gemini and Jev stay consistent, and neither finds a significant 600M winner.\n"
        "Since I read no Georgian, calibration is a declared change — low overall, solid when both decide."
    )

    # =================================================================
    # SLIDE 5 — Takeaways, Disclosed Caveats & All Bonuses (1:42–1:56)
    # =================================================================
    s5 = prs.slides.add_slide(blank)
    set_bg(s5, C_DARK)
    strip5 = s5.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.14), Inches(7.5))
    strip5.fill.solid()
    strip5.fill.fore_color.rgb = rgb(C_RED)
    strip5.line.fill.background()

    add_text(s5, 0.7, 0.40, 8.0, 0.30, "TAKEAWAYS & TRANSPARENCY", size=11, bold=True, color=C_TEAL_LT)
    add_rich_text(
        s5, 0.7, 0.74, 11.8, 0.78,
        [[
            ("Read the ", "#FFFFFF", True),
            ("output", C_TEAL_LT, True),
            (", not just the ", "#FFFFFF", True),
            ("script", C_RED_LT, True),
        ]],
        size=38, default_color="#FFFFFF", default_bold=True, font=FONT_HEAD,
    )

    takeaways = [
        (
            "1", C_RED, "Verify the language, not the Unicode block",
            [[
                ("NLLB's ", C_TEXT_SUB, False),
                ("English pivot", C_RED_LT, True),
                (" hides ", C_TEXT_SUB, False),
                ("Bulgarian behind Georgian letters", C_RED_LT, True),
                (" — passing script checks and surviving an ", C_TEXT_SUB, False),
                ("archaic-token ban", C_AMBER_LT, True),
                (".", C_TEXT_SUB, False),
            ]],
        ),
        (
            "2", C_TEAL, "Route choice depends on scale, direction & clean data",
            [[
                ("tr→ka flips from ", C_TEXT_SUB, False),
                ("Pivot (600M)", C_RED_LT, True),
                (" to ", C_TEXT_SUB, False),
                ("Direct (3.3B)", C_TEAL_LT, True),
                ("; ", C_TEXT_SUB, False),
                ("0.38%-weight LoRA", C_TEAL_LT, True),
                (" beats full fine-tuning.", C_TEXT_SUB, False),
            ]],
        ),
        (
            "3", C_AMBER, "BLEU is the floor — audit the judges too",
            [[
                ("Open judges collapse", C_RED_LT, True),
                (" on swap consistency; ", C_TEXT_SUB, False),
                ("Gemini & Jev", C_TEAL_LT, True),
                (" see ", C_TEXT_SUB, False),
                ("no significant 600M winner", C_AMBER_LT, True),
                (" where BLEU does.", C_TEXT_SUB, False),
            ]],
        ),
    ]
    yt = 1.78
    for wi, (num, col, head, body_paras) in enumerate(takeaways, start=1):
        ov = s5.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.7), Inches(yt + 0.08), Inches(0.60), Inches(0.60))
        ov.name = f"wave_{wi}_s5_ov"
        ov.fill.solid()
        ov.fill.fore_color.rgb = rgb(col)
        ov.line.fill.background()
        tf = ov.text_frame
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = num
        r.font.name = FONT_BODY
        r.font.size = Pt(18)
        r.font.bold = True
        r.font.color.rgb = rgb("#FFFFFF")

        th = add_text(s5, 1.48, yt, 6.75, 0.34, head, size=16.5, bold=True, color="#FFFFFF")
        th.name = f"wave_{wi}_s5_head"
        tb = add_rich_text(s5, 1.48, yt + 0.36, 6.75, 0.62, body_paras, size=12.5, default_color=C_TEXT_SUB)
        tb.name = f"wave_{wi}_s5_body"
        yt += 1.12

    # Honest Caveats box (bottom-left)
    add_box(s5, 0.7, 5.20, 7.55, 1.30, C_DARK_CARD, border_hex=C_DARK_BORDER, radius=0.08)
    add_text(s5, 0.9, 5.28, 7.2, 0.26, "DISCLOSED LIMITATIONS (FULL AUDIT IN REPO)", size=9.8, bold=True, color=C_AMBER_LT)
    add_rich_text(
        s5, 0.9, 5.56, 7.26, 0.88,
        [
            [
                ("• ", C_AMBER_LT, True),
                ("Non-bilingual calibration", "#FFFFFF", True),
                (" (author reads Turkish, no Georgian) on 40 Wikinews items; ", C_TEXT_LIGHT, False),
                ("shared A/B key", C_AMBER_LT, True),
                (" was opened for tr→ka import before ka→tr labeling (disclosed).", C_TEXT_LIGHT, False),
            ],
            [
                ("• ", C_AMBER_LT, True),
                ("16 subtitle scenes", "#FFFFFF", True),
                (" AI-authored & native-verified natural; ", C_TEXT_LIGHT, False),
                ("exploratory ablations", C_AMBER_LT, True),
                (" separated from pre-planned 600M baseline.", C_TEXT_LIGHT, False),
            ],
        ],
        size=10.3, default_color=C_TEXT_LIGHT, space_after=4,
    )

    # Right column: Official Bonus Tracks (exact official #1-#8 numbering, accurate 3-vendor count!)
    add_box(s5, 8.60, 1.76, 4.12, 4.74, C_DARK_CARD, border_hex=C_DARK_BORDER, radius=0.08)
    add_text(s5, 8.85, 1.90, 3.65, 0.30, "7 OF 8 OFFICIAL BONUSES IN REPO", size=10.8, bold=True, color=C_TEAL_LT)
    bonuses = [
        ("#1", " Both directions", "tr→ka & ka→tr + pivots"),
        ("#2", " FARABI LoRA + FT", "600M, 3.3B & filtered"),
        ("#3", " Jev as judge", "jev-1.14.0 calibrated"),
        ("#4", " Judge council + κ", "4 judges · 3 vendors"),
        ("#5", " Facts as a graph", "Qwen3-32B, 50 items"),
        ("#6", " Subtitle reveals", "16 scenes, fact-checked"),
        ("#8", " Cross-group test", "runnable, self-tested"),
    ]
    yb = 2.30
    for tag_b, title_b, detail_b in bonuses:
        add_box(s5, 8.82, yb, 3.68, 0.50, "#1A2233", border_hex="#334155", radius=0.14)
        add_rich_text(
            s5, 8.96, yb + 0.08, 2.02, 0.34,
            [[(tag_b, C_TEAL_LT, True), (title_b, "#FFFFFF", True)]],
            size=10.8, valign=MSO_ANCHOR.MIDDLE,
        )
        add_text(s5, 10.95, yb + 0.08, 1.45, 0.34, detail_b, size=9.8, color="#CBD5E1", align=PP_ALIGN.RIGHT, valign=MSO_ANCHOR.MIDDLE)
        yb += 0.58

    # Sleek dark-theme GitHub link badge (teal outline, no glaring white/blue!)
    add_text(s5, 0.7, 6.72, 4.45, 0.36, "Public repo (all runs, CIs, error tables & tests):", size=12.5, color=C_TEXT_SUB, valign=MSO_ANCHOR.MIDDLE)
    add_box(s5, 5.15, 6.68, 3.45, 0.42, "#1A2930", border_hex="#5EEAD4", radius=0.18, border_pt=1.2)
    add_text(s5, 5.20, 6.71, 3.35, 0.36, "github.com/Efeblk/mt-project4", size=12.5, bold=True, color="#5EEAD4", align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    set_notes(
        s5,
        "[1:32–1:46 · ~26w]\n"
        "Three lessons: check the output language, not just the script; "
        "route choice depends on scale; and audit your judges. Everything is public on GitHub. Thank you."
    )

    prs.save(str(OUT_PPTX))
    print(f"Saved {OUT_PPTX} ({OUT_PPTX.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build()

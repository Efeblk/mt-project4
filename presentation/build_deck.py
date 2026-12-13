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


def add_header_and_footer(slide, title: str, slide_num: int, kicker: str = "") -> None:
    set_bg(slide, C_LIGHT)
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = rgb(C_DARK)
    bar.line.fill.background()

    if kicker:
        add_text(slide, 0.6, 0.22, 11.0, 0.28, kicker.upper(), size=10.5, bold=True, color=C_TEAL)
        add_text(slide, 0.6, 0.48, 12.1, 0.65, title, size=27.5, bold=True, color=C_TEXT, font=FONT_HEAD)
    else:
        add_text(slide, 0.6, 0.30, 12.1, 0.72, title, size=30, bold=True, color=C_TEXT, font=FONT_HEAD)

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
    add_text(
        s1, 0.7, 0.86, 11.8, 1.50,
        "Turkish ↔ Georgian:\ndirect, or through English?",
        size=44, bold=True, color="#FFFFFF", font=FONT_HEAD,
    )

    # Slide 19 "Who needs it & What counts as success" box
    add_box(s1, 0.7, 2.48, 6.1, 1.15, C_DARK_CARD, border_hex=C_DARK_BORDER, radius=0.10)
    add_text(s1, 0.9, 2.57, 5.7, 0.26, "WHO NEEDS IT & SUCCESS CRITERION (SLIDE 19)", size=10, bold=True, color="#5EEAD4")
    add_text(
        s1, 0.9, 2.84, 5.7, 0.74,
        "Artvin/Trabzon–Batumi border trade, medical tourism & community subtitles (tur_Latn ↔ kat_Geor).\n"
        "Success: preserve roles, formality & reveals; flag ambiguous fragments for context.",
        size=12.0, color=C_TEXT_LIGHT,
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

    # Right scarcity chart
    s1.shapes.add_picture(str(ch1), Inches(7.2), Inches(2.48), width=Inches(5.55))
    add_text(
        s1, 7.25, 5.62, 5.4, 0.40,
        "tr–ka has ~202× fewer raw OPUS pairs than tr–en (1.37M vs 276.5M)",
        size=12, italic=True, color=C_TEXT_SUB, align=PP_ALIGN.CENTER,
    )

    # Concise bottom setup bar (large & readable from back row)
    add_box(s1, 0.7, 6.42, 11.95, 0.62, C_DARK_CARD, border_hex=C_DARK_BORDER, radius=0.14)
    add_text(
        s1, 0.9, 6.53, 11.55, 0.38,
        "NLLB-600M official baseline (+ 3.3B, LoRA, MADLAD-3B)  ·  FLORES-200 devtest 1,012 × 2 dirs  ·  beam 4  ·  frozen first",
        size=13, bold=True, color=C_TEXT_LIGHT, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
    )

    set_notes(
        s1,
        "[0:00–0:20 · ~41w]\n"
        "Turkey and Georgia are neighbours, but OPUS has only 1.4 million raw Turkish–Georgian pairs — two hundred times fewer than Turkish–English.\n"
        "So should NLLB translate directly with forced target tags, or pivot through English? We froze 1,012 FLORES sentences per direction at beam 4."
    )

    # =================================================================
    # SLIDE 2 — Main Discovery: Bulgarian in Georgian Letters (0:20–0:50)
    # =================================================================
    s2 = prs.slides.add_slide(blank)
    add_header_and_footer(s2, "The English pivot hides Bulgarian behind Georgian letters", 2, kicker="Finding 1 · Output-language audit (Slide 18) & Subtitles")

    # Left: 4-step forensic trace — compact steps 1-2, larger hero steps 3-4!
    add_box(s2, 0.6, 1.38, 6.1, 0.88, C_LIGHT_CARD, border_hex="#E2E8F0", radius=0.08)
    add_text(s2, 0.8, 1.45, 5.7, 0.25, "1  TURKISH SOURCE (flores_test_0006)", size=10.0, bold=True, color=C_TEXT_MUTED)
    add_text(s2, 0.8, 1.72, 5.7, 0.44, "WiFi ile çalışan bir kapı zili yaptığını söyledi.", size=14.0, color=C_TEXT)

    add_box(s2, 0.6, 2.38, 6.1, 0.88, C_LIGHT_CARD, border_hex="#E2E8F0", radius=0.08)
    add_text(s2, 0.8, 2.45, 5.7, 0.25, "2  PASS 1 → ENGLISH (CORRECT)", size=10.0, bold=True, color=C_TEXT_MUTED)
    add_text(s2, 0.8, 2.72, 5.7, 0.44, "He said he made a doorbell that worked with WiFi.", size=14.0, color=C_TEXT)

    # Step 3 hero card (larger Georgian font + archaic tell callout)
    add_box(s2, 0.6, 3.38, 6.1, 1.45, C_BAD_BG, border_hex=C_BAD_BORDER, radius=0.08)
    add_text(s2, 0.8, 3.47, 5.7, 0.26, "3  PASS 2 → “GEORGIAN” (NLLB-600M PIVOT)  ·  DIRECT WRITES REAL GEORGIAN", size=10.0, bold=True, color=C_RED)
    tb_geo = s2.shapes.add_textbox(Inches(0.8), Inches(3.78), Inches(5.7), Inches(0.65))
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
    add_text(
        s2, 0.8, 4.46, 5.7, 0.30,
        "Red ჱ ჲ = archaic letters modern Georgian dropped (script-ratio check still passes!).",
        size=10.5, italic=True, color=C_RED,
    )

    # Step 4 decode card
    add_box(s2, 0.6, 4.96, 6.1, 1.05, C_BAD_BG, border_hex=C_BAD_BORDER, radius=0.08)
    add_text(s2, 0.8, 5.04, 5.7, 0.25, "4  READ BACK BY ALPHABET POSITION → BULGARIAN FRAGMENTS", size=10.0, bold=True, color=C_RED)
    add_text(
        s2, 0.8, 5.32, 5.7, 0.62,
        "каза, че направи … с Wi-Fi\nBulgarian: “said that he made … with Wi-Fi”",
        size=13.5, bold=True, color=C_TEXT,
    )

    # Compact Subtitle proof strip moved here from Slide 4 (right where it belongs!)
    add_box(s2, 0.6, 6.14, 6.1, 0.72, C_GOOD_BG, border_hex="#99F6E4", radius=0.08)
    add_text(
        s2, 0.8, 6.22, 5.7, 0.56,
        "Subtitle slice (16 AI scenes, verified natural): 600M Direct keeps key fact 12 vs 5 (Gemini, p = 0.016; Jev n.s.) — driven by 8/16 archaic pivot failures vs 0/16 Direct.",
        size=11.0, bold=True, color=C_TEXT,
    )

    # Right: Consistent decoded-Bulgarian chart + sharp takeaway box
    s2.shapes.add_picture(str(ch2), Inches(6.95), Inches(1.36), width=Inches(5.80))

    add_box(s2, 7.0, 5.20, 5.73, 1.66, C_LIGHT_CARD, border_hex="#E2E8F0", radius=0.08)
    tb2 = s2.shapes.add_textbox(Inches(7.18), Inches(5.28), Inches(5.40), Inches(1.50))
    tf2 = tb2.text_frame
    tf2.word_wrap = True
    bullets = [
        ("Script-ratio checks pass it: ", "Only reading the output catches it. Banning archaic tokens drops archaic flags 39→0, yet 22 outputs still decode as Bulgarian (vs 35 control)."),
        ("Bug lives in en→ka: ", "Even human FLORES English triggers 27 decoded Bulgarian outputs (34 archaic). Direct & Russian pivot stay at 0."),
    ]
    for idx, (lead, body) in enumerate(bullets):
        p = tf2.paragraphs[0] if idx == 0 else tf2.add_paragraph()
        p.space_after = Pt(6)
        r1 = p.add_run()
        r1.text = "• " + lead
        r1.font.name = FONT_BODY
        r1.font.size = Pt(12.0)
        r1.font.bold = True
        r1.font.color.rgb = rgb(C_RED if idx == 0 else C_TEXT)
        r2 = p.add_run()
        r2.text = body
        r2.font.name = FONT_BODY
        r2.font.size = Pt(12.0)
        r2.font.color.rgb = rgb(C_TEXT_MUTED)

    set_notes(
        s2,
        "[0:20–0:48 · ~58w]\n"
        "Look at this output. The Georgian-script ratio passes, yet it is Bulgarian — Cyrillic letters swapped to Georgian by alphabet position. "
        "Two archaic letters give it away.\n"
        "Only the English pivot does this: 7 at 600M, 36 at 3.3B, and half our subtitles — zero on Direct. "
        "Human English triggers it too, and banning archaic tokens leaves 22 Bulgarian outputs."
    )

    # =================================================================
    # SLIDE 3 — Scale Flip, Directionality & FARABI LoRA (0:50–1:14)
    # =================================================================
    s3 = prs.slides.add_slide(blank)
    add_header_and_footer(s3, "Route winner flips with scale; LoRA beats full fine-tuning", 3, kicker="Finding 2 · SacreBLEU (flores200), COMET & Bonus #2 adaptation")

    # Left: BLEU-gap chart (bars colored consistently by model!)
    s3.shapes.add_picture(str(ch3), Inches(0.55), Inches(1.38), width=Inches(6.55))

    # Official 600M floor + MADLAD failure strip
    add_box(s3, 0.62, 5.95, 6.42, 0.90, C_LIGHT_CARD, border_hex="#E2E8F0", radius=0.08)
    add_text(s3, 0.78, 6.01, 6.15, 0.24, "600M FLOOR (DIRECT / PIVOT) & EXPLORATORY BACKBONE CHECK", size=9.5, bold=True, color=C_TEXT_MUTED)
    add_text(
        s3, 0.78, 6.26, 6.15, 0.54,
        "tr→ka: 24.57 / 25.92 BLEU (chrF++ 40.6 / 41.7) · ka→tr: 18.69 / 19.84 (40.0 / 40.8)\n"
        "3.3B tr→ka COMET: 0.839 vs 0.799 (+0.040*). MADLAD-3B collapses (4.3 / 2.9 BLEU; 673 BG).",
        size=10.8, color=C_TEXT,
    )

    # Right: 3 clean, uncluttered single-idea cards (max ~22 words each!)
    cards_s3 = [
        (
            "+2.32 swing",
            "tr→ka flips across checkpoints",
            "600M favors Pivot (−1.35*); 3.3B flips to Direct (+0.97*), swing = +0.97 − (−1.35) [+1.44, +3.24]*. ka→tr favors Pivot at both sizes (stable across beams 1, 4, 8 at 600M).",
            C_TEAL,
            C_GOOD_BG,
        ),
        (
            "+0.58* BLEU",
            "Bonus #2: FARABI LoRA > Full FT",
            "Official 600M LoRA (0.38% weights) beats full fine-tuning (−0.46* / −0.71* vs LoRA; ka→en fell 0.98 BLEU). Exploratory script-filter (47% noisy pairs dropped) lifts LoRA to +0.96* (+0.38* vs orig.).",
            C_NAVY,
            C_LIGHT_CARD,
        ),
        (
            "+1.34* BLEU",
            "3.3B LoRA closes ka→tr gap",
            "Same LoRA recipe on frozen 3.3B gains +1.34* BLEU on ka→tr, reaching no significant difference from Pivot (24.84 vs 24.86; A100 LoRA vs L4 baseline).",
            C_TEAL,
            C_LIGHT_CARD,
        ),
    ]
    yc = 1.40
    for big, subhead, desc, accent, bg in cards_s3:
        add_box(s3, 7.35, yc, 5.38, 1.70, bg, border_hex="#E2E8F0", radius=0.08)
        bar_c = s3.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(7.35), Inches(yc), Inches(0.10), Inches(1.70))
        bar_c.fill.solid()
        bar_c.fill.fore_color.rgb = rgb(accent)
        bar_c.line.fill.background()

        add_text(s3, 7.58, yc + 0.08, 2.35, 0.45, big, size=22, bold=True, color=accent, font=FONT_HEAD)
        add_text(s3, 9.85, yc + 0.15, 2.75, 0.35, subhead, size=11.0, bold=True, color=C_TEXT, align=PP_ALIGN.RIGHT)
        add_text(s3, 7.58, yc + 0.56, 5.02, 1.08, desc, size=11.2, color=C_TEXT_MUTED)
        yc += 1.86

    set_notes(
        s3,
        "[0:50–1:14 · ~49w]\n"
        "On corpus BLEU with ten thousand clustered bootstrap resamples, the winner depends on model and direction. "
        "At 600M, pivot wins both ways. At 3.3B, Turkish-to-Georgian flips — direct wins by plus 0.97, a 2.32-point swing, and COMET agrees.\n"
        "For Bonus 2, our tiny LoRA adapter beats full fine-tuning, especially after removing noisy training pairs."
    )

    # =================================================================
    # SLIDE 4 — 3-Round Judges, Jev & Honest Calibration (1:14–1:42)
    # =================================================================
    s4 = prs.slides.add_slide(blank)
    add_header_and_footer(s4, "Auditing the judges: Gemini & Jev beat open models", 4, kicker="Finding 3 · 3-round Judge Council, Jev & honest calibration")

    # Left: Swap consistency chart (no arbitrary 0.60 cutoff!)
    s4.shapes.add_picture(str(ch4), Inches(0.55), Inches(1.38), width=Inches(6.55))

    # Protocol strip under chart
    add_box(s4, 0.62, 5.95, 6.42, 0.90, C_LIGHT_CARD, border_hex="#E2E8F0", radius=0.08)
    add_text(s4, 0.78, 6.01, 6.15, 0.24, "3-ROUND PROTOCOL (SLIDE 15) & INTER-JUDGE DIVERSITY (BONUS #4)", size=9.5, bold=True, color=C_TEXT_MUTED)
    add_text(
        s4, 0.78, 6.26, 6.15, 0.54,
        "Blind → fresh A/B swap → reference check. Open judges pick position 1 55–77% of the time (κ −0.11 to 0.19). Pairwise κ is low (Gemini–Qwen 0.15 / 0.25); Gemini's 54% bias is filtered by swap.",
        size=10.6, color=C_TEXT,
    )

    # Right: 3 clean single-idea cards (Subtitles moved to Slide 2!)
    cards_s4 = [
        (
            "No sig. winner",
            "BLEU says Pivot; judges disagree",
            "Gemini 600M net D−P: −0.07 [−0.16, +0.04] (tr→ka) & −0.07 [−0.16, +0.02] (ka→tr). Council sends 77% to review. At 3.3B tr→ka, Gemini votes 62 direct / 62 pivot / 12 tie / 64 review.",
            C_NAVY,
            C_LIGHT_CARD,
        ),
        (
            "n = 40 / dir",
            "Declared change: no Georgian reader",
            "Author labels: back-translation (tr→ka) & ref-only (ka→tr), Wikinews. Gemini 4-class κ: 0.25 [0.09, 0.40] / 0.20 [0.08, 0.34] (abstains more); decisive-only: 0.48 / 0.67 (n=23 / 17). Consistency check only.",
            C_AMBER,
            C_WARN_BG,
        ),
        (
            "Jev & Graph",
            "Bonus #3 (Jev) & Bonus #5 (Fact Graph)",
            "Jev 1.14 abstains ~80% when p_max < 0.67 (swap κ 0.60 / 0.54; stays off council).\nFacts-as-a-Graph (Qwen3-32B, n=50): +0.72 n.s. (tr→ka), −2.49* ΔBLEU (ka→tr) vs plain Qwen.",
            C_TEAL,
            C_GOOD_BG,
        ),
    ]
    yc = 1.40
    for big, subhead, desc, accent, bg in cards_s4:
        add_box(s4, 7.35, yc, 5.38, 1.70, bg, border_hex="#E2E8F0", radius=0.08)
        bar_c = s4.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(7.35), Inches(yc), Inches(0.10), Inches(1.70))
        bar_c.fill.solid()
        bar_c.fill.fore_color.rgb = rgb(accent)
        bar_c.line.fill.background()

        add_text(s4, 7.58, yc + 0.08, 2.35, 0.45, big, size=22, bold=True, color=accent, font=FONT_HEAD)
        add_text(s4, 9.80, yc + 0.15, 2.80, 0.35, subhead, size=10.8, bold=True, color=C_TEXT, align=PP_ALIGN.RIGHT)
        add_text(s4, 7.58, yc + 0.56, 5.02, 1.08, desc, size=11.0, color=C_TEXT_MUTED)
        yc += 1.86

    set_notes(
        s4,
        "[1:12–1:38 · ~52w]\n"
        "BLEU is only the floor, so we ran three-round judges. Open models failed the swap test by mostly picking position one. "
        "Gemini and Jev stay consistent; Jev abstains 80 percent, and no judge finds a significant 600M winner.\n"
        "I read no Georgian, so calibration is a declared change: low overall, good when both decide."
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

    add_text(s5, 0.7, 0.40, 8.0, 0.30, "TAKEAWAYS & TRANSPARENCY", size=11, bold=True, color="#5EEAD4")
    add_text(s5, 0.7, 0.74, 11.8, 0.78, "Read the output, not just the script", size=38, bold=True, color="#FFFFFF", font=FONT_HEAD)

    takeaways = [
        ("1", C_RED, "Verify the language, not the Unicode block", "NLLB's English pivot hides Bulgarian behind Georgian letters — passing script checks and surviving an archaic-token ban."),
        ("2", C_TEAL, "Route choice depends on scale, direction & clean data", "tr→ka flips from Pivot (600M) to Direct (3.3B); 0.38%-weight LoRA beats full fine-tuning."),
        ("3", C_AMBER, "BLEU is the floor — audit the judges too", "Open judges collapse on swap consistency; Gemini & Jev see no significant 600M winner where BLEU does."),
    ]
    yt = 1.78
    for num, col, head, body in takeaways:
        ov = s5.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.7), Inches(yt + 0.08), Inches(0.60), Inches(0.60))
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

        add_text(s5, 1.48, yt, 6.75, 0.34, head, size=16.5, bold=True, color="#FFFFFF")
        add_text(s5, 1.48, yt + 0.36, 6.75, 0.62, body, size=12.5, color=C_TEXT_SUB)
        yt += 1.12

    # Honest Caveats box (bottom-left)
    add_box(s5, 0.7, 5.20, 7.55, 1.30, C_DARK_CARD, border_hex=C_DARK_BORDER, radius=0.08)
    add_text(s5, 0.9, 5.28, 7.2, 0.26, "DISCLOSED LIMITATIONS (FULL AUDIT IN REPO)", size=9.8, bold=True, color="#FCD34D")
    add_text(
        s5, 0.9, 5.56, 7.2, 0.88,
        "• Non-bilingual calibration (author reads Turkish, no Georgian) on 40 Wikinews items; shared A/B key was opened for tr→ka import before ka→tr labeling (disclosed).\n"
        "• 16 subtitle scenes AI-authored & native-verified natural; exploratory ablations separated from pre-planned 600M baseline.",
        size=10.6, color=C_TEXT_LIGHT,
    )

    # Right column: Official Bonus Tracks (exact official #1-#8 numbering, accurate 3-vendor count!)
    add_box(s5, 8.60, 1.76, 4.12, 4.74, C_DARK_CARD, border_hex=C_DARK_BORDER, radius=0.08)
    add_text(s5, 8.85, 1.90, 3.65, 0.30, "7 OF 8 OFFICIAL BONUSES IN REPO", size=10.8, bold=True, color="#5EEAD4")
    bonuses = [
        ("#1 Both directions", "tr→ka & ka→tr + pivots"),
        ("#2 FARABI LoRA + FT", "600M, 3.3B & filtered"),
        ("#3 Jev as judge", "jev-1.14.0 calibrated"),
        ("#4 Judge council + κ", "4 judges · 3 vendors"),
        ("#5 Facts as a graph", "Qwen3-32B, 50 items"),
        ("#6 Subtitle reveals", "16 scenes, fact-checked"),
        ("#8 Cross-group test", "runnable, self-tested"),
    ]
    yb = 2.30
    for title_b, detail_b in bonuses:
        add_box(s5, 8.82, yb, 3.68, 0.50, "#1A2233", border_hex="#334155", radius=0.14)
        add_text(s5, 8.96, yb + 0.08, 1.95, 0.34, title_b, size=10.8, bold=True, color="#FFFFFF", valign=MSO_ANCHOR.MIDDLE)
        add_text(s5, 10.90, yb + 0.08, 1.50, 0.34, detail_b, size=9.8, color=C_TEXT_SUB, align=PP_ALIGN.RIGHT, valign=MSO_ANCHOR.MIDDLE)
        yb += 0.58

    # Sleek dark-theme GitHub link badge (teal outline, no glaring white/blue!)
    add_text(s5, 0.7, 6.72, 4.45, 0.36, "Public repo (all runs, CIs, error tables & tests):", size=12.5, color=C_TEXT_SUB, valign=MSO_ANCHOR.MIDDLE)
    add_box(s5, 5.15, 6.68, 3.45, 0.42, "#1A2930", border_hex="#5EEAD4", radius=0.18, border_pt=1.2)
    add_text(s5, 5.20, 6.71, 3.35, 0.36, "github.com/Efeblk/mt-project4", size=12.5, bold=True, color="#5EEAD4", align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    set_notes(
        s5,
        "[1:42–1:56 · ~31w]\n"
        "Three lessons: check the actual output language, not just the script; "
        "route choice depends on scale and direction; and audit your judges while disclosing caveats. "
        "All seven bonuses and error tables are public on GitHub. Thank you."
    )

    prs.save(str(OUT_PPTX))
    print(f"Saved {OUT_PPTX} ({OUT_PPTX.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build()

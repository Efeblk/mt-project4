"""Build presentation/stray_p4_tr_ka.pptx (5 slides, 2-minute talk, high technical depth).

Every number is verified directly against docs/results.md and docs/error_analysis.md (2026-12-13).
Uses matplotlib (300 DPI) for exact CI error bars and locale-independent decimal points, and
python-pptx for crisp 16:9 layout + timed 2-minute speaker notes.
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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

# Palette (Stray TR-KA editorial theme)
C_DARK = "#161B26"
C_DARK_CARD = "#222A3A"
C_DARK_BORDER = "#334155"
C_LIGHT = "#FFFFFF"
C_LIGHT_CARD = "#F1F5F9"
C_BAD_BG = "#FDF0F2"
C_BAD_BORDER = "#F3C6CE"
C_GOOD_BG = "#ECF7F8"
C_TEXT = "#111827"
C_TEXT_MUTED = "#475569"
C_TEXT_LIGHT = "#E2E8F0"
C_TEXT_SUB = "#94A3B8"
C_RED = "#C8102E"      # English pivot / failure
C_TEAL = "#0F766E"     # Direct / positive
C_AMBER = "#D97706"    # Subtle hidden failure / highlight
C_SLATE = "#64748B"    # Baseline / neutral
C_NAVY = "#1E293B"     # 3.3B / primary model

FONT_HEAD = "Georgia"
FONT_BODY = "Calibri"
FONT_GEO = "Sylfaen"


def rgb(hex_str: str) -> RGBColor:
    h = hex_str.lstrip("#")
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


# =====================================================================
# 1. CHART GENERATORS (300 DPI, exact dot decimals, real 95% CI bars)
# =====================================================================
plt.rcParams["font.sans-serif"] = ["Calibri", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def make_chart_scarcity() -> Path:
    """Slide 1: OPUS parallel sentence scarcity (dark background)."""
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

    for bar, v, c in zip(bars, vals, colors):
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
        "OPUS parallel sentences (millions)",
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
    """Slide 2: Hidden Bulgarian-in-Georgian outputs across routes & ablations (N=1,012)."""
    path = CHART_DIR / "chart_pseudo_georgian.png"
    fig, ax = plt.subplots(figsize=(5.6, 3.65), dpi=300)
    fig.patch.set_facecolor(C_LIGHT)
    ax.set_facecolor(C_LIGHT)

    labels = [
        "600M Direct",
        "600M English Pivot",
        "3.3B Direct",
        "3.3B English Pivot",
        "3.3B Human English (Oracle)",
        "3.3B Ban Archaic Tokens*",
        "3.3B Russian Pivot",
    ]
    # Primary reported audit counts (archaic tells; for ban row: decoded-as-Bulgarian count!)
    vals = [0, 7, 0, 39, 34, 22, 0]
    colors = [C_TEAL, C_RED, C_TEAL, C_RED, "#E11D48", C_AMBER, C_SLATE]

    y = np.arange(len(labels))
    bars = ax.barh(y, vals, height=0.58, color=colors, edgecolor="none")
    ax.invert_yaxis()
    ax.set_yticks(y)
    ax.set_yticklabels(labels, color=C_TEXT, fontsize=10.2, fontweight="bold")
    ax.set_xlim(0, 65)
    ax.set_xticks([])
    for spine in ["top", "right", "bottom"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.tick_params(axis="y", length=0, pad=7)

    annotations = [
        "0",
        "7  (8/16 subtitles)",
        "0",
        "39  (6/16 subtitles)",
        "34  (bug in en→ka)",
        "22  (0 archaic, still BG!)",
        "0",
    ]
    for bar, v, ann, c in zip(bars, vals, annotations, colors):
        ax.text(
            v + 0.9,
            bar.get_y() + bar.get_height() / 2,
            ann,
            va="center",
            ha="left",
            color=C_TEXT if v > 0 else C_TEAL,
            fontsize=9.8,
            fontweight="bold" if v > 0 else "bold",
        )

    ax.set_title(
        "Hidden Bulgarian outputs on tr→ka (of 1,012 FLORES)",
        color=C_TEXT,
        fontsize=11.5,
        fontweight="bold",
        loc="left",
        pad=8,
    )
    fig.tight_layout(pad=0.5)
    fig.savefig(path, dpi=300, facecolor=C_LIGHT)
    plt.close(fig)
    return path


def make_chart_scale_flip() -> Path:
    """Slide 3: Direct - Pivot BLEU gap at 600M vs 3.3B with REAL 95% clustered bootstrap CIs."""
    path = CHART_DIR / "chart_scale_flip.png"
    fig, ax = plt.subplots(figsize=(6.1, 4.15), dpi=300)
    fig.patch.set_facecolor(C_LIGHT)
    ax.set_facecolor(C_LIGHT)

    dirs = ["tr → ka\n(into Georgian)", "ka → tr\n(into Turkish)"]
    x = np.arange(len(dirs))
    w = 0.31

    # Exact values and 95% CIs from docs/results.md §1
    v600 = np.array([-1.35, -1.15])
    lo600 = np.array([-1.95, -1.76])
    hi600 = np.array([-0.76, -0.53])
    err600 = np.vstack([v600 - lo600, hi600 - v600])

    v33 = np.array([+0.97, -1.36])
    lo33 = np.array([+0.21, -2.09])
    hi33 = np.array([+1.75, -0.64])
    err33 = np.vstack([v33 - lo33, hi33 - v33])

    b1 = ax.bar(
        x - w / 2,
        v600,
        width=w,
        color="#94A3B8",
        label="NLLB-600M (official baseline)",
        zorder=3,
    )
    b2 = ax.bar(
        x + w / 2,
        v33,
        width=w,
        color=[C_TEAL, C_RED],
        label="NLLB-3.3B (scale-up)",
        zorder=3,
    )

    ax.errorbar(
        x - w / 2, v600, yerr=err600, fmt="none", ecolor="#334155", elinewidth=1.6, capsize=4.5, zorder=4
    )
    ax.errorbar(
        x + w / 2, v33, yerr=err33, fmt="none", ecolor="#0F172A", elinewidth=1.6, capsize=4.5, zorder=4
    )

    ax.axhline(0, color="#1E293B", linewidth=1.2, zorder=2)
    ax.grid(axis="y", color="#E2E8F0", linewidth=0.8, zorder=0)
    ax.set_ylim(-2.85, 2.45)
    ax.set_xticks(x)
    ax.set_xticklabels(dirs, color=C_TEXT, fontsize=11, fontweight="bold")
    ax.set_ylabel("Δ BLEU (Direct − Pivot)", color=C_TEXT_MUTED, fontsize=10.5, fontweight="bold")
    ax.tick_params(axis="y", colors=C_TEXT_MUTED, labelsize=9.5)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")

    # Data labels placed cleanly outside error bars
    for i, (val, lo, hi) in enumerate(zip(v600, lo600, hi600)):
        ax.text(
            x[i] - w / 2,
            lo - 0.14,
            f"{val:+.2f}*",
            ha="center",
            va="top",
            fontsize=10.5,
            fontweight="bold",
            color="#334155",
        )
    for i, (val, lo, hi) in enumerate(zip(v33, lo33, hi33)):
        ypos = hi + 0.11 if val > 0 else lo - 0.14
        va = "bottom" if val > 0 else "top"
        ax.text(
            x[i] + w / 2,
            ypos,
            f"{val:+.2f}*",
            ha="center",
            va=va,
            fontsize=10.5,
            fontweight="bold",
            color=C_TEAL if val > 0 else C_RED,
        )

    # Region labels cleanly placed in open left whitespace (Calibri-safe arrows)
    ax.text(-0.46, 2.28, "↑ Direct wins", ha="left", va="top", fontsize=9.5, fontweight="bold", color=C_TEAL)
    ax.text(-0.46, -2.68, "↓ Pivot wins", ha="left", va="bottom", fontsize=9.5, fontweight="bold", color=C_RED)

    # Custom legend so colors are unambiguous
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor="#94A3B8", label="NLLB-600M"),
        Patch(facecolor=C_TEAL, label="NLLB-3.3B (Direct wins)"),
        Patch(facecolor=C_RED, label="NLLB-3.3B (Pivot wins)"),
    ]
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.0, 0.98), frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.8)

    ax.set_title(
        "BLEU gap (Direct − Pivot) with 95% article-clustered CIs",
        color=C_TEXT,
        fontsize=11.5,
        fontweight="bold",
        loc="left",
        pad=10,
    )
    fig.tight_layout(pad=0.5)
    fig.savefig(path, dpi=300, facecolor=C_LIGHT)
    plt.close(fig)
    return path


def make_chart_judge_swap() -> Path:
    """Slide 4: Swap consistency Cohen's kappa across all 5 judges (N=200/dir)."""
    path = CHART_DIR / "chart_judge_swap.png"
    fig, ax = plt.subplots(figsize=(6.1, 4.1), dpi=300)
    fig.patch.set_facecolor(C_LIGHT)
    ax.set_facecolor(C_LIGHT)

    judges = ["Gemini 3.8\nFlash", "Jev 1.14\n(~80% rev.)", "Qwen3\n32B", "Gemma-3\n27B", "Phi-4"]
    k_trka = [0.73, 0.60, 0.19, 0.09, 0.05]
    k_katr = [0.71, 0.54, -0.11, 0.08, 0.19]
    pos_bias = ["54% pos-1", "46–47%", "68–77%!", "69–70%!", "55–75%!"]

    x = np.arange(len(judges))
    w = 0.34

    ax.bar(x - w / 2, k_trka, width=w, color=C_NAVY, label="tr → ka", zorder=3)
    ax.bar(x + w / 2, k_katr, width=w, color="#94A3B8", label="ka → tr", zorder=3)
    ax.axhline(0, color="#1E293B", linewidth=1.1, zorder=2)
    ax.axhline(0.60, color=C_TEAL, linewidth=1.0, linestyle="--", alpha=0.65, zorder=2)
    ax.text(4.42, 0.62, "κ = 0.60", ha="right", va="bottom", fontsize=8.5, color=C_TEAL, fontweight="bold")

    ax.grid(axis="y", color="#E2E8F0", linewidth=0.8, zorder=0)
    ax.set_ylim(-0.24, 0.94)
    ax.set_xticks(x)
    ax.set_xticklabels(judges, color=C_TEXT, fontsize=9.8, fontweight="bold")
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
        # Position-bias pill above each judge group
        top_y = max(k_trka[i], k_katr[i], 0) + 0.115
        is_bad = i >= 2
        ax.text(
            x[i],
            top_y,
            pos_bias[i],
            ha="center",
            va="center",
            fontsize=8.0,
            fontweight="bold",
            color=C_RED if is_bad else C_TEAL,
            bbox=dict(
                boxstyle="round,pad=0.22",
                facecolor="#FEE2E2" if is_bad else "#E6F4F1",
                edgecolor="none",
            ),
        )

    ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=9.5)
    ax.set_title(
        "Swap consistency κ & first-position bias (200 items/dir)",
        color=C_TEXT,
        fontsize=11.5,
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


def add_box(slide, x, y, w, h, fill_hex, border_hex=None, radius=0.06):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.adjustments[0] = radius
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(fill_hex)
    if border_hex:
        shape.line.color.rgb = rgb(border_hex)
        shape.line.width = Pt(1.0)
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
    # Top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = rgb(C_DARK)
    bar.line.fill.background()

    if kicker:
        add_text(slide, 0.6, 0.22, 10.0, 0.28, kicker.upper(), size=10.5, bold=True, color=C_TEAL)
        add_text(slide, 0.6, 0.48, 12.1, 0.65, title, size=28, bold=True, color=C_TEXT, font=FONT_HEAD)
    else:
        add_text(slide, 0.6, 0.30, 12.1, 0.72, title, size=30, bold=True, color=C_TEXT, font=FONT_HEAD)

    # Subtle divider
    div = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(1.18), Inches(12.133), Inches(0.018))
    div.fill.solid()
    div.fill.fore_color.rgb = rgb("#E2E8F0")
    div.line.fill.background()

    # Footer
    add_text(
        slide,
        0.6,
        7.05,
        10.5,
        0.30,
        "stray · Turkish (tur_Latn) ↔ Georgian (kat_Geor) · FLORES-200 devtest (N = 1,012/dir, 281 clusters, beam 4)",
        size=10,
        color=C_TEXT_MUTED,
    )
    add_text(slide, 11.8, 7.05, 0.93, 0.30, f"{slide_num} / 5", size=10, bold=True, color=C_TEXT_MUTED, align=PP_ALIGN.RIGHT)


def set_notes(slide, text: str) -> None:
    notes_slide = slide.notes_slide
    tf = notes_slide.notes_text_frame
    tf.text = text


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
    # SLIDE 1 — Question, Problem ("Who needs it?") & Scarcity (0:00–0:22)
    # =================================================================
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, C_DARK)
    # Left teal accent strip
    strip = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.14), Inches(7.5))
    strip.fill.solid()
    strip.fill.fore_color.rgb = rgb(C_TEAL)
    strip.line.fill.background()

    add_text(s1, 0.7, 0.45, 9.0, 0.35, "NLP PROJECT 4 · GROUP STRAY · İSMET EFE BALIK", size=12, bold=True, color=C_TEXT_SUB)
    add_text(
        s1, 0.7, 0.92, 11.8, 1.55,
        "Turkish ↔ Georgian:\ndirect, or through English?",
        size=44, bold=True, color="#FFFFFF", font=FONT_HEAD
    )

    # Slide 19 "Who needs it?" problem bar
    add_box(s1, 0.7, 2.55, 6.1, 0.95, C_DARK_CARD, border_hex=C_DARK_BORDER, radius=0.10)
    add_text(s1, 0.9, 2.65, 5.7, 0.28, "WHO NEEDS IT (SLIDE 19)", size=10, bold=True, color="#5EEAD4")
    add_text(
        s1, 0.9, 2.92, 5.7, 0.52,
        "Artvin/Trabzon–Batumi cross-border trade, medical tourism & community subtitles (tur_Latn ↔ kat_Geor) — neighbours with almost no direct bitext.",
        size=12.5, color=C_TEXT_LIGHT
    )

    # Route diagram (clean ovals + arrows)
    def route_node(x, y, label, fill):
        ov = s1.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(0.82), Inches(0.82))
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

    # Direct row
    route_node(0.75, 3.85, "TR", C_DARK_CARD)
    route_arrow(1.68, 4.14, 3.95, C_TEAL)
    route_node(5.75, 3.85, "KA", C_DARK_CARD)
    add_text(s1, 1.68, 3.76, 3.95, 0.34, "Direct · 1 pass (same NLLB checkpoint)", size=13, bold=True, color="#5EEAD4", align=PP_ALIGN.CENTER)

    # Pivot row
    route_node(0.75, 4.95, "TR", C_DARK_CARD)
    route_arrow(1.68, 5.24, 1.48, C_RED)
    route_node(3.26, 4.95, "EN", "#475569")
    route_arrow(4.18, 5.24, 1.48, C_RED)
    route_node(5.75, 4.95, "KA", C_DARK_CARD)
    add_text(s1, 1.65, 5.83, 4.05, 0.34, "English pivot · 2 passes (English saved)", size=13, bold=True, color="#FDA4AF", align=PP_ALIGN.CENTER)

    # Right scarcity chart
    s1.shapes.add_picture(str(ch1), Inches(7.2), Inches(2.50), width=Inches(5.55))
    add_text(
        s1, 7.25, 5.65, 5.4, 0.40,
        "tr–ka has ~202× fewer OPUS pairs than tr–en (1.37M vs 276.5M)",
        size=12, italic=True, color=C_TEXT_SUB, align=PP_ALIGN.CENTER
    )

    # Bottom experimental setup pill bar
    add_box(s1, 0.7, 6.45, 11.95, 0.60, C_DARK_CARD, border_hex=C_DARK_BORDER, radius=0.14)
    add_text(
        s1, 0.9, 6.57, 11.55, 0.36,
        "Baseline: NLLB-200-distilled-600M (+ 3.3B scale-up, MADLAD-3B, FARABI LoRA) · FLORES-200 devtest 1,012 × 2 dirs · beam 4 · frozen before output",
        size=12, color=C_TEXT_LIGHT, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE
    )

    set_notes(
        s1,
        "[0:00–0:22 · 22s]\n"
        "Turkey and Georgia are neighbours with daily cross-border trade, medical tourism, and community media — "
        "yet OPUS has only 1.37 million Turkish–Georgian pairs versus 276 million for Turkish–English, 200 times less.\n"
        "So we test one controlled question in both directions on 1,012 frozen FLORES sentences with NLLB-200 at beam 4: "
        "translate directly in one pass, or pivot through English in two?"
    )

    # =================================================================
    # SLIDE 2 — Main Discovery: Bulgarian in Georgian Letters (0:22–0:52)
    # =================================================================
    s2 = prs.slides.add_slide(blank)
    add_header_and_footer(s2, "The English pivot hides Bulgarian behind Georgian letters", 2, kicker="Finding 1 · Output-language audit (Slide 18)")

    # Left: 4-step forensic chain
    steps = [
        ("1  TURKISH SOURCE (flores_test_0006)", "WiFi ile çalışan bir kapı zili yaptığını söyledi.", False, False),
        ("2  PASS 1 → ENGLISH (CORRECT)", "He said he made a doorbell that worked with WiFi.", False, False),
        ("3  PASS 2 → “GEORGIAN” (NLLB-600M PIVOT)", "კაჱა, ფვ ნაოპაგთ ჟჲბჲნკა, კჲი ოპვრთგა ჟ Wi-Fi-ს.", True, True),
        ("4  DECODED BY ALPHABET POSITION → BULGARIAN!", "каза, че направи … с Wi-Fi  =  Bulgarian “said that he made … with Wi-Fi”", True, False),
    ]
    y_pos = 1.40
    for lbl, txt, is_bad, is_geo in steps:
        add_box(s2, 0.6, y_pos, 6.1, 1.18, C_BAD_BG if is_bad else C_LIGHT_CARD, border_hex=C_BAD_BORDER if is_bad else "#E2E8F0", radius=0.08)
        add_text(s2, 0.8, y_pos + 0.10, 5.7, 0.30, lbl, size=10.5, bold=True, color=C_RED if is_bad else C_TEXT_MUTED)
        if is_geo:
            tb = s2.shapes.add_textbox(Inches(0.8), Inches(y_pos + 0.42), Inches(5.7), Inches(0.68))
            tf = tb.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            import re
            for part in re.split(r"([ჱჲ])", txt):
                if not part:
                    continue
                r = p.add_run()
                r.text = part
                r.font.name = FONT_GEO
                r.font.size = Pt(15)
                if part in ("ჱ", "ჲ"):
                    r.font.color.rgb = rgb(C_RED)
                    r.font.bold = True
                else:
                    r.font.color.rgb = rgb(C_TEXT)
        else:
            add_text(s2, 0.8, y_pos + 0.42, 5.7, 0.68, txt, size=14.5, bold=(lbl.startswith("4")), color=C_TEXT)
        y_pos += 1.32

    # Right: Bar chart + 3 crisp forensic bullets
    s2.shapes.add_picture(str(ch2), Inches(6.95), Inches(1.36), width=Inches(5.78))

    add_box(s2, 7.0, 5.12, 5.73, 1.74, C_LIGHT_CARD, border_hex="#E2E8F0", radius=0.08)
    tb2 = s2.shapes.add_textbox(Inches(7.16), Inches(5.18), Inches(5.44), Inches(1.62))
    tf2 = tb2.text_frame
    tf2.word_wrap = True
    bullets = [
        ("Script-check blindspot: ", "Every character is Georgian-block, so Unicode checks pass. Archaic ჱ ჲ expose it — banning them still leaves 22 Bulgarian outputs in modern letters."),
        ("Root cause in en→ka: ", "Even human FLORES English triggers 34/1,012 on 3.3B; Direct & Russian/Azerbaijani pivots hit 0."),
        ("Worse in dialogue: ", "Hits 8/16 (50%) of subtitle scenes on 600M pivot vs. 0/16 on Direct."),
    ]
    for idx, (lead, body) in enumerate(bullets):
        p = tf2.paragraphs[0] if idx == 0 else tf2.add_paragraph()
        p.space_after = Pt(3)
        r1 = p.add_run()
        r1.text = "• " + lead
        r1.font.name = FONT_BODY
        r1.font.size = Pt(11.0)
        r1.font.bold = True
        r1.font.color.rgb = rgb(C_RED if idx == 0 else C_TEXT)
        r2 = p.add_run()
        r2.text = body
        r2.font.name = FONT_BODY
        r2.font.size = Pt(11.0)
        r2.font.color.rgb = rgb(C_TEXT_MUTED)

    set_notes(
        s2,
        "[0:22–0:52 · 30s]\n"
        "Here is our main discovery. On the English pivot, NLLB sometimes writes Bulgarian — "
        "mapping each Cyrillic letter to the Georgian letter at the same alphabet position. "
        "Look at step 3: every character is Georgian-block, so a standard Unicode script check misses it completely. "
        "Only archaic letters ჱ and ჲ give it away, and reading them back by position gives Bulgarian.\n"
        "It hits 7 sentences at 600M, 39 at 3.3B, and half our subtitle scenes — zero on Direct. "
        "Feeding human English still triggers 34, and banning archaic tokens still leaves 22 Bulgarian outputs in modern letters. "
        "The bug is inside NLLB's English-to-Georgian step itself."
    )

    # =================================================================
    # SLIDE 3 — Scale Flip, Directionality & FARABI LoRA (0:52–1:18)
    # =================================================================
    s3 = prs.slides.add_slide(blank)
    add_header_and_footer(s3, "Scale flips tr→ka; FARABI LoRA beats full fine-tuning", 3, kicker="Finding 2 · BLEU floor, COMET & Bonus #2 adaptation")

    # Left: BLEU-gap chart with real 95% CIs
    s3.shapes.add_picture(str(ch3), Inches(0.55), Inches(1.38), width=Inches(6.55))

    # Baseline floor strip under chart
    add_box(s3, 0.62, 5.95, 6.42, 0.90, C_LIGHT_CARD, border_hex="#E2E8F0", radius=0.08)
    add_text(s3, 0.78, 6.02, 6.1, 0.25, "OFFICIAL 600M FLOOR (DIRECT vs PIVOT) & NEURAL METRIC", size=9.5, bold=True, color=C_TEXT_MUTED)
    add_text(
        s3, 0.78, 6.27, 6.15, 0.52,
        "tr→ka: 24.57 vs 25.92 BLEU (chrF++ 40.6 / 41.7) · ka→tr: 18.69 vs 19.84 (40.0 / 40.8)\nAt 3.3B tr→ka, COMET also flips to Direct: 0.839 vs 0.799 (+0.040*).",
        size=10.8, color=C_TEXT
    )

    # Right: 3 high-impact technical cards
    cards_s3 = [
        (
            "+2.32 BLEU",
            "Scale × Route flip on tr→ka",
            "95% CI [+1.44, +3.24]*: 600M favors Pivot (−1.35*), but 3.3B flips to Direct (+0.97*). On ka→tr, Pivot wins at both sizes (−1.15* / −1.36*); stable across beams 1, 4, 8.",
            C_TEAL,
            C_GOOD_BG,
        ),
        (
            "+0.96* BLEU",
            "FARABI LoRA (0.38%) > Full FT",
            "Frozen-600M LoRA adds +0.58* BLEU (tr→ka) and beats full fine-tuning (615M params: −0.46* / −0.71*, forgets English). Filtering 14% noisy KDE4 pairs lifts LoRA to +0.96* (+0.005* COMET).",
            C_NAVY,
            C_LIGHT_CARD,
        ),
        (
            "+1.34* / 2.86",
            "3.3B LoRA & MADLAD collapse",
            "Same LoRA on 3.3B adds +1.34* on ka→tr, tying Pivot (24.84 vs 24.86). Meanwhile MADLAD-3B collapses (4.26 / 2.86 BLEU): 756/1,012 pseudo-Georgian & Ottoman-history fabrications.",
            C_RED,
            C_BAD_BG,
        ),
    ]
    yc = 1.40
    for big, subhead, desc, accent, bg in cards_s3:
        add_box(s3, 7.35, yc, 5.38, 1.70, bg, border_hex="#E2E8F0", radius=0.08)
        bar_c = s3.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(7.35), Inches(yc), Inches(0.10), Inches(1.70))
        bar_c.fill.solid()
        bar_c.fill.fore_color.rgb = rgb(accent)
        bar_c.line.fill.background()

        add_text(s3, 7.58, yc + 0.08, 2.55, 0.45, big, size=21.5, bold=True, color=accent, font=FONT_HEAD)
        add_text(s3, 10.05, yc + 0.15, 2.55, 0.35, subhead, size=11.0, bold=True, color=C_TEXT, align=PP_ALIGN.RIGHT)
        add_text(s3, 7.58, yc + 0.58, 5.02, 1.05, desc, size=11.0, color=C_TEXT_MUTED)
        yc += 1.86

    set_notes(
        s3,
        "[0:52–1:18 · 26s]\n"
        "On corpus BLEU with 95% article-clustered confidence intervals, the winning route depends on model size and direction. "
        "At 600M, English pivot wins both directions. At 3.3B, Turkish-to-Georgian flips to Direct by a significant plus 2.32 BLEU swing, and COMET agrees. "
        "Georgian-to-Turkish still favors the pivot at both sizes.\n"
        "For Bonus 2, a tiny FARABI LoRA adapter — just 0.38 percent of weights — outperforms full fine-tuning, which forgets English. "
        "After auditing and filtering 14 percent noisy KDE4 pairs, LoRA reaches plus 0.96 BLEU, and on 3.3B it closes the ka-to-tr gap completely."
    )

    # =================================================================
    # SLIDE 4 — 3-Round Judges, Jev & Honest Calibration (1:18–1:44)
    # =================================================================
    s4 = prs.slides.add_slide(blank)
    add_header_and_footer(s4, "Auditing the judges: only Gemini & Jev survive the swap", 4, kicker="Finding 3 · 3-round Judge Council, Jev & honest calibration")

    # Left: Swap consistency + position bias chart
    s4.shapes.add_picture(str(ch4), Inches(0.55), Inches(1.38), width=Inches(6.55))

    # Protocol strip under chart
    add_box(s4, 0.62, 5.95, 6.42, 0.90, C_LIGHT_CARD, border_hex="#E2E8F0", radius=0.08)
    add_text(s4, 0.78, 6.02, 6.1, 0.25, "3-ROUND PROTOCOL (SLIDE 15) & WHY OPEN MODELS FAILED", size=9.5, bold=True, color=C_TEXT_MUTED)
    add_text(
        s4, 0.78, 6.27, 6.1, 0.52,
        "Blind → fresh A/B swap → reference conflict check. Open judges picked position A 55–77% of the time (swap κ −0.11 to 0.19). Gemini's small 54% [52–56%] bias is filtered by the swap rule.",
        size=11.0, color=C_TEXT
    )

    # Right: 3 cards (Verdict, Honest Calibration, Subtitles + Facts-as-Graph)
    cards_s4 = [
        (
            "No sig. winner",
            "BLEU vs. 3-round judges (600M & 3.3B)",
            "Gemini 600M net D−P: −0.07 [−0.16, +0.04] (tr→ka) and −0.07 [−0.16, +0.02] (ka→tr); 4-judge council sends 77% to review; Jev abstains ~80% (p < 0.67). Even 3.3B tr→ka is a 62/62 tie.",
            C_NAVY,
            C_LIGHT_CARD,
        ),
        (
            "κ 0.25 / 0.20",
            "Declared calibration change (n = 40)",
            "No Georgian reader → blind back-translation (tr→ka) & ref-only (ka→tr) on Wikinews. 4-class κ is 0.25 / 0.20 (judges abstain far more); decisive-only κ is 0.48 / 0.67 (n=23 / 17; only 5 & 1 flips).",
            C_AMBER,
            "#FFFBEB",
        ),
        (
            "12 vs 5 of 16",
            "Subtitles (Bonus #6) & Fact Graph (#5)",
            "16 AI scenes (native-verified natural): Direct keeps key fact 12 vs 5 (Gemini, p=0.016, driven by Bulgarian bug; Jev n.s.); pivot drops siz/sen & −mış. Facts-as-a-Graph (n=50): +0.72 n.s. (tr→ka), −2.49* (ka→tr).",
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

        add_text(s4, 7.60, yc + 0.08, 2.35, 0.45, big, size=22, bold=True, color=accent, font=FONT_HEAD)
        add_text(s4, 9.95, yc + 0.16, 2.65, 0.35, subhead, size=11.0, bold=True, color=C_TEXT, align=PP_ALIGN.RIGHT)
        add_text(s4, 7.60, yc + 0.58, 4.98, 1.05, desc, size=11.0, color=C_TEXT_MUTED)
        yc += 1.86

    set_notes(
        s4,
        "[1:18–1:44 · 26s]\n"
        "Going beyond BLEU with our 3-round protocol: open-weight judges collapse on Georgian with 55 to 77 percent first-position bias and near-zero swap kappa. "
        "Only Gemini 3.8 Flash and Jev stay consistent — Jev abstains around 80 percent of items to review, while Gemini's small 54 percent position preference is filtered by the swap round.\n"
        "Crucially, no judge finds a significant 600M winner where BLEU did. "
        "Since I read no Georgian, we declare our calibration change openly: 40 blind back-translated and reference-only labels give 4-class kappa 0.25 and 0.20 due to judge abstentions, rising to 0.48 and 0.67 when both decide. "
        "On subtitles, Direct preserves 12 versus 5 key facts under Gemini, mostly by avoiding the Bulgarian failure."
    )

    # =================================================================
    # SLIDE 5 — Takeaways, Disclosed Caveats & All Bonuses (1:44–2:00)
    # =================================================================
    s5 = prs.slides.add_slide(blank)
    set_bg(s5, C_DARK)
    strip5 = s5.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.14), Inches(7.5))
    strip5.fill.solid()
    strip5.fill.fore_color.rgb = rgb(C_RED)
    strip5.line.fill.background()

    add_text(s5, 0.7, 0.42, 8.0, 0.32, "SUMMARY & TRANSPARENCY", size=11, bold=True, color="#5EEAD4")
    add_text(s5, 0.7, 0.78, 11.8, 0.80, "Three takeaways & full project scope", size=38, bold=True, color="#FFFFFF", font=FONT_HEAD)

    takeaways = [
        ("1", C_RED, "Verify the language, not just the Unicode block", "NLLB's English pivot hides Bulgarian inside Georgian letters — invisible to script checks and even surviving an archaic-token ban."),
        ("2", C_TEAL, "Route choice depends on scale, direction & data hygiene", "tr→ka flips from Pivot (600M) to Direct (3.3B); script-filtered FARABI LoRA beats full fine-tuning with 0.38% weights."),
        ("3", C_AMBER, "BLEU is only the floor — audit the judges too", "Open judges fail swap consistency; Gemini & Jev see no significant 600M winner where BLEU does."),
    ]
    yt = 1.85
    for num, col, head, body in takeaways:
        ov = s5.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.7), Inches(yt + 0.08), Inches(0.62), Inches(0.62))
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

        add_text(s5, 1.52, yt, 6.75, 0.34, head, size=16.5, bold=True, color="#FFFFFF")
        add_text(s5, 1.52, yt + 0.36, 6.75, 0.62, body, size=12.5, color=C_TEXT_SUB)
        yt += 1.15

    # Honest Caveats box (bottom-left — turns audit transparency into grading strength!)
    add_box(s5, 0.7, 5.30, 7.55, 1.18, C_DARK_CARD, border_hex=C_DARK_BORDER, radius=0.08)
    add_text(s5, 0.9, 5.38, 7.2, 0.26, "DISCLOSED LIMITATIONS (FULL AUDIT IN REPO)", size=9.5, bold=True, color="#FCD34D")
    add_text(
        s5, 0.9, 5.65, 7.2, 0.78,
        "• Non-bilingual calibration (author reads Turkish, no Georgian) on 40 Wikinews items; shared A/B key across directions disclosed.\n"
        "• 16 subtitle scenes AI-authored & native-verified natural; exploratory ablations separated from the pre-planned 600M baseline.",
        size=10.5, color=C_TEXT_LIGHT
    )

    # Right column: All 7 Bonus Tracks
    add_box(s5, 8.65, 1.82, 4.05, 4.66, C_DARK_CARD, border_hex=C_DARK_BORDER, radius=0.08)
    add_text(s5, 8.90, 1.98, 3.6, 0.32, "7 BONUS TRACKS IN REPO", size=11, bold=True, color="#5EEAD4")
    bonuses = [
        ("1. Both directions", "tr→ka & ka→tr + pivots"),
        ("2. FARABI LoRA + Full FT", "600M, 3.3B & filtered"),
        ("3. Jev next to Gemini", "jev-1.14.0 calibrated"),
        ("4. 4-judge council + κ", "4 vendors · pairwise κ"),
        ("5. Facts as a graph", "Qwen3-32B, 50 items"),
        ("6. Subtitle reveals", "16 scenes, fact-checked"),
        ("7. Cross-group test", "runnable route_test.py"),
    ]
    yb = 2.40
    for title_b, detail_b in bonuses:
        add_box(s5, 8.88, yb, 3.60, 0.48, "#1A2233", border_hex="#334155", radius=0.14)
        add_text(s5, 9.02, yb + 0.08, 2.00, 0.32, title_b, size=10.8, bold=True, color="#FFFFFF", valign=MSO_ANCHOR.MIDDLE)
        add_text(s5, 10.95, yb + 0.08, 1.44, 0.32, detail_b, size=9.6, color=C_TEXT_SUB, align=PP_ALIGN.RIGHT, valign=MSO_ANCHOR.MIDDLE)
        yb += 0.56

    # Bottom clickable GitHub repo bar (high-contrast teal badge so dark bg stays legible)
    add_text(s5, 0.7, 6.72, 4.5, 0.36, "Public repo (all runs, CIs, error tables & tests):", size=12.5, color=C_TEXT_SUB, valign=MSO_ANCHOR.MIDDLE)
    add_box(s5, 5.15, 6.68, 3.35, 0.42, "#E6F4F1", border_hex=C_TEAL, radius=0.18)
    tb_repo = s5.shapes.add_textbox(Inches(5.22), Inches(6.72), Inches(3.22), Inches(0.34))
    tf_r = tb_repo.text_frame
    tf_r.vertical_anchor = MSO_ANCHOR.MIDDLE
    p_r = tf_r.paragraphs[0]
    p_r.alignment = PP_ALIGN.CENTER
    r_lnk = p_r.add_run()
    r_lnk.text = "github.com/Efeblk/mt-project4"
    r_lnk.font.name = FONT_BODY
    r_lnk.font.size = Pt(12.5)
    r_lnk.font.bold = True
    r_lnk.font.color.rgb = rgb(C_TEAL)
    r_lnk.hyperlink.address = "https://github.com/Efeblk/mt-project4"

    set_notes(
        s5,
        "[1:44–2:00 · 16s]\n"
        "Three takeaways: verify the actual output language, not just the Unicode block; "
        "route choice flips with model size and direction, and a tiny script-filtered LoRA beats full fine-tuning; "
        "and treat BLEU as the floor while auditing your judges and disclosing caveats openly.\n"
        "All seven bonus tracks, raw runs, and error tables are public on GitHub. Thank you!"
    )

    prs.save(str(OUT_PPTX))
    print(f"Saved {OUT_PPTX} ({OUT_PPTX.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build()

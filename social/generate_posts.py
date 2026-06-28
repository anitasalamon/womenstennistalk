"""
WomensTennisTalk - Post Card Generator
Generates data-driven PNG graphics for X/Twitter posts.
Supports multiple visual themes.
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from PIL import Image
from pathlib import Path

from styles import THEMES, HARD_COURT

# ═══════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════

CARD_W, CARD_H = 12.0, 6.75
DPI = 200
BASE_DIR = Path(__file__).parent.parent
LOGO_PATH = BASE_DIR / 'logo_final_4000x4000.png'
OUTPUT_DIR = Path(__file__).parent / 'output'
OUTPUT_DIR.mkdir(exist_ok=True)

POST_DATE = 'March 17, 2026'


# ═══════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════

def declutter_ax(ax):
    for spine in ax.spines.values():
        spine.set_visible(False)
    return ax


def apply_theme(theme):
    plt.rcParams.update(theme["style"])
    return theme


def load_logo(theme, target_height_px=250):
    logo = Image.open(LOGO_PATH).convert('RGBA')
    if theme.get("logo_invert", True):
        r, g, b, a = logo.split()
        r = r.point(lambda x: 255 - x)
        g = g.point(lambda x: 255 - x)
        b = b.point(lambda x: 255 - x)
        logo = Image.merge('RGBA', (r, g, b, a))
    ratio = target_height_px / logo.height
    logo = logo.resize((int(logo.width * ratio), target_height_px), Image.LANCZOS)
    return logo


def add_logo_watermark(fig, theme, opacity=0.60, height_px=600):
    """No-op during figure creation. Logo is composited by stamp_logo() after save."""
    pass


def stamp_logo(png_path, theme, opacity=0.55, logo_height=180):
    """Composite the logo onto a saved PNG using PIL for crisp rendering."""
    card = Image.open(png_path).convert('RGBA')
    logo = load_logo(theme, target_height_px=logo_height)

    # Apply opacity to alpha channel
    logo_arr = np.array(logo).astype(float)
    logo_arr[:, :, 3] *= opacity
    logo = Image.fromarray(logo_arr.astype(np.uint8))

    # Position: bottom-right with padding
    pad_x, pad_y = 30, 30
    x = card.width - logo.width - pad_x
    y = card.height - logo.height - pad_y

    card.paste(logo, (x, y), logo)
    card.save(png_path)


def add_accent_bar(fig, theme, thickness=0.005):
    bar_ax = fig.add_axes([0, 1 - thickness, 1, thickness], zorder=200)
    bar_ax.set_facecolor(theme["SURFACE_COLOR"])
    bar_ax.set_xlim(0, 1)
    bar_ax.set_ylim(0, 1)
    bar_ax.axis('off')


def add_kicker(ax, text, theme, x=0.05, y=0.06):
    ax.plot([x, x + 0.04], [y + 0.045, y + 0.045],
            color=theme["ACCENT"], linewidth=0.8, transform=ax.transAxes,
            alpha=0.6, solid_capstyle='butt')
    ax.text(x, y, text, transform=ax.transAxes,
            fontsize=24, fontstyle='italic', fontfamily='serif',
            color=theme["ACCENT"])


def add_date_stamp(fig, theme):
    date_ax = fig.add_axes([0, 0, 1, 1], zorder=150)
    date_ax.set_xlim(0, 1)
    date_ax.set_ylim(0, 1)
    date_ax.axis('off')
    date_ax.text(0.97, 0.96, POST_DATE, transform=date_ax.transAxes,
                 fontsize=8, color=theme["MUTED_TEXT"], alpha=0.5,
                 ha='right', va='top')


# ═══════════════════════════════════════════
# CARD 1: 74 Consecutive Weeks - Bar Chart
# ═══════════════════════════════════════════

def generate_crown_card(theme=HARD_COURT):
    t = apply_theme(theme)
    bg = t["NAVY_BG"]

    fig = plt.figure(figsize=(CARD_W, CARD_H), dpi=DPI)

    # Wide gap between stat panel and bar chart
    ax_left = fig.add_axes([0.02, 0.08, 0.22, 0.84])
    ax_right = fig.add_axes([0.38, 0.06, 0.58, 0.86])
    declutter_ax(ax_left)
    declutter_ax(ax_right)

    # -- LEFT PANEL --
    ax_left.set_xlim(0, 1)
    ax_left.set_ylim(0, 1)
    ax_left.set_xticks([])
    ax_left.set_yticks([])

    ax_left.text(0.5, 0.87, '\u265B', fontsize=30, ha='center', va='center',
                 color=t["ACCENT"], alpha=0.55, fontfamily='DejaVu Sans')

    ax_left.text(0.5, 0.58, '74', fontsize=140, fontweight='bold',
                 ha='center', va='center', color=t["ACCENT"])

    ax_left.text(0.5, 0.32, 'CONSECUTIVE\nWEEKS AT NO. 1',
                 fontsize=10, ha='center', va='center', color=t["MUTED_TEXT"],
                 linespacing=1.7, fontweight='medium')

    ax_left.text(0.5, 0.20, 'ARYNA SABALENKA',
                 fontsize=14, fontweight='bold', ha='center', va='center',
                 color=t["PRIMARY_TEXT"])

    # Divider
    ax_left.plot([1.05, 1.05], [0.05, 0.95], transform=ax_left.transAxes,
                 color=t["ACCENT"], alpha=0.1, linewidth=1, clip_on=False)

    add_kicker(ax_left, 'Untouchable.', t, x=0.12, y=0.03)

    # -- RIGHT PANEL: bar chart with ALL qualifying streaks --
    players = [
        'Graf (GER)', 'S. Williams (USA)', 'Navratilova (USA)',
        'Barty (AUS)', 'Evert (USA)', 'Graf - 2nd (GER)',
        'Seles (YUG)', 'Navratilova - 2nd (USA)',
        'Hingis (SUI)', 'Evert - 2nd (USA)',
        'Swiatek (POL)', 'Sabalenka (BLR)'
    ]
    weeks = [186, 186, 156, 114, 113, 94, 91, 90, 80, 76, 75, 74]
    is_active = [False, False, False, False, False, False,
                 False, False, False, False, False, True]

    y_pos = np.arange(len(players))
    colors = [t["ACCENT"] if a else t["BAR_COLOR"] for a in is_active]
    alphas = [0.95 if a else 0.45 for a in is_active]

    bars = ax_right.barh(y_pos, weeks, height=0.50, color=colors, zorder=3)
    for bar, alpha in zip(bars, alphas):
        bar.set_alpha(alpha)

    ax_right.set_yticks(y_pos)
    ax_right.set_yticklabels(players, fontsize=8.5)
    ax_right.set_xlim(0, 215)
    ax_right.set_xticks([])
    ax_right.invert_yaxis()
    ax_right.tick_params(axis='y', length=0, pad=10)

    for i, label in enumerate(ax_right.get_yticklabels()):
        if is_active[i]:
            label.set_color(t["ACCENT"])
            label.set_fontweight('bold')
        else:
            label.set_color(t["MUTED_TEXT"])

    for i, (w, active) in enumerate(zip(weeks, is_active)):
        color = t["ACCENT"] if active else t["MUTED_TEXT"]
        weight = 'bold' if active else 'normal'
        suffix = '  ACTIVE' if active else ''
        ax_right.text(w + 3, i, f'{w}{suffix}', va='center', fontsize=9,
                      fontweight=weight, color=color)

    ax_right.text(0.0, 1.03, 'ALL-TIME CONSECUTIVE WEEKS AT NO. 1',
                  transform=ax_right.transAxes, fontsize=9, fontweight='bold',
                  color=t["MUTED_TEXT"])

    add_accent_bar(fig, t)
    add_logo_watermark(fig, t)
    add_date_stamp(fig, t)

    out = OUTPUT_DIR / f'post1_crown_74weeks_{t["name"]}.png'
    fig.savefig(out, dpi=DPI, facecolor=bg, edgecolor='none')
    plt.close(fig)
    print(f'  {t["name"]}: {out}')
    return out


# ═══════════════════════════════════════════
# CARD 2: Match Result - Indian Wells Final
# ═══════════════════════════════════════════

def generate_match_card(theme=HARD_COURT):
    t = apply_theme(theme)
    bg = t["NAVY_BG"]

    fig, ax = plt.subplots(figsize=(CARD_W, CARD_H), dpi=DPI)
    declutter_ax(ax)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])

    ax.plot(0.05, 0.89, 'o', color=t["SURFACE_COLOR"], markersize=5)
    ax.text(0.07, 0.89, 'INDIAN WELLS 2026   |   WTA 1000 FINAL',
            fontsize=10, color=t["MUTED_TEXT"], fontweight='medium', va='center')

    ax.text(0.05, 0.78, 'SABALENKA',
            fontsize=22, fontweight='bold', color=t["ACCENT"])
    ax.text(0.285, 0.785, 'BLR',
            fontsize=9, color=t["MUTED_TEXT"], va='center')
    ax.text(0.33, 0.78, 'def.',
            fontsize=13, color=t["MUTED_TEXT"], va='baseline')
    ax.text(0.38, 0.78, 'RYBAKINA',
            fontsize=22, fontweight='bold', color=t["PRIMARY_TEXT"])
    ax.text(0.615, 0.785, 'KAZ',
            fontsize=9, color=t["MUTED_TEXT"], va='center')

    set_scores = [('3-6', 0.05), ('6-3', 0.28), ('7-6', 0.51)]
    for score, xpos in set_scores:
        ax.text(xpos, 0.48, score, fontsize=85, fontweight='bold',
                color=t["PRIMARY_TEXT"])

    ax.text(0.69, 0.60, '(6)', fontsize=34, fontweight='bold',
            color=t["ACCENT"])

    stats_data = [
        ('Saved CHAMPIONSHIP POINT', 0.05, 0.30),
        ('23rd WTA TITLE', 0.37, 0.18),
        ('First INDIAN WELLS crown', 0.57, 0.26),
    ]
    pill_fg = (1, 1, 1, 0.07) if t.get("logo_invert") else (0, 0, 0, 0.06)
    pill_fill_alpha = 0.03 if t.get("logo_invert") else 0.04
    for text, x, w in stats_data:
        rect = mpatches.FancyBboxPatch(
            (x, 0.255), w, 0.055, transform=ax.transAxes,
            boxstyle="round,pad=0.008",
            facecolor=t["PRIMARY_TEXT"], alpha=pill_fill_alpha,
            edgecolor=t["PRIMARY_TEXT"], linewidth=0.5, zorder=3
        )
        rect.set_edgecolor(pill_fg)
        ax.add_patch(rect)
        ax.text(x + 0.012, 0.282, '\u2022  ' + text, fontsize=9.5,
                color=t["MUTED_TEXT"], fontweight='medium', va='center',
                transform=ax.transAxes)

    add_kicker(ax, 'Resilient.', t, x=0.05, y=0.07)
    add_accent_bar(fig, t)
    add_logo_watermark(fig, t)
    add_date_stamp(fig, t)

    out = OUTPUT_DIR / f'post2_match_{t["name"]}.png'
    fig.savefig(out, dpi=DPI, facecolor=bg, edgecolor='none')
    plt.close(fig)
    print(f'  {t["name"]}: {out}')
    return out


# ═══════════════════════════════════════════
# CARD 3: Breakthrough - Victoria Mboko
# ═══════════════════════════════════════════

def generate_breakthrough_card(theme=HARD_COURT):
    t = apply_theme(theme)
    bg = t["NAVY_BG"]

    fig = plt.figure(figsize=(CARD_W, CARD_H), dpi=DPI)
    ax_left = fig.add_axes([0.03, 0.08, 0.32, 0.84])
    ax_right = fig.add_axes([0.38, 0.08, 0.58, 0.84])
    declutter_ax(ax_left)
    declutter_ax(ax_right)

    ax_left.set_xlim(0, 1)
    ax_left.set_ylim(0, 1)
    ax_left.set_xticks([])
    ax_left.set_yticks([])

    ax_left.text(0.5, 0.78, 'WTA RANK', fontsize=10, ha='center',
                 color=t["MUTED_TEXT"], fontweight='medium')

    ax_left.text(0.5, 0.44, '9', fontsize=200, fontweight='bold',
                 ha='center', va='center', color=t["ACCENT"])

    # Canadian flag stripe - use theme accent for the red part
    flag_red = t["ACCENT"] if not t.get("logo_invert") else '#FF0000'
    flag_white = t["PRIMARY_TEXT"]
    ax_left.plot([0.32, 0.49], [0.14, 0.14], color=flag_red,
                 linewidth=4, solid_capstyle='butt')
    ax_left.plot([0.51, 0.68], [0.14, 0.14], color=flag_white,
                 linewidth=4, solid_capstyle='butt', alpha=0.4 if not t.get("logo_invert") else 1.0)

    add_kicker(ax_left, 'Breakthrough.', t, x=0.12, y=0.02)

    ax_right.set_xlim(0, 1)
    ax_right.set_ylim(0, 1)
    ax_right.set_xticks([])
    ax_right.set_yticks([])

    ax_right.text(0.05, 0.88, 'VICTORIA MBOKO',
                  fontsize=30, fontweight='bold', color=t["PRIMARY_TEXT"])

    ax_right.plot(0.05, 0.78, 'o', color=flag_red, markersize=7,
                  markeredgecolor=t["PRIMARY_TEXT"], markeredgewidth=1.5)
    ax_right.text(0.08, 0.78, 'CANADA', fontsize=12, color=t["MUTED_TEXT"], va='center')

    ax_right.text(0.05, 0.60, 'First Canadian woman to reach\nthe WTA Top 10 since',
                  fontsize=19, color=t["PRIMARY_TEXT"], fontfamily='serif', linespacing=1.5)
    ax_right.text(0.05, 0.44, 'Bianca Andreescu in 2019',
                  fontsize=19, color=t["ACCENT"], fontfamily='serif', fontstyle='italic')

    rect = mpatches.FancyBboxPatch(
        (0.04, 0.24), 0.60, 0.10, transform=ax_right.transAxes,
        boxstyle="square,pad=0.01", facecolor=t["ACCENT"], alpha=0.04,
        edgecolor='none', zorder=3
    )
    ax_right.add_patch(rect)
    ax_right.plot([0.04, 0.04], [0.24, 0.34], color=t["ACCENT_DIM"], linewidth=2.5,
                  transform=ax_right.transAxes, solid_capstyle='butt')

    ax_right.text(0.07, 0.29, '19', fontsize=28, fontweight='bold',
                  color=t["ACCENT"], va='center')
    ax_right.text(0.15, 0.29,
                  'YEARS OLD - SECOND YOUNGEST\nPLAYER IN THE CURRENT TOP 10',
                  fontsize=9.5, color=t["MUTED_TEXT"], va='center', linespacing=1.6)

    add_accent_bar(fig, t)
    add_logo_watermark(fig, t)
    add_date_stamp(fig, t)

    out = OUTPUT_DIR / f'post3_breakthrough_{t["name"]}.png'
    fig.savefig(out, dpi=DPI, facecolor=bg, edgecolor='none')
    plt.close(fig)
    print(f'  {t["name"]}: {out}')
    return out


# ═══════════════════════════════════════════

if __name__ == '__main__':
    print('Generating WomensTennisTalk post cards in all themes...\n')

    for theme_name, theme in THEMES.items():
        print(f'--- {theme_name.upper()} ---')
        generate_crown_card(theme)
        generate_match_card(theme)
        generate_breakthrough_card(theme)
        print()

    print(f'All cards saved to {OUTPUT_DIR}/')

"""
WomensTennisTalk — Rain Delay Stats Card
Fun weather-meets-tennis stats from 7,000+ weather observations
mapped to WTA matches. Perfect content for when rain stops play.
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import json
from pathlib import Path
from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).parent))
from styles import HARD_COURT
from generate_posts import (
    CARD_W, CARD_H, DPI, OUTPUT_DIR, LOGO_PATH,
    declutter_ax, apply_theme, stamp_logo, add_accent_bar,
    add_logo_watermark, add_kicker, load_logo,
)

DATA_DIR = Path(__file__).parent.parent / 'data'
POST_DATE = 'March 18, 2026'


def _load_weather_matches():
    """Load WTA matches merged with weather cache data."""
    frames = []
    for y in range(2000, 2027):
        f = DATA_DIR / f'wta_matches_{y}.csv'
        if f.exists():
            df = pd.read_csv(f)
            df['year'] = y
            frames.append(df)
    all_m = pd.concat(frames, ignore_index=True)
    all_m['tourney_date'] = pd.to_datetime(
        all_m['tourney_date'], format='%Y%m%d', errors='coerce'
    )

    cache = json.load(open(DATA_DIR / 'weather_cache.json'))
    weather_rows = []
    for key, val in cache.items():
        if val is None:
            continue
        parts = key.split('|')
        if len(parts) == 2:
            weather_rows.append({
                'tourney_id': parts[0],
                'cache_date': parts[1],
                **val,
            })
    wdf = pd.DataFrame(weather_rows)

    all_m['tourney_id'] = all_m['tourney_id'].astype(str)
    all_m['cache_date'] = all_m['tourney_date'].dt.strftime('%Y-%m-%d')
    merged = all_m.merge(wdf, on=['tourney_id', 'cache_date'], how='inner')
    return merged


def compute_weather_stats(m):
    """Extract the fun nuggets."""
    total = len(m)
    rain = m[m['precipitation'] > 1.0]
    dry = m[m['precipitation'] <= 1.0]

    # Upset rates (seeded matches only)
    m['winner_seed'] = pd.to_numeric(m['winner_seed'], errors='coerce')
    m['loser_seed'] = pd.to_numeric(m['loser_seed'], errors='coerce')
    seeded = m.dropna(subset=['winner_seed', 'loser_seed'])
    seeded = seeded[(seeded['winner_seed'] > 0) & (seeded['loser_seed'] > 0)]
    seeded['upset'] = seeded['winner_seed'] > seeded['loser_seed']
    rain_upset = seeded[seeded['precipitation'] > 1.0]['upset'].mean()
    dry_upset = seeded[seeded['precipitation'] <= 1.0]['upset'].mean()

    # Three-set rates
    m['three_set'] = m['score'].str.count('-') >= 3
    rain_3s = rain['score'].str.count('-').ge(3).mean()
    dry_3s = dry['score'].str.count('-').ge(3).mean()

    # Retirement rate: hot vs cool
    hot = m[m['temperature_max'] > 35]
    cool = m[m['temperature_max'] <= 35]
    hot_ret = hot['score'].str.contains('RET|W/O|DEF', case=False, na=False).mean()
    cool_ret = cool['score'].str.contains('RET|W/O|DEF', case=False, na=False).mean()

    # Most wins on rainy days
    rain_queens = rain['winner_name'].value_counts().head(5)

    # Rainiest Grand Slam
    slams = m[m['tourney_name'].isin(
        ['Australian Open', 'Roland Garros', 'Wimbledon', 'US Open']
    )]
    slam_rain = slams.groupby('tourney_name')['precipitation'].mean().sort_values(
        ascending=False
    )

    # Rainiest tournaments overall
    rain_by_t = m.groupby('tourney_name')['precipitation'].agg(['mean', 'count'])
    rain_by_t = rain_by_t[rain_by_t['count'] >= 20].nlargest(5, 'mean')

    # Temperature extremes
    hottest_row = m.dropna(subset=['temperature_max']).nlargest(1, 'temperature_max').iloc[0]
    coldest_row = m.dropna(subset=['temperature_min']).nsmallest(1, 'temperature_min').iloc[0]

    return {
        'total_matches': total,
        'rain_matches': len(rain),
        'rain_pct': 100 * len(rain) / total,
        'rain_upset_pct': 100 * rain_upset,
        'dry_upset_pct': 100 * dry_upset,
        'rain_3s_pct': 100 * rain_3s,
        'dry_3s_pct': 100 * dry_3s,
        'hot_ret_pct': 100 * hot_ret,
        'cool_ret_pct': 100 * cool_ret,
        'hot_count': len(hot),
        'rain_queens': rain_queens,
        'slam_rain': slam_rain,
        'rain_tourneys': rain_by_t,
        'hottest_temp': hottest_row['temperature_max'],
        'hottest_tourney': hottest_row['tourney_name'],
        'hottest_year': int(hottest_row['year']),
        'coldest_temp': coldest_row['temperature_min'],
        'coldest_tourney': coldest_row['tourney_name'],
        'coldest_year': int(coldest_row['year']),
    }


def generate_rain_delay_card(theme=HARD_COURT):
    """Generate the rain delay stats infographic."""
    t = apply_theme(theme)
    bg = t["NAVY_BG"]

    m = _load_weather_matches()
    s = compute_weather_stats(m)

    fig_h = CARD_H + 4.0
    fig = plt.figure(figsize=(CARD_W, fig_h), dpi=DPI)

    # ── HEADER ──
    ax_h = fig.add_axes([0.04, 0.86, 0.92, 0.11])
    declutter_ax(ax_h)
    ax_h.set_xlim(0, 1); ax_h.set_ylim(0, 1)
    ax_h.set_xticks([]); ax_h.set_yticks([])

    ax_h.text(0.0, 0.70, '\u2602', fontsize=34, color=t["ACCENT"], alpha=0.7,
              va='center', fontfamily='DejaVu Sans')
    ax_h.text(0.05, 0.72, 'WHEN THE RAIN STOPS PLAY',
              fontsize=20, fontweight='bold', color=t["PRIMARY_TEXT"], va='center')
    ax_h.text(0.05, 0.22, f'{s["total_matches"]:,} WTA matches cross-referenced with weather data  |  2000-2026',
              fontsize=9, color=t["MUTED_TEXT"])
    ax_h.plot([0.0, 0.50], [0.0, 0.0], color=t["ACCENT"], linewidth=1.5,
              alpha=0.4, solid_capstyle='butt')

    # ── TOP ROW: 4 big number tiles ──
    ax_top = fig.add_axes([0.04, 0.67, 0.92, 0.17])
    declutter_ax(ax_top)
    ax_top.set_xlim(0, 1); ax_top.set_ylim(0, 1)
    ax_top.set_xticks([]); ax_top.set_yticks([])

    tiles = [
        (0.00, f'{s["rain_pct"]:.0f}%',  'OF MATCH DAYS\nSAW RAIN (>1mm)'),
        (0.25, f'{s["rain_upset_pct"]:.1f}%', 'UPSET RATE\nON RAINY DAYS'),
        (0.50, f'{s["dry_upset_pct"]:.1f}%', 'UPSET RATE\nON DRY DAYS'),
        (0.75, f'{s["hot_ret_pct"]:.1f}%', f'RETIREMENT RATE\nWHEN >35\u00b0C'),
    ]
    for x, big, label in tiles:
        # Subtle tile background
        rect = mpatches.FancyBboxPatch(
            (x + 0.005, 0.08), 0.22, 0.84, transform=ax_top.transAxes,
            boxstyle="round,pad=0.01", facecolor=t["PRIMARY_TEXT"], alpha=0.03,
            edgecolor='none'
        )
        ax_top.add_patch(rect)
        ax_top.text(x + 0.115, 0.65, big, fontsize=28, fontweight='bold',
                    ha='center', va='center', color=t["ACCENT"])
        ax_top.text(x + 0.115, 0.22, label, fontsize=7.5, ha='center',
                    va='center', color=t["MUTED_TEXT"], linespacing=1.5)

    # ── MIDDLE: Grand Slam rain bar chart ──
    ax_slam = fig.add_axes([0.04, 0.40, 0.42, 0.23])
    declutter_ax(ax_slam)

    slam_names = list(s['slam_rain'].index)
    slam_vals = list(s['slam_rain'].values)
    # Short display names
    short_names = [n.replace('Australian Open', 'AUS OPEN')
                    .replace('Roland Garros', 'ROLAND GARROS')
                    .replace('Wimbledon', 'WIMBLEDON')
                    .replace('US Open', 'US OPEN')
                   for n in slam_names]

    y_pos = np.arange(len(slam_names))
    colors = [t["ACCENT"] if i == 0 else t["BAR_COLOR"] for i in range(len(slam_names))]
    alphas = [0.9 if i == 0 else 0.5 for i in range(len(slam_names))]

    bars = ax_slam.barh(y_pos, slam_vals, height=0.55, color=colors, zorder=3)
    for bar, alpha in zip(bars, alphas):
        bar.set_alpha(alpha)

    ax_slam.set_yticks(y_pos)
    ax_slam.set_yticklabels(short_names, fontsize=8.5)
    ax_slam.invert_yaxis()
    ax_slam.set_xlim(0, max(slam_vals) * 1.4)
    ax_slam.set_xticks([])
    ax_slam.tick_params(axis='y', length=0, pad=8)

    for i, (v, label) in enumerate(zip(slam_vals, short_names)):
        col = t["ACCENT"] if i == 0 else t["MUTED_TEXT"]
        wt = 'bold' if i == 0 else 'normal'
        ax_slam.text(v + 0.15, i, f'{v:.1f} mm', va='center', fontsize=9,
                     fontweight=wt, color=col)
        ax_slam.get_yticklabels()[i].set_color(col)
        ax_slam.get_yticklabels()[i].set_fontweight(wt)

    ax_slam.text(0.0, 1.12, 'AVG PRECIPITATION BY GRAND SLAM',
                 transform=ax_slam.transAxes, fontsize=9, fontweight='bold',
                 color=t["MUTED_TEXT"])

    # ── MIDDLE RIGHT: Rain Queens ──
    ax_queens = fig.add_axes([0.55, 0.40, 0.41, 0.23])
    declutter_ax(ax_queens)
    ax_queens.set_xlim(0, 1); ax_queens.set_ylim(0, 1)
    ax_queens.set_xticks([]); ax_queens.set_yticks([])

    ax_queens.text(0.0, 0.95, 'MOST WINS ON RAINY DAYS', fontsize=9,
                   fontweight='bold', color=t["MUTED_TEXT"])
    ax_queens.text(0.0, 0.86, '(since 2000, >1mm precipitation)',
                   fontsize=7, color=t["MUTED_TEXT"], alpha=0.7)

    queens = s['rain_queens']
    for i, (name, wins) in enumerate(queens.items()):
        y = 0.72 - i * 0.155
        # Rank number
        ax_queens.text(0.0, y, f'{i+1}.', fontsize=11, fontweight='bold',
                       color=t["ACCENT"], va='center')
        ax_queens.text(0.06, y, name, fontsize=11,
                       fontweight='bold' if i == 0 else 'normal',
                       color=t["PRIMARY_TEXT"] if i == 0 else t["MUTED_TEXT"],
                       va='center')
        ax_queens.text(0.65, y, f'{wins}', fontsize=11, fontweight='bold',
                       color=t["ACCENT"] if i == 0 else t["MUTED_TEXT"],
                       va='center', ha='right')
        ax_queens.text(0.67, y, 'wins', fontsize=8,
                       color=t["MUTED_TEXT"], va='center', alpha=0.7)

    # ── BOTTOM: Temperature extremes highlight ──
    ax_bot = fig.add_axes([0.04, 0.10, 0.92, 0.26])
    declutter_ax(ax_bot)
    ax_bot.set_xlim(0, 1); ax_bot.set_ylim(0, 1)
    ax_bot.set_xticks([]); ax_bot.set_yticks([])

    # Left: Hot extreme
    rect_hot = mpatches.FancyBboxPatch(
        (0.0, 0.15), 0.47, 0.80, transform=ax_bot.transAxes,
        boxstyle="round,pad=0.01", facecolor='#CB5A36', alpha=0.06,
        edgecolor='none'
    )
    ax_bot.add_patch(rect_hot)
    ax_bot.plot([0.0, 0.0], [0.15, 0.95], color='#CB5A36', linewidth=3,
                transform=ax_bot.transAxes, solid_capstyle='butt')

    ax_bot.text(0.02, 0.82, 'HOTTEST MATCH DAY', fontsize=9,
                fontweight='bold', color='#CB5A36')
    ax_bot.text(0.02, 0.60, f'{s["hottest_temp"]:.1f}\u00b0C', fontsize=36,
                fontweight='bold', color=t["PRIMARY_TEXT"])
    ax_bot.text(0.20, 0.62, f'{s["hottest_tourney"]}  |  {s["hottest_year"]}',
                fontsize=10, color=t["MUTED_TEXT"], va='center')
    ax_bot.text(0.02, 0.32, f'Retirement rate jumps to {s["hot_ret_pct"]:.1f}%\n'
                f'on extreme heat days (vs {s["cool_ret_pct"]:.1f}% normally)',
                fontsize=8.5, color=t["MUTED_TEXT"], linespacing=1.5)

    # Right: Cold extreme
    rect_cold = mpatches.FancyBboxPatch(
        (0.53, 0.15), 0.47, 0.80, transform=ax_bot.transAxes,
        boxstyle="round,pad=0.01", facecolor=t["ACCENT"], alpha=0.04,
        edgecolor='none'
    )
    ax_bot.add_patch(rect_cold)
    ax_bot.plot([0.53, 0.53], [0.15, 0.95], color=t["ACCENT"], linewidth=3,
                transform=ax_bot.transAxes, solid_capstyle='butt')

    ax_bot.text(0.55, 0.82, 'COLDEST MATCH DAY', fontsize=9,
                fontweight='bold', color=t["ACCENT"])
    ax_bot.text(0.55, 0.60, f'{s["coldest_temp"]:.1f}\u00b0C', fontsize=36,
                fontweight='bold', color=t["PRIMARY_TEXT"])
    ax_bot.text(0.76, 0.62, f'{s["coldest_tourney"]}  |  {s["coldest_year"]}',
                fontsize=10, color=t["MUTED_TEXT"], va='center')

    # Rainy vs dry insight
    diff = s['rain_upset_pct'] - s['dry_upset_pct']
    direction = 'higher' if diff > 0 else 'lower'
    ax_bot.text(0.55, 0.32,
                f'Upset rate is {abs(diff):.1f}pp {direction} on rainy days.\n'
                f'3-set rate: {s["rain_3s_pct"]:.1f}% rain vs {s["dry_3s_pct"]:.1f}% dry.',
                fontsize=8.5, color=t["MUTED_TEXT"], linespacing=1.5)

    # Kicker
    add_kicker(ax_bot, 'Rain or shine.', t, x=0.02, y=-0.06)

    # ── Chrome ──
    add_accent_bar(fig, t)

    # Date stamp
    date_ax = fig.add_axes([0, 0, 1, 1], zorder=150)
    date_ax.set_xlim(0, 1); date_ax.set_ylim(0, 1); date_ax.axis('off')
    date_ax.text(0.97, 0.97, POST_DATE, fontsize=8,
                 color=t["MUTED_TEXT"], alpha=0.5, ha='right', va='top')

    out = OUTPUT_DIR / 'rain_delay_weather_stats.png'
    fig.savefig(out, dpi=DPI, facecolor=bg, edgecolor='none',
                bbox_inches='tight', pad_inches=0.3)
    plt.close(fig)
    stamp_logo(out, t)
    print(f'  Saved: {out}')
    return out


if __name__ == '__main__':
    print('Generating WTA Rain Delay Weather Stats card...\n')
    generate_rain_delay_card()
    print('\nDone!')

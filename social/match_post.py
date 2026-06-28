"""
WomensTennisTalk — Post Card Generator
One command → one fact-checked post card.

Usage:
    # Match result cards (during tournaments)
    python match_post.py "Sabalenka" --event "Indian Wells"
    python match_post.py "Gauff" --event "Miami" --round SF --theme hard_court
    python match_post.py "Swiatek" --event "Roland Garros" --force --theme roland_garros

    # Stat cards (any time)
    python match_post.py --stat no1                                  # #1 streak leaderboard
    python match_post.py --stat breakthrough "Mboko"                 # ranking milestone
    python match_post.py --stat preview --event "Miami"              # tournament preview
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import json
import os
import re
import sys
import argparse
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent))
from stats_engine import WTAStatsEngine
from styles import THEMES, EDITORIAL
from generate_posts import (
    CARD_W, CARD_H, DPI, LOGO_PATH, OUTPUT_DIR, POST_DATE,
    declutter_ax, apply_theme, load_logo, add_logo_watermark,
    add_accent_bar, add_kicker, add_date_stamp, stamp_logo,
)
from update import LIVE_DIR, scrape_tournament, TOURNAMENT_META

ROUND_ORDER = {'F': 0, 'SF': 1, 'QF': 2, 'R16': 3, 'R32': 4, 'R64': 5, 'R128': 6}


def event_to_key(event_name):
    return 'WTA' + event_name.replace(' ', '')


def find_match(matches, player_query, round_filter=None):
    q = player_query.lower()
    player_matches = [m for m in matches
                      if q in m['winner_name'].lower() or q in m['loser_name'].lower()]
    if not player_matches:
        return None
    if round_filter:
        filtered = [m for m in player_matches if m['round'] == round_filter]
        if filtered:
            return filtered[0]
    player_matches.sort(key=lambda m: ROUND_ORDER.get(m['round'], 99))
    return player_matches[0]


def compute_stats(engine, match):
    stats = {}
    stats['h2h'] = engine.h2h(match['winner_name'], match['loser_name'])
    stats['titles'] = engine.player_titles(match['winner_name'])
    stats['is_final'] = match['round'] == 'F'
    if stats['is_final']:
        stats['title_number'] = stats['titles']['count']

    streaks = engine.win_streaks(match['winner_name'])
    active = [s for s in streaks if s.get('is_active')]
    stats['win_streak'] = active[0]['length'] if active else 0

    stats['no1'] = engine.current_no1(reference_date=datetime.now().strftime('%Y-%m-%d'))

    score = match.get('score', '')
    sets = score.split()
    stats['comeback'] = False
    if len(sets) >= 2:
        try:
            parts = re.split(r'[-()]', sets[0])
            if int(parts[1]) > int(parts[0]):
                stats['comeback'] = True
        except (ValueError, IndexError):
            pass

    stats['saved_match_point'] = len(sets) >= 3 and '(' in sets[-1]
    return stats


def build_highlights(match, stats, event_name):
    highlights = []
    if stats.get('comeback'):
        if stats.get('saved_match_point') and stats['is_final']:
            highlights.append('Saved CHAMPIONSHIP POINT')
        elif stats.get('saved_match_point'):
            highlights.append('Saved MATCH POINT')
        else:
            highlights.append('Won from a SET DOWN')
    if stats['is_final']:
        n = stats.get('title_number', 0)
        suffix = {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10 if n % 100 not in (11, 12, 13) else 0, 'th')
        highlights.append(f'{n}{suffix} WTA TITLE')
    h2h = stats.get('h2h', {})
    if h2h.get('p1_wins', 0) + h2h.get('p2_wins', 0) > 1:
        highlights.append(f"H2H: {h2h['p1_wins']}-{h2h['p2_wins']}")
    if stats.get('win_streak', 0) >= 5:
        highlights.append(f"{stats['win_streak']}-match WIN STREAK")
    while len(highlights) < 3:
        no1 = stats.get('no1')
        if no1 and no1['player_name'] in match['winner_name']:
            highlights.append(f"{no1['weeks']} weeks at NO. 1")
            continue
        highlights.append(f'{event_name.upper()} {match["round"]}')
    return highlights[:3]


# ═════════════════════════════════════════════
# Card Generators
# ═════════════════════════════════════════════

def generate_match_card(match, stats, event_name, theme, year=2026):
    """Dynamic match result card."""
    t = apply_theme(theme)
    bg = t["NAVY_BG"]
    fig, ax = plt.subplots(figsize=(CARD_W, CARD_H), dpi=DPI)
    declutter_ax(ax)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xticks([]); ax.set_yticks([])

    round_names = {'F': 'FINAL', 'SF': 'SEMIFINAL', 'QF': 'QUARTERFINAL',
                   'R16': 'ROUND OF 16', 'R32': 'ROUND OF 32',
                   'R64': 'ROUND OF 64', 'R128': 'ROUND OF 128'}
    round_label = round_names.get(match['round'], match['round'])
    meta = TOURNAMENT_META.get(event_to_key(event_name))
    level = ''
    if meta:
        level = {'G': 'GRAND SLAM', 'PM': 'WTA 1000', 'P': 'WTA 500',
                 'I': 'WTA 250', 'F': 'WTA FINALS'}.get(meta[2], '')

    ax.plot(0.05, 0.89, 'o', color=t["SURFACE_COLOR"], markersize=5)
    ax.text(0.07, 0.89, f'{event_name.upper()} {year}   |   {level} {round_label}',
            fontsize=10, color=t["MUTED_TEXT"], fontweight='medium', va='center')

    winner_last = match['winner_name'].split()[-1].upper()
    loser_last = match['loser_name'].split()[-1].upper()
    ax.text(0.05, 0.78, winner_last, fontsize=22, fontweight='bold', color=t["ACCENT"])
    name_end = 0.05 + len(winner_last) * 0.023
    ax.text(name_end + 0.02, 0.785, match.get('winner_ioc', ''),
            fontsize=9, color=t["MUTED_TEXT"], va='center')
    ax.text(name_end + 0.06, 0.78, 'def.', fontsize=13, color=t["MUTED_TEXT"], va='baseline')
    ax.text(name_end + 0.11, 0.78, loser_last, fontsize=22, fontweight='bold', color=t["PRIMARY_TEXT"])

    x_pos = 0.05
    for s in match.get('score', '').split():
        if s in ('RET', 'W/O', 'DEF'):
            ax.text(x_pos, 0.48, s, fontsize=40, fontweight='bold', color=t["MUTED_TEXT"])
            x_pos += 0.15
        elif '(' in s:
            main, tb = s.split('(')[0], '(' + s.split('(')[1]
            ax.text(x_pos, 0.48, main, fontsize=85, fontweight='bold', color=t["PRIMARY_TEXT"])
            ax.text(x_pos + 0.20, 0.60, tb, fontsize=34, fontweight='bold', color=t["ACCENT"])
            x_pos += 0.28
        else:
            ax.text(x_pos, 0.48, s, fontsize=85, fontweight='bold', color=t["PRIMARY_TEXT"])
            x_pos += 0.23

    highlights = build_highlights(match, stats, event_name)
    pill_fg = (1, 1, 1, 0.07) if t.get("logo_invert") else (0, 0, 0, 0.06)
    pill_alpha = 0.03 if t.get("logo_invert") else 0.04
    for text, (x, w) in zip(highlights, [(0.05, 0.30), (0.37, 0.18), (0.57, 0.26)]):
        rect = mpatches.FancyBboxPatch((x, 0.255), w, 0.055, transform=ax.transAxes,
            boxstyle="round,pad=0.008", facecolor=t["PRIMARY_TEXT"], alpha=pill_alpha,
            edgecolor=t["PRIMARY_TEXT"], linewidth=0.5, zorder=3)
        rect.set_edgecolor(pill_fg)
        ax.add_patch(rect)
        ax.text(x + 0.012, 0.282, '\u2022  ' + text, fontsize=9.5,
                color=t["MUTED_TEXT"], fontweight='medium', va='center', transform=ax.transAxes)

    kicker = 'Champion.' if stats['is_final'] else 'Resilient.' if stats.get('comeback') else 'Dominant.' if stats.get('win_streak', 0) >= 10 else 'Clinical.'
    add_kicker(ax, kicker, t, x=0.05, y=0.07)
    add_accent_bar(fig, t); add_logo_watermark(fig, t); add_date_stamp(fig, t)

    safe = lambda s: re.sub(r'[^a-zA-Z0-9]', '_', s.lower())
    out = OUTPUT_DIR / f'match_{safe(match["winner_name"])}_{safe(event_name)}_{match["round"]}_{t["name"]}.png'
    fig.savefig(out, dpi=DPI, facecolor=bg, edgecolor='none'); plt.close(fig)
    stamp_logo(out, theme)
    return out


def generate_no1_card(engine, theme, reference_date=None, top_n=13):
    """Dynamic #1 streak leaderboard card."""
    t = apply_theme(theme)
    bg = t["NAVY_BG"]
    ref = reference_date or datetime.now().strftime('%Y-%m-%d')

    streaks = engine.consecutive_weeks_at_no1(top_n=top_n, reference_date=ref)
    active_streak = next((s for s in streaks if s.get('is_active')), None)
    if not active_streak:
        print("  No active #1 streak found")
        return None

    weeks = active_streak['weeks']
    player_name = active_streak['player_name']

    # Taller card for 13 bars — more breathing room
    fig = plt.figure(figsize=(CARD_W, 9.0), dpi=DPI)
    ax_left = fig.add_axes([0.06, 0.06, 0.18, 0.88])
    ax_right = fig.add_axes([0.46, 0.05, 0.50, 0.88])
    declutter_ax(ax_left); declutter_ax(ax_right)

    ax_left.set_xlim(0, 1); ax_left.set_ylim(0, 1)
    ax_left.set_xticks([]); ax_left.set_yticks([])

    ax_left.text(0.5, 0.92, '\u265B', fontsize=52, ha='center', va='center',
                 color=t["ACCENT"], alpha=0.55, fontfamily='DejaVu Sans')
    ax_left.text(0.5, 0.68, str(weeks), fontsize=150, fontweight='bold',
                 ha='center', va='center', color=t["ACCENT"])
    ax_left.text(0.5, 0.44, 'CONSECUTIVE\nWEEKS AT NO. 1',
                 fontsize=20, ha='center', va='center', color=t["MUTED_TEXT"],
                 linespacing=1.7, fontweight='medium')
    ax_left.text(0.5, 0.30, player_name.upper(),
                 fontsize=18, fontweight='bold', ha='center', va='center',
                 color=t["PRIMARY_TEXT"])
    ax_left.plot([1.20, 1.20], [0.05, 0.95], transform=ax_left.transAxes,
                 color=t["ACCENT"], alpha=0.1, linewidth=1, clip_on=False)
    add_kicker(ax_left, 'Untouchable.', t, x=0.05, y=0.06)

    # Bar chart
    chart_names = []
    chart_weeks = []
    chart_active = []
    # Players whose last name needs a first initial to avoid ambiguity
    DISAMBIGUATE = {'Williams', 'Evert'}
    for s in streaks:
        parts = s['player_name'].split()
        last = parts[-1]
        if last in DISAMBIGUATE and len(parts) > 1:
            name = f"{parts[0][0]}.{last}"
        else:
            name = last
        ioc = ''
        pid = s.get('player_id')
        if pid and hasattr(engine, 'players') and not engine.players.empty:
            row = engine.players[engine.players['player_id'] == pid]
            if not row.empty:
                ioc = str(row.iloc[0].get('ioc', ''))
        # Fallback: look up IOC by name for historical/wikipedia entries
        if (not ioc or ioc == 'nan') and hasattr(engine, 'matches'):
            name_matches = engine.matches[
                engine.matches['winner_name'] == s['player_name']]['winner_ioc'].dropna()
            if not name_matches.empty:
                ioc = str(name_matches.iloc[-1])
        label = f"{name} ({ioc})" if ioc and ioc != 'nan' else name
        chart_names.append(label)
        chart_weeks.append(s['weeks'])
        chart_active.append(s.get('is_active', False))

    y_pos = np.arange(len(chart_names))
    # Use a darker grey for inactive bars to contrast against light backgrounds
    bar_grey = '#504B47' if not t.get("logo_invert") else t["BAR_COLOR"]
    colors = [t["ACCENT"] if a else bar_grey for a in chart_active]
    alphas = [0.95 if a else 0.80 for a in chart_active]

    bars = ax_right.barh(y_pos, chart_weeks, height=0.55, color=colors, zorder=3)
    for bar, alpha in zip(bars, alphas):
        bar.set_alpha(alpha)

    ax_right.set_yticks(y_pos)
    ax_right.set_yticklabels(chart_names, fontsize=14, fontweight='medium')
    ax_right.set_xlim(0, max(chart_weeks) * 1.18)
    ax_right.set_xticks([]); ax_right.invert_yaxis()
    ax_right.tick_params(axis='y', length=0, pad=14)

    for i, label in enumerate(ax_right.get_yticklabels()):
        if chart_active[i]:
            label.set_color(t["ACCENT"]); label.set_fontweight('bold')
        else:
            label.set_color(t["MUTED_TEXT"])

    for i, (w, active) in enumerate(zip(chart_weeks, chart_active)):
        color = t["ACCENT"] if active else t["MUTED_TEXT"]
        weight = 'bold' if active else 'normal'
        suffix = '  ACTIVE' if active else ''
        ax_right.text(w + 3, i, f'{w}{suffix}', va='center', fontsize=14,
                      fontweight=weight, color=color)

    ax_right.text(0.0, 1.02, 'ALL-TIME CONSECUTIVE WEEKS AT NO. 1',
                  transform=ax_right.transAxes, fontsize=13, fontweight='bold',
                  color=t["MUTED_TEXT"])

    add_accent_bar(fig, t); add_logo_watermark(fig, t); add_date_stamp(fig, t)

    out = OUTPUT_DIR / f'stat_no1_{weeks}weeks_{t["name"]}.png'
    fig.savefig(out, dpi=DPI, facecolor=bg, edgecolor='none'); plt.close(fig)
    stamp_logo(out, theme)
    return out


def generate_breakthrough_card(engine, player_query, theme, live_rank=None):
    """Dynamic ranking breakthrough card."""
    t = apply_theme(theme)
    bg = t["NAVY_BG"]

    results = engine.find_player(player_query)
    if not results:
        print(f"  Player '{player_query}' not found")
        return None
    pid, full_name = results[0]

    # Get player info
    player_row = engine.players[engine.players['player_id'] == pid]
    ioc = str(player_row.iloc[0].get('ioc', '')) if not player_row.empty else ''
    country_names = {'CAN': 'CANADA', 'USA': 'UNITED STATES', 'GBR': 'GREAT BRITAIN',
                     'AUS': 'AUSTRALIA', 'FRA': 'FRANCE', 'GER': 'GERMANY',
                     'RUS': 'RUSSIA', 'ESP': 'SPAIN', 'ITA': 'ITALY', 'JPN': 'JAPAN',
                     'CHN': 'CHINA', 'POL': 'POLAND', 'CZE': 'CZECH REPUBLIC',
                     'BLR': 'BELARUS', 'KAZ': 'KAZAKHSTAN', 'UKR': 'UKRAINE',
                     'BEL': 'BELGIUM', 'SUI': 'SWITZERLAND', 'ROU': 'ROMANIA',
                     'NED': 'NETHERLANDS', 'BRA': 'BRAZIL', 'ARG': 'ARGENTINA',
                     'INA': 'INDONESIA', 'LAT': 'LATVIA', 'DEN': 'DENMARK'}
    country = country_names.get(ioc, ioc)

    # Get rank from live data or match data
    rank = live_rank
    if not rank:
        as_w = engine.matches[engine.matches['winner_id'] == pid]['winner_rank'].dropna()
        as_l = engine.matches[engine.matches['loser_id'] == pid]['loser_rank'].dropna()
        all_ranks = list(as_w) + list(as_l)
        rank = int(min(all_ranks)) if all_ranks else '?'

    # Country records for context
    country_recs = engine.country_records(ioc) if ioc and ioc != 'nan' else {}
    best_ranked = country_recs.get('highest_ranked', {})
    # Find previous best from this country
    prev_best = None
    for name, r in sorted(best_ranked.items(), key=lambda x: x[1]):
        if name != full_name and r <= 10:
            prev_best = (name, int(r))
            break

    # Player age
    dob = player_row.iloc[0].get('dob') if not player_row.empty else None
    age = None
    if dob and str(dob) != 'nan':
        try:
            dob_str = str(int(dob))
            birth = datetime.strptime(dob_str, '%Y%m%d')
            age = (datetime.now() - birth).days // 365
        except (ValueError, TypeError):
            pass

    fig = plt.figure(figsize=(CARD_W, CARD_H), dpi=DPI)
    ax_left = fig.add_axes([0.03, 0.08, 0.32, 0.84])
    ax_right = fig.add_axes([0.38, 0.08, 0.58, 0.84])
    declutter_ax(ax_left); declutter_ax(ax_right)

    ax_left.set_xlim(0, 1); ax_left.set_ylim(0, 1)
    ax_left.set_xticks([]); ax_left.set_yticks([])
    ax_left.text(0.5, 0.78, 'WTA RANK', fontsize=10, ha='center',
                 color=t["MUTED_TEXT"], fontweight='medium')
    ax_left.text(0.5, 0.44, str(rank), fontsize=200, fontweight='bold',
                 ha='center', va='center', color=t["ACCENT"])
    add_kicker(ax_left, 'Breakthrough.', t, x=0.12, y=0.02)

    ax_right.set_xlim(0, 1); ax_right.set_ylim(0, 1)
    ax_right.set_xticks([]); ax_right.set_yticks([])
    ax_right.text(0.05, 0.88, full_name.upper(),
                  fontsize=30, fontweight='bold', color=t["PRIMARY_TEXT"])
    ax_right.plot(0.05, 0.78, 'o', color=t["ACCENT"], markersize=7,
                  markeredgecolor=t["PRIMARY_TEXT"], markeredgewidth=1.5)
    ax_right.text(0.08, 0.78, country, fontsize=12, color=t["MUTED_TEXT"], va='center')

    if prev_best:
        ax_right.text(0.05, 0.60, f'First {country.title()} woman to\nreach the WTA Top 10 since',
                      fontsize=19, color=t["PRIMARY_TEXT"], fontfamily='serif', linespacing=1.5)
        ax_right.text(0.05, 0.44, f'{prev_best[0]} (peak #{prev_best[1]})',
                      fontsize=19, color=t["ACCENT"], fontfamily='serif', fontstyle='italic')
    else:
        ax_right.text(0.05, 0.55, f'Career-high WTA ranking',
                      fontsize=19, color=t["PRIMARY_TEXT"], fontfamily='serif')

    if age:
        rect = mpatches.FancyBboxPatch(
            (0.04, 0.24), 0.60, 0.10, transform=ax_right.transAxes,
            boxstyle="square,pad=0.01", facecolor=t["ACCENT"], alpha=0.04,
            edgecolor='none', zorder=3)
        ax_right.add_patch(rect)
        ax_right.plot([0.04, 0.04], [0.24, 0.34], color=t["ACCENT_DIM"], linewidth=2.5,
                      transform=ax_right.transAxes, solid_capstyle='butt')
        ax_right.text(0.07, 0.29, str(age), fontsize=28, fontweight='bold',
                      color=t["ACCENT"], va='center')
        ax_right.text(0.15, 0.29, 'YEARS OLD', fontsize=9.5,
                      color=t["MUTED_TEXT"], va='center')

    add_accent_bar(fig, t); add_logo_watermark(fig, t); add_date_stamp(fig, t)

    safe = re.sub(r'[^a-zA-Z0-9]', '_', full_name.lower())
    out = OUTPUT_DIR / f'breakthrough_{safe}_{t["name"]}.png'
    fig.savefig(out, dpi=DPI, facecolor=bg, edgecolor='none'); plt.close(fig)
    stamp_logo(out, theme)
    return out


def generate_preview_card(engine, event_name, theme, year=2026):
    """Tournament preview card — editorial magazine layout."""
    t = apply_theme(theme)
    bg = t["NAVY_BG"]
    meta = TOURNAMENT_META.get(event_to_key(event_name))
    display_name = meta[0] if meta else event_name
    surface = meta[1] if meta else 'Hard'
    level = meta[2] if meta else 'PM'
    level_name = {'G': 'GRAND SLAM', 'PM': 'WTA 1000', 'P': 'WTA 500',
                  'I': 'WTA 250', 'F': 'WTA FINALS'}.get(level, '')

    # Get recent champions and title leaders
    history = engine.tournament_history(event_name)
    recent = history.get('recent_finals', [])[:6] if not isinstance(history, dict) or 'error' not in history else []
    most_titles = history.get('most_titles', {}) if not isinstance(history, dict) or 'error' not in history else {}

    fig = plt.figure(figsize=(CARD_W, 8.5), dpi=DPI)

    # Left panel: tournament name + meta
    ax_left = fig.add_axes([0.03, 0.06, 0.38, 0.88])
    # Right panel: data columns
    ax_right = fig.add_axes([0.46, 0.06, 0.50, 0.88])
    declutter_ax(ax_left); declutter_ax(ax_right)

    ax_left.set_xlim(0, 1); ax_left.set_ylim(0, 1)
    ax_left.set_xticks([]); ax_left.set_yticks([])
    ax_right.set_xlim(0, 1); ax_right.set_ylim(0, 1)
    ax_right.set_xticks([]); ax_right.set_yticks([])

    # -- LEFT: Tournament identity --
    # Tournament logo (if available)
    tourney_key = event_to_key(event_name)
    logo_map = {
        'WTAMiami': Path(__file__).parent.parent / 'pngwing.com.png',
    }
    tourney_logo = logo_map.get(tourney_key)
    if tourney_logo and tourney_logo.exists():
        from matplotlib.offsetbox import OffsetImage, AnnotationBbox
        import matplotlib.image as mpimg
        tlogo = mpimg.imread(str(tourney_logo))
        imagebox = OffsetImage(tlogo, zoom=0.28)
        ab = AnnotationBbox(imagebox, (0.45, 0.90), frameon=False,
                            xycoords=ax_left.transAxes)
        ax_left.add_artist(ab)
    else:
        ax_left.text(0.08, 0.93, level_name, fontsize=16, color=t["ACCENT"],
                     fontweight='bold')
    ax_left.text(0.08, 0.64, display_name.upper().replace(' ', '\n'),
                 fontsize=58, fontweight='bold', color=t["PRIMARY_TEXT"],
                 linespacing=0.85, va='center')
    ax_left.text(0.08, 0.44, str(year), fontsize=90, fontweight='bold',
                 color=t["ACCENT"], alpha=0.15)

    # Level + surface label
    ax_left.text(0.08, 0.36, f'{level_name}: {surface.upper()} COURT',
                 fontsize=14, fontweight='bold', color=t["MUTED_TEXT"])
    ax_left.plot([0.08, 0.92], [0.34, 0.34], color=t["ACCENT"],
                 alpha=0.35, linewidth=1.5, transform=ax_left.transAxes)

    # Defending champion — editorial callout with accent dash
    if recent:
        defending = recent[0].get('winner_name', '?')
        ax_left.plot([0.08, 0.92], [0.28, 0.28], color=t["ACCENT"],
                     alpha=0.2, linewidth=0.7, transform=ax_left.transAxes)
        ax_left.text(0.08, 0.23, 'DEFENDING CHAMPION',
                     fontsize=13, color=t["MUTED_TEXT"], fontweight='bold',
                     va='center', transform=ax_left.transAxes)
        ax_left.text(0.08, 0.17, defending.upper(),
                     fontsize=22, color=t["ACCENT"], fontweight='bold',
                     va='center', transform=ax_left.transAxes)

    add_kicker(ax_left, 'Game on.', t, x=0.08, y=0.01)

    # Divider between panels
    ax_left.plot([1.02, 1.02], [0.05, 0.95], transform=ax_left.transAxes,
                 color=t["ACCENT"], alpha=0.12, linewidth=1, clip_on=False)

    # -- RIGHT: Data columns --
    # Recent champions header
    ax_right.text(0.02, 0.93, 'RECENT CHAMPIONS', fontsize=15,
                  color=t["MUTED_TEXT"], fontweight='bold')
    ax_right.plot([0.02, 0.48], [0.905, 0.905], color=t["ACCENT"],
                  alpha=0.25, linewidth=0.7, transform=ax_right.transAxes)

    y = 0.85
    for final in recent[:6]:
        winner = final.get('winner_name', '?')
        yr = str(final.get('tourney_date', ''))[:4]
        ax_right.text(0.02, y, yr, fontsize=20, color=t["ACCENT"], fontweight='bold')
        ax_right.text(0.14, y, winner, fontsize=20, color=t["PRIMARY_TEXT"])
        y -= 0.09

    # Most titles header
    ax_right.text(0.55, 0.93, 'MOST TITLES (2+)', fontsize=15,
                  color=t["MUTED_TEXT"], fontweight='bold')
    ax_right.plot([0.55, 0.98], [0.905, 0.905], color=t["ACCENT"],
                  alpha=0.25, linewidth=0.7, transform=ax_right.transAxes)

    y2 = 0.85
    titles_shown = 0
    for name, count in list(most_titles.items()):
        if int(count) < 2 or titles_shown >= 10:
            break
        # Use last name (+ first initial if needed) to fit more entries
        parts = name.split()
        short = parts[-1] if len(parts) > 1 else name
        # Disambiguate common last names
        if short in ('Williams',) and len(parts) > 1:
            short = f'{parts[0][0]}.{short}'
        ax_right.text(0.55, y2, str(int(count)), fontsize=18,
                      color=t["ACCENT"], fontweight='bold')
        ax_right.text(0.63, y2, short, fontsize=16, color=t["PRIMARY_TEXT"])
        y2 -= 0.075
        titles_shown += 1

    add_accent_bar(fig, t); add_logo_watermark(fig, t); add_date_stamp(fig, t)

    safe = re.sub(r'[^a-zA-Z0-9]', '_', event_name.lower())
    out = OUTPUT_DIR / f'preview_{safe}_{t["name"]}.png'
    fig.savefig(out, dpi=DPI, facecolor=bg, edgecolor='none'); plt.close(fig)
    stamp_logo(out, theme)
    return out


# ═════════════════════════════════════════════
# CLI
# ═════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description='Generate post cards for WomensTennisTalk')
    parser.add_argument('player', nargs='?', default=None,
                        help='Player name (for match/breakthrough cards)')
    parser.add_argument('--event', default=None,
                        help='Tournament name (e.g., "Indian Wells")')
    parser.add_argument('--round', dest='round_filter', default=None,
                        help='Specific round (F, SF, QF, R16, R32)')
    parser.add_argument('--stat', default=None,
                        choices=['no1', 'breakthrough', 'preview'],
                        help='Stat card type instead of match card')
    parser.add_argument('--rank', type=int, default=None,
                        help='Override rank for breakthrough card')
    parser.add_argument('--theme', default='editorial',
                        help=f'Theme: {", ".join(THEMES.keys())}')
    parser.add_argument('--year', type=int, default=2026)
    parser.add_argument('--force', action='store_true',
                        help='Re-scrape tournament results')
    args = parser.parse_args()

    theme = THEMES.get(args.theme, EDITORIAL)
    engine = WTAStatsEngine(verbose=False)

    # ── Stat cards ──
    if args.stat == 'no1':
        print("Generating #1 streak card...")
        out = generate_no1_card(engine, theme)
        if out:
            print(f"  Saved: {out}")
        return

    if args.stat == 'breakthrough':
        if not args.player:
            print("ERROR: --stat breakthrough requires a player name")
            sys.exit(1)
        print(f"Generating breakthrough card for {args.player}...")
        out = generate_breakthrough_card(engine, args.player, theme, live_rank=args.rank)
        if out:
            print(f"  Saved: {out}")
        return

    if args.stat == 'preview':
        if not args.event:
            print("ERROR: --stat preview requires --event")
            sys.exit(1)
        print(f"Generating preview card for {args.event}...")
        out = generate_preview_card(engine, args.event, theme, args.year)
        if out:
            print(f"  Saved: {out}")
        return

    # ── Match cards ──
    if not args.player or not args.event:
        print("ERROR: Match cards require a player name and --event")
        print("  python match_post.py \"Sabalenka\" --event \"Indian Wells\"")
        print("  python match_post.py --stat no1")
        print("  python match_post.py --stat breakthrough \"Mboko\" --rank 9")
        print("  python match_post.py --stat preview --event \"Miami\"")
        sys.exit(1)

    tournament_key = event_to_key(args.event)
    cache_file = LIVE_DIR / f'{tournament_key}_{args.year}_results.json'

    if cache_file.exists() and not args.force:
        matches = json.loads(cache_file.read_text())
    else:
        if not os.environ.get('FIRECRAWL_API_KEY'):
            print("ERROR: No cached results and FIRECRAWL_API_KEY not set")
            sys.exit(1)
        matches = scrape_tournament(engine, tournament_key, args.year, force=True)
        if not matches:
            print("ERROR: Could not get tournament results")
            sys.exit(1)

    match = find_match(matches, args.player, args.round_filter)
    if not match:
        all_players = sorted(set(m['winner_name'] for m in matches) | set(m['loser_name'] for m in matches))
        print(f"ERROR: No match for '{args.player}' in {args.event}")
        print(f"  Players: {all_players}")
        sys.exit(1)

    print(f"  {match['winner_name']} d. {match['loser_name']}  {match['score']}  ({match['round']})")
    stats = compute_stats(engine, match)
    out = generate_match_card(match, stats, args.event, theme, args.year)
    print(f"  Saved: {out}")


if __name__ == '__main__':
    main()

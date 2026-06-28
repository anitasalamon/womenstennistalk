"""
WomensTennisTalk — Chart Style Themes
Each theme maps to a Grand Slam surface. Apply with plt.rcParams.update(THEME).
"""

import matplotlib.pyplot as plt

# ═══════════════════════════════════════════
# "HARD COURT" — Default dark navy (Australian Open / Indian Wells)
# ═══════════════════════════════════════════

HARD_COURT = {
    "name": "hard_court",
    "NAVY_BG": "#0C1824",
    "PRIMARY_TEXT": "#FFFFFF",
    "MUTED_TEXT": "#A0AAB5",
    "ACCENT": "#D4AF37",       # Gold
    "ACCENT_LIGHT": "#E8C95A",
    "ACCENT_DIM": "#A68A2A",
    "BAR_COLOR": "#4A6583",    # Muted blue
    "SURFACE_COLOR": "#3D5A80",

    "style": {
        "figure.facecolor": "#0C1824",
        "axes.facecolor": "#0C1824",
        "savefig.facecolor": "#0C1824",
        "savefig.edgecolor": "#0C1824",
        "font.family": "sans-serif",
        "font.sans-serif": ["Montserrat", "Liberation Sans", "Noto Sans", "DejaVu Sans"],
        "text.color": "#FFFFFF",
        "axes.labelcolor": "#A0AAB5",
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.titlepad": 20,
        "xtick.color": "#A0AAB5",
        "ytick.color": "#A0AAB5",
        "xtick.bottom": False,
        "ytick.left": False,
        "axes.grid": False,
        "grid.color": "#1F3045",
        "grid.alpha": 0.5,
        "axes.prop_cycle": plt.cycler('color', ["#4A6583", "#D4AF37", "#FFFFFF"]),
        "lines.linewidth": 2.5,
        "patch.edgecolor": "#0C1824",
        "patch.linewidth": 0.5,
    },
    "logo_invert": True,  # Invert logo for dark backgrounds
}

# ═══════════════════════════════════════════
# "ROLAND GARROS" — Warm clay dark
# ═══════════════════════════════════════════

ROLAND_GARROS = {
    "name": "roland_garros",
    "NAVY_BG": "#1C1C1E",
    "PRIMARY_TEXT": "#F5F5F5",
    "MUTED_TEXT": "#A8A8A2",
    "ACCENT": "#CB5A36",        # Terracotta
    "ACCENT_LIGHT": "#E07A56",
    "ACCENT_DIM": "#9A4228",
    "BAR_COLOR": "#A8A8A2",     # Subtle tan
    "SURFACE_COLOR": "#CB5A36",

    "style": {
        "figure.facecolor": "#1C1C1E",
        "axes.facecolor": "#1C1C1E",
        "savefig.facecolor": "#1C1C1E",
        "savefig.edgecolor": "#1C1C1E",
        "font.family": "sans-serif",
        "font.sans-serif": ["Montserrat", "Liberation Sans", "Noto Sans", "DejaVu Sans"],
        "text.color": "#F5F5F5",
        "axes.labelcolor": "#A8A8A2",
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.titlepad": 20,
        "xtick.color": "#A8A8A2",
        "ytick.color": "#A8A8A2",
        "xtick.bottom": False,
        "ytick.left": False,
        "axes.grid": False,
        "grid.color": "#2E2E30",
        "grid.alpha": 0.5,
        "axes.prop_cycle": plt.cycler('color', ["#A8A8A2", "#CB5A36", "#F5F5F5"]),
        "lines.linewidth": 2.5,
        "patch.edgecolor": "#1C1C1E",
        "patch.linewidth": 0.5,
    },
    "logo_invert": True,
}

# ═══════════════════════════════════════════
# "WIMBLEDON" — Light mode, classic green
# ═══════════════════════════════════════════

WIMBLEDON = {
    "name": "wimbledon",
    "NAVY_BG": "#F5F5F7",
    "PRIMARY_TEXT": "#1D1D1F",
    "MUTED_TEXT": "#86868B",
    "ACCENT": "#006B3F",        # Wimbledon green
    "ACCENT_LIGHT": "#1A8A5A",
    "ACCENT_DIM": "#004D2C",
    "BAR_COLOR": "#86868B",     # Muted grey
    "SURFACE_COLOR": "#006B3F",

    "style": {
        "figure.facecolor": "#F5F5F7",
        "axes.facecolor": "#F5F5F7",
        "savefig.facecolor": "#F5F5F7",
        "savefig.edgecolor": "#F5F5F7",
        "font.family": "sans-serif",
        "font.sans-serif": ["Montserrat", "Liberation Sans", "Noto Sans", "DejaVu Sans"],
        "text.color": "#1D1D1F",
        "axes.labelcolor": "#86868B",
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.titlepad": 20,
        "xtick.color": "#86868B",
        "ytick.color": "#86868B",
        "xtick.bottom": False,
        "ytick.left": False,
        "axes.grid": False,
        "grid.color": "#E0E0E0",
        "grid.alpha": 0.5,
        "axes.prop_cycle": plt.cycler('color', ["#86868B", "#006B3F", "#1D1D1F"]),
        "lines.linewidth": 2.5,
        "patch.edgecolor": "#F5F5F7",
        "patch.linewidth": 0.5,
    },
    "logo_invert": False,  # Dark logo on light background
}

# ═══════════════════════════════════════════
# "US OPEN" — Night session, electric blue
# ═══════════════════════════════════════════

US_OPEN = {
    "name": "us_open",
    "NAVY_BG": "#000000",
    "PRIMARY_TEXT": "#FFFFFF",
    "MUTED_TEXT": "#4A4A4A",
    "ACCENT": "#007AFF",        # Electric blue
    "ACCENT_LIGHT": "#3D9AFF",
    "ACCENT_DIM": "#0058CC",
    "BAR_COLOR": "#4A4A4A",     # Steel grey
    "SURFACE_COLOR": "#007AFF",

    "style": {
        "figure.facecolor": "#000000",
        "axes.facecolor": "#000000",
        "savefig.facecolor": "#000000",
        "savefig.edgecolor": "#000000",
        "font.family": "sans-serif",
        "font.sans-serif": ["Montserrat", "Liberation Sans", "Noto Sans", "DejaVu Sans"],
        "text.color": "#FFFFFF",
        "axes.labelcolor": "#4A4A4A",
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.titlepad": 20,
        "xtick.color": "#4A4A4A",
        "ytick.color": "#4A4A4A",
        "xtick.bottom": False,
        "ytick.left": False,
        "axes.grid": False,
        "grid.color": "#1A1A1A",
        "grid.alpha": 0.5,
        "axes.prop_cycle": plt.cycler('color', ["#4A4A4A", "#007AFF", "#FFFFFF"]),
        "lines.linewidth": 2.5,
        "patch.edgecolor": "#000000",
        "patch.linewidth": 0.5,
    },
    "logo_invert": True,
}

# ═══════════════════════════════════════════
# "SPACE GREY PRO" — Apple-inspired warm dark
# ═══════════════════════════════════════════

SPACE_GREY = {
    "name": "space_grey",
    "NAVY_BG": "#1C1C1E",
    "PRIMARY_TEXT": "#FFFFFF",
    "MUTED_TEXT": "#8E8E93",
    "ACCENT": "#5AC8FA",        # iOS light blue
    "ACCENT_LIGHT": "#7AD4FB",
    "ACCENT_DIM": "#3AAFDF",
    "BAR_COLOR": "#8E8E93",
    "SURFACE_COLOR": "#5AC8FA",

    "style": {
        "figure.facecolor": "#1C1C1E",
        "axes.facecolor": "#1C1C1E",
        "savefig.facecolor": "#1C1C1E",
        "savefig.edgecolor": "#1C1C1E",
        "font.family": "sans-serif",
        "font.sans-serif": ["Montserrat", "Liberation Sans", "Noto Sans", "DejaVu Sans"],
        "text.color": "#FFFFFF",
        "axes.labelcolor": "#8E8E93",
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.titlepad": 20,
        "xtick.color": "#8E8E93",
        "ytick.color": "#8E8E93",
        "xtick.bottom": False,
        "ytick.left": False,
        "axes.grid": False,
        "grid.color": "#2C2C2E",
        "grid.alpha": 0.5,
        "axes.prop_cycle": plt.cycler('color', ["#8E8E93", "#5AC8FA", "#FFFFFF"]),
        "lines.linewidth": 2.5,
        "patch.edgecolor": "#1C1C1E",
        "patch.linewidth": 0.5,
    },
    "logo_invert": True,
}

# ═══════════════════════════════════════════
# "EDITORIAL PRINT" — Warm paper, ink-like
# ═══════════════════════════════════════════

EDITORIAL = {
    "name": "editorial",
    "NAVY_BG": "#F6F4F0",
    "PRIMARY_TEXT": "#222222",
    "MUTED_TEXT": "#757575",
    "ACCENT": "#9B3922",        # Deep editorial red
    "ACCENT_LIGHT": "#B84D35",
    "ACCENT_DIM": "#7A2D1A",
    "BAR_COLOR": "#D1CFC9",    # Warm grey
    "SURFACE_COLOR": "#9B3922",

    "style": {
        "figure.facecolor": "#F6F4F0",
        "axes.facecolor": "#F6F4F0",
        "savefig.facecolor": "#F6F4F0",
        "savefig.edgecolor": "#F6F4F0",
        "font.family": "sans-serif",
        "font.sans-serif": ["Montserrat", "Liberation Sans", "Noto Sans", "DejaVu Sans"],
        "text.color": "#222222",
        "axes.labelcolor": "#757575",
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.titlepad": 20,
        "xtick.color": "#757575",
        "ytick.color": "#757575",
        "xtick.bottom": False,
        "ytick.left": False,
        "axes.grid": False,
        "grid.color": "#E0DED8",
        "grid.alpha": 0.5,
        "axes.prop_cycle": plt.cycler('color', ["#D1CFC9", "#9B3922", "#222222"]),
        "lines.linewidth": 2.5,
        "patch.edgecolor": "#F6F4F0",
        "patch.linewidth": 0.5,
    },
    "logo_invert": False,
}

# ═══════════════════════════════════════════
# "ALPINE SLATE" — Cool dark with teal accent
# ═══════════════════════════════════════════

ALPINE_SLATE = {
    "name": "alpine_slate",
    "NAVY_BG": "#252A34",
    "PRIMARY_TEXT": "#EAEAEA",
    "MUTED_TEXT": "#90949C",
    "ACCENT": "#08D9D6",        # Bright teal
    "ACCENT_LIGHT": "#3AE5E3",
    "ACCENT_DIM": "#06ABA9",
    "BAR_COLOR": "#4E5461",
    "SURFACE_COLOR": "#08D9D6",

    "style": {
        "figure.facecolor": "#252A34",
        "axes.facecolor": "#252A34",
        "savefig.facecolor": "#252A34",
        "savefig.edgecolor": "#252A34",
        "font.family": "sans-serif",
        "font.sans-serif": ["Montserrat", "Liberation Sans", "Noto Sans", "DejaVu Sans"],
        "text.color": "#EAEAEA",
        "axes.labelcolor": "#90949C",
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.titlepad": 20,
        "xtick.color": "#90949C",
        "ytick.color": "#90949C",
        "xtick.bottom": False,
        "ytick.left": False,
        "axes.grid": False,
        "grid.color": "#333842",
        "grid.alpha": 0.5,
        "axes.prop_cycle": plt.cycler('color', ["#4E5461", "#08D9D6", "#EAEAEA"]),
        "lines.linewidth": 2.5,
        "patch.edgecolor": "#252A34",
        "patch.linewidth": 0.5,
    },
    "logo_invert": True,
}

# ═══════════════════════════════════════════
# Theme registry
# ═══════════════════════════════════════════

THEMES = {
    "hard_court": HARD_COURT,
    "roland_garros": ROLAND_GARROS,
    "wimbledon": WIMBLEDON,
    "us_open": US_OPEN,
    "space_grey": SPACE_GREY,
    "editorial": EDITORIAL,
    "alpine_slate": ALPINE_SLATE,
}

# Project research code; see LICENSE and provenance/source_map.csv.
"""Stage 17B-R readability-only reflow of the frozen four-panel Figure 1.

The established Stage 17B drawing functions supply every scientific object,
label, and relation. This version only enlarges text and redistributes the
existing objects vertically, keeping the original 15.2-in native width and
the 5.396-in manuscript insertion width. No raster artwork is introduced.
"""
from __future__ import annotations
import os
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle
import figure1_framework_stage17b as prior
OUT = Path(__file__).resolve().parents[2] / 'outputs' / 'figures' / 'stage17b_r'
STEM = 'Figure1'
DESIGN_IN = (15.2, 8.1)
FINAL_WIDTH_IN = 5.396
TEXT_SCALE = 1.21

def txt(ax, x, y, label, *, size=14.5, color=prior.INK, weight='normal', ha='left', va='center', rotation=0):
    """One print-size scale for all labels, including formerly dense labels."""
    return ax.text(x, y, label, fontsize=size * TEXT_SCALE, color=color, fontweight=weight, ha=ha, va=va, rotation=rotation, linespacing=1.08)

def _move_panel_contents(ax, start, offset):
    """Reposition anchors, not glyph/icon shapes; retain arrows' endpoints."""
    for item in ax.texts[start[0]:]:
        x, y = item.get_position()
        y_new = y + offset(y)
        if item.get_text() == 'Dynamic\nWorld':
            x -= 5
        elif item.get_text() == 'ESRI land\ncover':
            x += 8
        elif item.get_text() == 'GHSL\ncontext':
            x += 4
        elif item.get_text() == 'Target vectors':
            item.set_text('Target\nvectors')
            y_new += 10
        elif item.get_text() == 'Risk estimate':
            y_new -= 10
        elif item.get_text() == 'No target labels at inference':
            item.set_text('No target labels\nat inference')
            x = 820
            y_new -= 10
        item.set_position((x, y_new))
    for item in ax.lines[start[1]:]:
        y = list(item.get_ydata())
        item.set_ydata([v + offset(v) for v in y])
    for item in ax.patches[start[2]:]:
        if isinstance(item, Circle):
            x, y = item.center
            item.center = (x, y + offset(y))
        elif isinstance(item, Rectangle):
            x, y = item.get_xy()
            y_new = y + offset(y + item.get_height() / 2)
            if x == 793 and item.get_width() == 91:
                y_new -= 6
                item.set_height(58)
            elif x == 875 and item.get_width() == 112:
                y_new -= 4
                item.set_height(64)
            elif x == 1005 and item.get_width() == 120:
                y_new -= 8
                item.set_height(64)
            item.set_xy((x, y_new))
        elif isinstance(item, Polygon):
            points = item.get_xy().copy()
            dy = offset(float(points[:, 1].mean()))
            points[:, 1] += dy
            item.set_xy(points)
        elif isinstance(item, FancyArrowPatch):
            a, b = item._posA_posB
            item.set_positions((a[0], a[1] + offset(a[1])), (b[0], b[1] + offset(b[1])))
        else:
            raise TypeError(f'Unexpected Figure 1 patch: {type(item)!r}')

def _draw_reflowed(ax, draw, offset):
    start = (len(ax.texts), len(ax.lines), len(ax.patches))
    draw(ax)
    _move_panel_contents(ax, start, offset)

def _benchmark_offset(y):
    if y >= 550:
        return 60
    if y >= 375:
        return 30
    return 0

def _transfer_offset(y):
    if y >= 525:
        return 60
    if y >= 185:
        return 30
    return 0

def directed_transfer(ax):
    """Same source/target matrix, with wider horizontal cell spacing."""
    prior.panel_header(ax, 377, '(b)', 'Directed transfer')
    for x, y, label in [(398, 628, 'Shenzhen'), (545, 628, 'Kunming'), (398, 581, 'Wuhan'), (545, 581, "Xi'an"), (398, 534, 'Beijing')]:
        ax.add_patch(Circle((x, y), 11, facecolor='white', edgecolor=prior.DEV, linewidth=1.4, linestyle='solid'))
        txt(ax, x + 21, y, label, size=14)
    txt(ax, 532, 500, 'Target', size=15, ha='center', weight='bold')
    txt(ax, 380, 360, 'Source', size=14.5, ha='center', rotation=90)
    abbreviations = ['SZ', 'KM', 'WH', 'XA', 'BJ']
    x0, y0, step_x, step_y = (431, 270, 42, 38)
    for j, code in enumerate(abbreviations):
        txt(ax, x0 + step_x * j + 17, 476, code, size=14, ha='center')
    for i, code in enumerate(abbreviations):
        y = y0 + step_y * (4 - i)
        txt(ax, 411, y + 17, code, size=14, ha='center')
        for j in range(5):
            x = x0 + step_x * j
            diagonal = i == j
            ax.add_patch(Rectangle((x, y), 34, 34, facecolor='#DDE4E6' if diagonal else prior.DEV_PALE if (i + j) % 2 else 'white', edgecolor='#87949C', linewidth=0.8))
            if diagonal:
                ax.add_patch(Circle((x + 17, y + 17), 3.5, color=prior.MUTED))
            else:
                prior.arrow(ax, x + 9, y + 17, x + 25, y + 17, color=prior.DEV, width=0.9, head=5)
    txt(ax, 452, 245, 'Diagonal: same-city', size=14, color=prior.MUTED)
    txt(ax, 452, 215, 'Off-diagonal: transfer', size=14, color=prior.MUTED)
    prior.rule(ax, 527, 197, 527, 185, color=prior.MUTED)
    prior.arrow(ax, 527, 185, 527, 173)
    txt(ax, 527, 154, 'Target-normalized gap', size=15, weight='bold', ha='center')
    txt(ax, 527, 125, 'same-city − transfer', size=14, ha='center', color=prior.MUTED)

def _diagnosis_offset(y):
    if y >= 528:
        return 60
    if y > 337:
        return 30
    return -20

def _external_offset(y):
    if y >= 532:
        return 60
    if y >= 465:
        return 30
    return 0

def build():
    OUT.mkdir(parents=True, exist_ok=True)
    prior.txt = txt
    fig = plt.figure(figsize=DESIGN_IN, dpi=300, facecolor='white')
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 1520)
    ax.set_ylim(20, 830)
    ax.set_aspect('equal')
    ax.axis('off')
    for x in (356, 684, 1148):
        prior.rule(ax, x, 108, x, 728, color='#E0E5E7', width=0.8, z=0)
    for x1, x2 in ((45, 344), (369, 672), (696, 1136), (1160, 1480)):
        prior.rule(ax, x1, 746, x2, 746, color=prior.DEV if x1 < 1140 else prior.EXT, width=1.3)
    for x1, x2 in ((344, 369), (672, 696), (1136, 1160)):
        prior.arrow(ax, x1, 746, x2, 746, width=1.0, head=8)
    _draw_reflowed(ax, prior.benchmark, _benchmark_offset)
    _draw_reflowed(ax, directed_transfer, _transfer_offset)
    _draw_reflowed(ax, prior.diagnosis_and_mitigation, _diagnosis_offset)
    _draw_reflowed(ax, prior.external_evaluation, _external_offset)
    prior.legend(ax)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = [t for t in ax.texts if t.get_text().strip()]
    overlaps = []
    for i, left in enumerate(texts):
        a = left.get_window_extent(renderer)
        for right in texts[i + 1:]:
            b = right.get_window_extent(renderer)
            if a.overlaps(b):
                x_overlap = min(a.x1, b.x1) - max(a.x0, b.x0)
                y_overlap = min(a.y1, b.y1) - max(a.y0, b.y0)
                if x_overlap > 0.8 and y_overlap > 0.8:
                    overlaps.append((left.get_text(), right.get_text(), round(x_overlap, 2), round(y_overlap, 2)))
    canvas = fig.bbox
    clipped = [t.get_text() for t in texts if (box := t.get_window_extent(renderer)).x0 < canvas.x0 or box.y0 < canvas.y0 or box.x1 > canvas.x1 or (box.y1 > canvas.y1)]
    print('TEXT_OVERLAPS', overlaps)
    print('TEXT_CLIPPED', clipped)
    if overlaps or clipped:
        raise RuntimeError('Figure 1 readability audit failed')
    fig.savefig(OUT / f'{STEM}.svg', format='svg', facecolor='white')
    fig.savefig(OUT / f'{STEM}.pdf', format='pdf', facecolor='white')
    fig.savefig(OUT / f'{STEM}.png', format='png', dpi=300, facecolor='white')
    plt.close(fig)
if __name__ == '__main__':
    build()

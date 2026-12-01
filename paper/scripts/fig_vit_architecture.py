import math
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyBboxPatch, FancyArrowPatch, Circle, Rectangle

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})

EDGE = '#D9822B'; FACE = '#FFFFFF'; SIDE = '#FBE3CC'; TOP = '#FDF0E3'
CLS_C = '#F4B183'
HEAD = '#4F81BD'; HEAD_FACE = '#EAF1FA'

fig, ax = plt.subplots(figsize=(14, 7.4))
ax.set_xlim(0, 140); ax.set_ylim(-5, 68); ax.axis('off')
BASE = 36
SY = BASE - 3.6          # quota dei simboli (sotto le frecce)


def box3d(x, h, w, d, edge=EDGE, face=FACE, side=SIDE, top=TOP, grid=0):
    y0 = BASE - h / 2
    dx, dy = d * 0.75, d * 0.55
    front = [(x, y0), (x + w, y0), (x + w, y0 + h), (x, y0 + h)]
    topf = [(x, y0 + h), (x + w, y0 + h), (x + w + dx, y0 + h + dy), (x + dx, y0 + h + dy)]
    sidef = [(x + w, y0), (x + w + dx, y0 + dy), (x + w + dx, y0 + h + dy), (x + w, y0 + h)]
    for pts, fc in [(sidef, side), (topf, top), (front, face)]:
        ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=edge, lw=1.1))
    if grid:   # griglia delle patch sulla faccia laterale (l'immagine vista "di lato")
        for k in range(1, grid):
            t = k / grid
            ax.plot([x + w + dx * t, x + w + dx * t], [y0 + dy * t, y0 + h + dy * t], color=edge, lw=0.5, alpha=0.7)
            ax.plot([x + w, x + w + dx], [y0 + h * t, y0 + h * t + dy], color=edge, lw=0.5, alpha=0.7)
    return x + w + dx, y0 + h + dy


def tokens(x, h=24, w=3.0, n=12, cls=False, edge=EDGE):
    """Matrice token x embedding: rettangolo diviso in righe (token)."""
    y0 = BASE - h / 2
    ax.add_patch(Rectangle((x, y0), w, h, fc='white', ec=edge, lw=1.1))
    step = h / n
    for k in range(1, n):
        ax.plot([x, x + w], [y0 + k * step] * 2, color=edge, lw=0.5, alpha=0.7)
    if cls:
        ax.add_patch(Rectangle((x, y0 + h - step), w, step, fc=CLS_C, ec=edge, lw=1.1))
    return x + w, y0 + h


def arrow(x1, x2, y=BASE, color=EDGE):
    ax.add_patch(FancyArrowPatch((x1, y), (x2, y), arrowstyle='-|>', mutation_scale=9, color=color, lw=0.9, alpha=0.85))


def sym_patch(cx, cy=SY, s=1.5):
    ax.add_patch(Rectangle((cx - s, cy - s), 2 * s, 2 * s, fc='white', ec='black', lw=1.1, zorder=5))
    for t in (-s / 3, s / 3):
        ax.plot([cx + t, cx + t], [cy - s, cy + s], color='black', lw=0.6, zorder=6)
        ax.plot([cx - s, cx + s], [cy + t, cy + t], color='black', lw=0.6, zorder=6)


def sym_box(cx, letter, cy=SY, s=1.4):
    ax.add_patch(Rectangle((cx - s, cy - s), 2 * s, 2 * s, fc='white', ec='black', lw=1.1, zorder=5))
    ax.text(cx, cy, letter, ha='center', va='center', fontsize=8, fontweight='bold', zorder=6)


def sym_plus(cx, cy=SY, r=1.5):
    ax.add_patch(Circle((cx, cy), r, fc='white', ec='black', lw=1.1, zorder=5))
    ax.plot([cx - r * 0.6, cx + r * 0.6], [cy, cy], color='black', lw=1.1, zorder=6)
    ax.plot([cx, cx], [cy - r * 0.6, cy + r * 0.6], color='black', lw=1.1, zorder=6)


def sym_transformer(cx, cy=SY, s=1.7):
    ax.add_patch(Polygon([(cx - s, cy), (cx, cy + s), (cx + s, cy), (cx, cy - s)], closed=True,
                         fc='white', ec='black', lw=1.1, zorder=5))
    ax.plot([cx - s * 0.55, cx + s * 0.55], [cy, cy], color='black', lw=0.9, zorder=6)


def sym_linear(cx, cy=SY, s=1.5):
    ax.add_patch(Polygon([(cx - s * 0.8, cy - s), (cx + s, cy), (cx - s * 0.8, cy + s)], closed=True,
                         fc='white', ec='black', lw=1.1, zorder=5))


def label(x, y, t, **kw):
    ax.text(x, y, t, ha='center', va='bottom', fontsize=10, **kw)


# ---------------- banner ----------------
ax.add_patch(FancyBboxPatch((2, 62.6), 112, 3.6, boxstyle='round,pad=0.25,rounding_size=0.6', fc='#F9D9B5', ec=EDGE, lw=1))
ax.text(58, 64.4, 'ViT (da zero)', ha='center', va='center', fontsize=14, fontweight='bold')
ax.text(2, 59.4, 'Nota: le dimensioni sono ' + r'$\it{altezza\ \times\ larghezza\ \times\ canali}$'
        + '  oppure  ' + r'$\it{n.\ token\ \times\ dimensione\ embedding}$', fontsize=10, va='center')

# ---------------- input e patch embedding ----------------
x = 3
r, top = box3d(x, 23, 1.2, 8.7, edge='#7F7F7F', side='#EDEDED', top='#F5F5F5', grid=4)
label((x + r) / 2, top + 1.6, '224×224×3')
arrow(r + 0.2, r + 6.6); sym_patch(r + 3.4)
ax.text(r + 3.4, 17.0, r'$k_s$ = [16,16]', ha='center', fontsize=9.5)
ax.text(r + 3.4, 14.2, 's = 16', ha='center', fontsize=9.5)
ax.text(r + 3.4, 11.4, 'd = 192', ha='center', fontsize=9.5)

x = r + 7
r, top = box3d(x, 8.7, 7.4, 3.3)
label((x + r) / 2, top + 1.6, '14×14×192')
arrow(r + 0.2, r + 6.6); sym_box(r + 3.4, 'F')

# sequenza di token
x = r + 7
r, top = tokens(x)
label(x + 1.5, top + 1.6, '196×192')
arrow(r + 0.2, r + 6.6); sym_plus(r + 3.4)
ax.text(r + 3.4, 17.0, '[CLS]', ha='center', fontsize=9.5)
ax.text(r + 3.4, 14.2, '+ pos. emb.', ha='center', fontsize=9.5)

x = r + 7
r, top = tokens(x, n=13, cls=True)
label(x + 1.5, top + 1.6, '197×192')

# ---------------- encoder Transformer x 8 ----------------
rx0 = r + 3.2
arrow(r + 0.2, r + 7.6)
xs = r + 3.9
sym_transformer(xs)
x = r + 8
mats = []
r1, _ = tokens(x, n=13, cls=True); mats.append(x)
arrow(r1 + 0.2, r1 + 6.6); sym_transformer(r1 + 3.4)
x2 = r1 + 7
r2, _ = tokens(x2, n=13, cls=True)
ax.text(r2 + 3.4, BASE, '· · ·', ha='center', va='center', fontsize=14, color=EDGE)
arrow(r2 + 6.0, r2 + 12.2); sym_transformer(r2 + 9.0)
x3 = r2 + 12.6
r3, top3 = tokens(x3, n=13, cls=True)
label(x3 + 1.5, top3 + 1.6, '197×192')
# riquadro tratteggiato + parentesi "x 8"
ax.add_patch(FancyBboxPatch((rx0, BASE - 15.5), r3 - rx0 + 1.6, 33.5, boxstyle='round,pad=0.2,rounding_size=1.2',
                            fc='none', ec='#7F7F7F', lw=0.9, ls=(0, (4, 3))))
ax.text((rx0 + r3 + 1.6) / 2, BASE + 18.9, 'Transformer encoder  × 8 layer', ha='center', va='bottom', fontsize=10.5,
        fontweight='bold', color='#7F3F00')
cxm = (rx0 + r3 + 1.6) / 2
ax.text(cxm, 17.0, 'h = 6 teste,  d = 192', ha='center', fontsize=9.5)
ax.text(cxm, 14.2, r'$d_{mlp}$ = 768 (GELU)', ha='center', fontsize=9.5)
ax.text(cxm, 11.4, 'pre-norm, dropout 0.1', ha='center', fontsize=9.5)

# ---------------- classificazione ----------------
r = r3 + 1.8
arrow(r + 0.2, r + 6.4, color='#7F7F7F'); sym_box(r + 3.3, 'C')
vx, vw, vh = r + 7, 1.6, 12
ax.add_patch(Rectangle((vx, BASE - vh / 2), vw, vh, fc=CLS_C, ec=HEAD, lw=1.1))
label(vx + vw / 2, BASE + vh / 2 + 1.2, '192')
ax.text(r + 3.3, 17.0, 'token [CLS]', ha='center', fontsize=9.5)

lx = vx + vw + 7
arrow(vx + vw + 0.3, lx - 0.4, color=HEAD); sym_linear(vx + vw + 3.4)
ax.add_patch(Rectangle((lx, BASE - 4.5), 1.6, 9, fc=HEAD_FACE, ec=HEAD, lw=1.1))
label(lx + 0.8, BASE + vh / 2 + 1.2, '8')

cx0 = lx + 1.6 + 3.2
arrow(lx + 1.9, cx0 - 0.3, color=HEAD)
ax.add_patch(FancyBboxPatch((cx0, BASE - 13), 15.5, 26, boxstyle='round,pad=0.2,rounding_size=0.8', fc=HEAD_FACE, ec=HEAD, lw=1))
ax.text(cx0 + 7.75, BASE + 10.6, 'Softmax', ha='center', va='center', fontsize=10.5, fontweight='bold', color='#1F3864')
classes = ['basophil', 'eosinophil', 'erythroblast', 'immature gran.', 'lymphocyte', 'monocyte', 'neutrophil', 'platelet']
for i, c in enumerate(classes):
    ax.text(cx0 + 1.2, BASE + 7.2 - i * 2.75, f'{i}  {c}', ha='left', va='center', fontsize=8.6, color='#1F3864')

# ---------------- legenda ----------------
def chip(x, y, w, text, fc='white'):
    ax.add_patch(FancyBboxPatch((x, y - 1.1), w, 2.2, boxstyle='round,pad=0.05,rounding_size=0.3', fc=fc, ec='#7F7F7F', lw=0.8))
    ax.text(x + w / 2, y, text, ha='center', va='center', fontsize=8.6)
    return x + w

def legend_row(y, symbol, name, items, x0=3.6, namew=14):
    symbol(x0, y)
    ax.add_patch(FancyBboxPatch((x0 + 2.6, y - 1.15), namew, 2.3, boxstyle='round,pad=0.05,rounding_size=0.3',
                                fc='white', ec='black', lw=1))
    ax.text(x0 + 2.6 + namew / 2, y, name, ha='center', va='center', fontsize=9, fontweight='bold')
    xx = x0 + 2.6 + namew + 1.8
    for k, (w, t, fc) in enumerate(items):
        if k:
            ax.add_patch(FancyArrowPatch((xx - 1.3, y), (xx - 0.2, y), arrowstyle='-|>', mutation_scale=6, color='#7F7F7F', lw=0.7))
        xx = chip(xx, y, w, t, fc) + 1.5
    return xx

LN = '#FCE4D6'; ATT = '#FFF2CC'
legend_row(7.6, lambda x, y: sym_patch(x, y, s=1.1), 'PATCH EMBED:',
           [(24.5, r'Conv, $k_s$ = 16×16, stride 16 (d filtri)', 'white')])
legend_row(7.6, lambda x, y: sym_box(x, 'F', y, s=1.05), 'FLATTEN:', [(18, '14×14 → 196 token', 'white')], x0=63)
legend_row(4.2, lambda x, y: sym_plus(x, y, r=1.1), 'TOKEN:',
           [(12, '+ token [CLS]', CLS_C), (17, '+ positional embedding', 'white'), (9, 'Dropout', 'white')])
legend_row(4.2, lambda x, y: sym_box(x, 'C', y, s=1.05), 'SELEZIONE:', [(18, 'solo il token [CLS]', CLS_C)], x0=91)
legend_row(0.8, lambda x, y: sym_transformer(x, y, s=1.2), 'TRANSFORMER:',
           [(10, 'LayerNorm', LN), (22, 'Multi-head self-attention (h)', ATT), (8.5, '+ residuo', 'white'),
            (10, 'LayerNorm', LN), (20, r'MLP d→$d_{mlp}$→d, GELU', 'white'), (8.5, '+ residuo', 'white')])
legend_row(-2.6, lambda x, y: sym_linear(x, y, s=1.1), 'CLASSIFIER:',
           [(10, 'LayerNorm', LN), (11, 'Linear layer', 'white'), (8, 'Softmax', 'white')])
ax.text(137, -2.6, 'd = dim. embedding,  h = n. teste,  s = stride', ha='right', va='center', fontsize=9, style='italic', color='#555555')

plt.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.05)
fig.savefig('latex/figures/fig_vit_architecture.pdf', bbox_inches='tight')
print('ok')

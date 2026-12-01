import math
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})

EDGE = '#C0504D'      # rosso tenue come nel paper (tensori)
FACE = '#FFFFFF'
SIDE = '#F6DEDC'
TOP = '#FBEDEC'
HEAD = '#4F81BD'      # blu per la parte di classificazione
HEAD_FACE = '#EAF1FA'

fig, ax = plt.subplots(figsize=(14, 6.6))
ax.set_xlim(0, 140); ax.set_ylim(0, 66); ax.axis('off')
BASE = 36          # linea centrale verticale dei tensori


def box3d(x, h, w, d, edge=EDGE, face=FACE, side=SIDE, top=TOP, lw=1.1):
    """Parallelepipedo: faccia frontale w x h centrata su BASE, profondità d (in diagonale)."""
    y0 = BASE - h / 2
    dx, dy = d * 0.75, d * 0.55
    front = [(x, y0), (x + w, y0), (x + w, y0 + h), (x, y0 + h)]
    topf = [(x, y0 + h), (x + w, y0 + h), (x + w + dx, y0 + h + dy), (x + dx, y0 + h + dy)]
    sidef = [(x + w, y0), (x + w + dx, y0 + dy), (x + w + dx, y0 + h + dy), (x + w, y0 + h)]
    for pts, fc in [(sidef, side), (topf, top), (front, face)]:
        ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=edge, lw=lw, joinstyle='round'))
    return x + w + dx, y0 + h + dy      # bordo destro, cima


def arrow(x1, x2, y=BASE, color=EDGE):
    ax.add_patch(FancyArrowPatch((x1, y), (x2, y), arrowstyle='-|>', mutation_scale=9,
                                 color=color, lw=0.9, alpha=0.8))


def encoder_symbol(cx, cy=BASE - 3.6, s=1.6, color='black'):
    """Pentagono 'a casetta' che punta a destra (come il simbolo ENCODER del paper)."""
    pts = [(cx - s, cy - s), (cx + 0.2 * s, cy - s), (cx + s, cy), (cx + 0.2 * s, cy + s), (cx - s, cy + s)]
    ax.add_patch(Polygon(pts, closed=True, fc='white', ec=color, lw=1.1, zorder=5))


def gap_symbol(cx, cy=BASE - 3.6, s=1.5):
    ax.add_patch(Polygon([(cx - s, cy - s), (cx + s, cy - s), (cx + s, cy + s), (cx - s, cy + s)],
                         closed=True, fc='white', ec='black', lw=1.1, zorder=5))
    ax.text(cx, cy, 'G', ha='center', va='center', fontsize=8, fontweight='bold', zorder=6)


def linear_symbol(cx, cy=BASE - 3.6, s=1.5, color='black'):
    ax.add_patch(Polygon([(cx - s * 0.8, cy - s), (cx + s, cy), (cx - s * 0.8, cy + s)],
                         closed=True, fc='white', ec=color, lw=1.1, zorder=5))


# ---------------- banner ----------------
ax.add_patch(FancyBboxPatch((2, 60.5), 112, 3.6, boxstyle='round,pad=0.25,rounding_size=0.6',
                            fc='#F2C9C6', ec=EDGE, lw=1))
ax.text(58, 62.3, 'CNN (da zero)', ha='center', va='center', fontsize=14, fontweight='bold')
ax.text(2, 57.6, 'Nota: le dimensioni sono ' + r'$\it{altezza\ \times\ larghezza\ \times\ canali}$', fontsize=10, va='center')

# ---------------- tensori ----------------
# (etichetta, lato spaziale, canali)
tensors = [('224×224×3', 224, 3), ('112×112×32', 112, 32), ('56×56×64', 56, 64),
           ('28×28×128', 28, 128), ('14×14×256', 14, 256), ('7×7×384', 7, 384)]
H = lambda s: 5 + 3.7 * math.log2(s / 7)          # altezza faccia ~ log della risoluzione
W = lambda c: 1.2 + 0.45 * math.sqrt(c)            # spessore ~ sqrt dei canali

x = 3
rights, centers = [], []
for i, (lab, s, c) in enumerate(tensors):
    h, w = H(s), W(c)
    d = h * 0.38
    if i == 0:
        w = 1.2
        r, top = box3d(x, h, w, d, edge='#7F7F7F', face='white', side='#EDEDED', top='#F5F5F5')
    else:
        r, top = box3d(x, h, w, d)
    ax.text((x + r) / 2, top + 1.6, lab, ha='center', va='bottom', fontsize=10)
    centers.append((x + r) / 2)
    rights.append(r)
    if i < len(tensors) - 1:
        gap = 7.0
        arrow(r + 0.2, r + gap - 0.4)
        encoder_symbol(r + gap / 2 - 0.2)
        x = r + gap
    else:
        x = r

# parametri sotto gli encoder
enc_x = [(rights[i] + (rights[i] + 7.0)) / 2 - 0.2 for i in range(5)]
filt = [32, 64, 128, 256, 384]
for i, cx in enumerate(enc_x):
    ax.text(cx, 17.0, r'$k_s$ = [3,3]', ha='center', fontsize=9.5)
    ax.text(cx, 14.2, r'$m_p$ = [2,2]', ha='center', fontsize=9.5)
    ax.text(cx, 11.4, f'f = {filt[i]}', ha='center', fontsize=9.5)

# ---------------- testa di classificazione ----------------
x0 = x + 1.5
arrow(x0 - 1.2, x0 + 5.6, color='#7F7F7F')
gap_symbol(x0 + 2.2)

# vettore 384 (GAP)
vx, vw, vh = x0 + 6, 1.6, 24
ax.add_patch(Polygon([(vx, BASE - vh / 2), (vx + vw, BASE - vh / 2), (vx + vw, BASE + vh / 2), (vx, BASE + vh / 2)],
                     closed=True, fc=HEAD_FACE, ec=HEAD, lw=1.1))
ax.text(vx + vw / 2, BASE + vh / 2 + 1.2, '384', ha='center', va='bottom', fontsize=10)

# dropout + linear -> 8
lx = vx + vw + 7
arrow(vx + vw + 0.3, lx - 0.4, color=HEAD)
linear_symbol(vx + vw + 3.4, color='black')
ow, oh = 1.6, 9
ax.add_patch(Polygon([(lx, BASE - oh / 2), (lx + ow, BASE - oh / 2), (lx + ow, BASE + oh / 2), (lx, BASE + oh / 2)],
                     closed=True, fc=HEAD_FACE, ec=HEAD, lw=1.1))
ax.text(lx + ow / 2, BASE + vh / 2 + 1.2, '8', ha='center', va='bottom', fontsize=10)
ax.text(vx + vw + 3.4, 17.0, 'p = 0.3', ha='center', fontsize=9.5)

# output: classi
cx0 = lx + ow + 3.2
arrow(lx + ow + 0.3, cx0 - 0.3, color=HEAD)
ax.add_patch(FancyBboxPatch((cx0, BASE - 13), 15.5, 26, boxstyle='round,pad=0.2,rounding_size=0.8',
                            fc=HEAD_FACE, ec=HEAD, lw=1))
ax.text(cx0 + 7.75, BASE + 10.6, 'Softmax', ha='center', va='center', fontsize=10.5, fontweight='bold', color='#1F3864')
classes = ['basophil', 'eosinophil', 'erythroblast', 'immature gran.', 'lymphocyte', 'monocyte', 'neutrophil', 'platelet']
for i, c in enumerate(classes):
    ax.text(cx0 + 1.2, BASE + 7.2 - i * 2.75, f'{i}  {c}', ha='left', va='center', fontsize=8.6, color='#1F3864')

# ---------------- legenda ----------------
def chip(x, y, w, text, fc='white'):
    ax.add_patch(FancyBboxPatch((x, y - 1.1), w, 2.2, boxstyle='round,pad=0.05,rounding_size=0.3',
                                fc=fc, ec='#7F7F7F', lw=0.8))
    ax.text(x + w / 2, y, text, ha='center', va='center', fontsize=8.6)
    return x + w

def legend_row(y, symbol, name, items):
    symbol(3.6, y)
    ax.add_patch(FancyBboxPatch((6.2, y - 1.15), 11.5, 2.3, boxstyle='round,pad=0.05,rounding_size=0.3',
                                fc='white', ec='black', lw=1))
    ax.text(11.95, y, name, ha='center', va='center', fontsize=9, fontweight='bold')
    xx = 19.5
    for k, (w, t, fc) in enumerate(items):
        if k:
            ax.add_patch(FancyArrowPatch((xx - 1.3, y), (xx - 0.2, y), arrowstyle='-|>', mutation_scale=6,
                                         color='#7F7F7F', lw=0.7))
        xx = chip(xx, y, w, t, fc) + 1.5

BN = '#FCE4D6'
legend_row(6.0, lambda x, y: encoder_symbol(x, y, s=1.2), 'ENCODER:',
           [(14.5, r'Conv, $k_s$ = kernel size', 'white'), (8.5, 'Batch Norm', BN), (5.5, 'ReLU', 'white'),
            (14.5, r'Conv, $k_s$ = kernel size', 'white'), (8.5, 'Batch Norm', BN), (5.5, 'ReLU', 'white'),
            (16.5, r'MaxPool, $m_p$ = pool size', 'white'), (11, 'Dropout2d (0.1)', 'white')])
legend_row(2.2, lambda x, y: gap_symbol(x, y, s=1.15), 'GAP:',
           [(19, 'Global Average Pooling', 'white')])
lx2 = 46
linear_symbol(lx2 + 1.6, 2.2, s=1.15)
ax.add_patch(FancyBboxPatch((lx2 + 4.2, 1.05), 11.5, 2.3, boxstyle='round,pad=0.05,rounding_size=0.3',
                            fc='white', ec='black', lw=1))
ax.text(lx2 + 9.95, 2.2, 'CLASSIFIER:', ha='center', va='center', fontsize=9, fontweight='bold')
xx = lx2 + 17.5
for k, (w, t) in enumerate([(9.5, 'Dropout (p)'), (11, 'Linear layer'), (8, 'Softmax')]):
    if k:
        ax.add_patch(FancyArrowPatch((xx - 1.3, 2.2), (xx - 0.2, 2.2), arrowstyle='-|>', mutation_scale=6,
                                     color='#7F7F7F', lw=0.7))
    xx = chip(xx, 2.2, w, t) + 1.5
ax.text(136, 2.2, 'f = n. di filtri', ha='right', va='center', fontsize=9, style='italic', color='#555555')

plt.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.05)
fig.savefig('latex/figures/fig_cnn_architecture.pdf', bbox_inches='tight')
print('ok')

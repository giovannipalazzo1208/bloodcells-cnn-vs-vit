import math, io
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyBboxPatch, FancyArrowPatch, Circle, Rectangle
from PIL import Image

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
EDGE = '#C0504D'; FACE = '#FFFFFF'; SIDE = '#F6DEDC'; TOP = '#FBEDEC'
HOT_SIDE = '#E9A6A3'; HOT_TOP = '#F3C9C7'; HOT_FACE = '#FCE9E8'
HEAD = '#4F81BD'; HEAD_FACE = '#EAF1FA'; HEAD_HOT = '#BBD1EE'
VIOLET = '#5B3A8C'; BN = '#FCE4D6'
BASE = 36
XMAX = 156

# immagine reale di un neutrofilo (dalla figura del preprocessing: riga Reinhard + CLAHE, colonna "neutrophil")
src = Image.open('/home/claude/paper/nbx/img_c13_1.png').convert('RGB')
CELL = np.array(src.crop((1263 + 6, 464 + 6, 1455 - 6, 656 - 6)))

tensors = [('224×224×3', 224, 3), ('112×112×32', 112, 32), ('56×56×64', 56, 64),
           ('28×28×128', 28, 128), ('14×14×256', 14, 256), ('7×7×384', 7, 384)]
Hf = lambda s: 5 + 3.7 * math.log2(s / 7)
Wf = lambda c: 1.2 + 0.45 * math.sqrt(c)

CAPTIONS = [
    "Ingresso: l’immagine della cellula, 224×224 pixel × 3 canali (RGB), già preprocessata",
    "Blocco 1: 2 conv 3×3 (32 filtri) + BatchNorm + ReLU, max pooling 2×2  →  112×112×32",
    "Blocco 2: 2 conv 3×3 (64 filtri) + BatchNorm + ReLU, max pooling 2×2  →  56×56×64",
    "Blocco 3: 2 conv 3×3 (128 filtri) + BatchNorm + ReLU, max pooling 2×2  →  28×28×128",
    "Blocco 4: 2 conv 3×3 (256 filtri) + BatchNorm + ReLU, max pooling 2×2  →  14×14×256",
    "Blocco 5: 2 conv 3×3 (384 filtri) + BatchNorm + ReLU, max pooling 2×2  →  7×7×384",
    "Global average pooling: la media di ogni canale riassume la mappa 7×7  →  vettore da 384",
    "Classificatore: dropout (p = 0,3) + strato lineare 384 → 8 punteggi, uno per classe",
    "Softmax: i punteggi diventano probabilità  →  predizione: neutrophil (96%, valori illustrativi)",
]
CLASSES = ['basophil', 'eosinophil', 'erythroblast', 'immature gran.', 'lymphocyte', 'monocyte', 'neutrophil', 'platelet']
PROBS = [0.004, 0.003, 0.002, 0.021, 0.003, 0.006, 0.958, 0.003]   # esempio illustrativo
PRED = 6


def render(stage, t):
    """stage = elemento corrente (0..8); t in [0,1] = avanzamento del punto sulla freccia in ingresso."""
    fig, ax = plt.subplots(figsize=(15.6, 6.6), dpi=115)
    ax.set_xlim(0, XMAX); ax.set_ylim(0, 66); ax.axis('off')
    fig.patch.set_facecolor('white')

    def alpha_of(i):
        if i < stage: return 1.0
        if i == stage: return 0.3 + 0.7 * t
        return 0.22

    def box3d(x, h, w, d, i, edge=EDGE, face=FACE, side=SIDE, top=TOP):
        a = alpha_of(i); hot = (i == stage and t >= 1)
        y0 = BASE - h / 2; dx, dy = d * 0.75, d * 0.55
        front = [(x, y0), (x + w, y0), (x + w, y0 + h), (x, y0 + h)]
        topf = [(x, y0 + h), (x + w, y0 + h), (x + w + dx, y0 + h + dy), (x + dx, y0 + h + dy)]
        sidef = [(x + w, y0), (x + w + dx, y0 + dy), (x + w + dx, y0 + h + dy), (x + w, y0 + h)]
        if hot and i > 0: face, side, top = HOT_FACE, HOT_SIDE, HOT_TOP
        for pts, fc in [(sidef, side), (topf, top), (front, face)]:
            ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=edge, lw=2.2 if hot else 1.1, alpha=a, joinstyle='round'))
        return x + w + dx, y0 + h + dy, front

    def arrow(x1, x2, i, y=BASE, color=EDGE):
        a = 1.0 if i <= stage else 0.25
        ax.add_patch(FancyArrowPatch((x1, y), (x2, y), arrowstyle='-|>', mutation_scale=9, color=color, lw=0.9, alpha=0.8 * a))
        if i == stage and t < 1:
            px = x1 + (x2 - x1) * t
            ax.add_patch(Circle((px, y), 0.9, color=VIOLET, zorder=8))
            ax.add_patch(Circle((px, y), 1.6, color=VIOLET, alpha=0.25, zorder=7))

    def sym_alpha(i): return 1.0 if i <= stage else 0.25
    def sym_hot(i): return i == stage

    def encoder_symbol(cx, i, cy=BASE - 3.6, s=1.6):
        pts = [(cx - s, cy - s), (cx + 0.2 * s, cy - s), (cx + s, cy), (cx + 0.2 * s, cy + s), (cx - s, cy + s)]
        ax.add_patch(Polygon(pts, closed=True, fc='#E7DDF6' if sym_hot(i) else 'white', ec=VIOLET if sym_hot(i) else 'black',
                             lw=2 if sym_hot(i) else 1.1, zorder=5, alpha=sym_alpha(i)))

    # banner e didascalia dinamica
    ax.add_patch(FancyBboxPatch((2, 60.5), 120, 3.6, boxstyle='round,pad=0.25,rounding_size=0.6', fc='#F2C9C6', ec=EDGE, lw=1))
    ax.text(62, 62.3, 'CNN (da zero): flusso di un’immagine nella rete', ha='center', va='center', fontsize=14, fontweight='bold')
    ax.text(2, 57.3, f'Passo {stage + 1}/9 · ' + CAPTIONS[stage], fontsize=11.5, va='center', color=VIOLET, fontweight='bold')

    # tensori
    x = 3; rights = []
    for i, (lab, s, c) in enumerate(tensors):
        if i == 0:
            h = w = 16; d = 6
            r, top, front = box3d(x, h, w, d, 0, edge='#7F7F7F', face='white', side='#EDEDED', top='#F5F5F5')
            ax.imshow(CELL, extent=[x, x + w, BASE - h / 2, BASE + h / 2], zorder=3, alpha=alpha_of(0), aspect='auto')
            ax.add_patch(Rectangle((x, BASE - h / 2), w, h, fill=False, ec='#7F7F7F', lw=1.1, zorder=4, alpha=alpha_of(0)))
        else:
            h, w = Hf(s), Wf(c); d = h * 0.38
            r, top, _ = box3d(x, h, w, d, i)
        ax.text((x + r) / 2, top + 1.6, lab, ha='center', va='bottom', fontsize=10, alpha=max(alpha_of(i), 0.35),
                fontweight='bold' if i == stage else 'normal')
        rights.append(r)
        if i < len(tensors) - 1:
            gap = 7.0
            arrow(r + 0.2, r + gap - 0.4, i + 1)
            encoder_symbol(r + gap / 2 - 0.2, i + 1)
            filt = [32, 64, 128, 256, 384][i]
            for yy, txt in [(17.0, r'$k_s$ = [3,3]'), (14.2, r'$m_p$ = [2,2]'), (11.4, f'f = {filt}')]:
                ax.text(r + gap / 2 - 0.2, yy, txt, ha='center', fontsize=9.5, alpha=sym_alpha(i + 1),
                        color=VIOLET if sym_hot(i + 1) else 'black')
            x = r + gap
        else:
            x = r

    # GAP
    x0 = x + 1.5
    arrow(x0 - 1.2, x0 + 5.6, 6, color='#7F7F7F')
    s = 1.5; cy = BASE - 3.6; cxg = x0 + 2.2
    ax.add_patch(Polygon([(cxg - s, cy - s), (cxg + s, cy - s), (cxg + s, cy + s), (cxg - s, cy + s)], closed=True,
                         fc='#E7DDF6' if sym_hot(6) else 'white', ec=VIOLET if sym_hot(6) else 'black', lw=2 if sym_hot(6) else 1.1,
                         zorder=5, alpha=sym_alpha(6)))
    ax.text(cxg, cy, 'G', ha='center', va='center', fontsize=8, fontweight='bold', zorder=6, alpha=sym_alpha(6))
    vx, vw, vh = x0 + 6, 1.6, 24
    hot6 = stage == 6 and t >= 1
    ax.add_patch(Rectangle((vx, BASE - vh / 2), vw, vh, fc=HEAD_HOT if hot6 else HEAD_FACE, ec=HEAD, lw=2.2 if hot6 else 1.1, alpha=alpha_of(6)))
    ax.text(vx + vw / 2, BASE + vh / 2 + 1.2, '384', ha='center', va='bottom', fontsize=10, alpha=max(alpha_of(6), 0.35))

    # classificatore
    lx = vx + vw + 7
    arrow(vx + vw + 0.3, lx - 0.4, 7, color=HEAD)
    s = 1.5; cxl = vx + vw + 3.4
    ax.add_patch(Polygon([(cxl - s * 0.8, cy - s), (cxl + s, cy), (cxl - s * 0.8, cy + s)], closed=True,
                         fc='#E7DDF6' if sym_hot(7) else 'white', ec=VIOLET if sym_hot(7) else 'black', lw=2 if sym_hot(7) else 1.1,
                         zorder=5, alpha=sym_alpha(7)))
    ax.text(cxl, 17.0, 'p = 0.3', ha='center', fontsize=9.5, alpha=sym_alpha(7), color=VIOLET if sym_hot(7) else 'black')
    hot7 = stage == 7 and t >= 1
    ax.add_patch(Rectangle((lx, BASE - 4.5), 1.6, 9, fc=HEAD_HOT if hot7 else HEAD_FACE, ec=HEAD, lw=2.2 if hot7 else 1.1, alpha=alpha_of(7)))
    ax.text(lx + 0.8, BASE + vh / 2 + 1.2, '8', ha='center', va='bottom', fontsize=10, alpha=max(alpha_of(7), 0.35))

    # softmax con barre di probabilità
    cx0 = lx + 1.6 + 3.2; bw = 24
    arrow(lx + 1.9, cx0 - 0.3, 8, color=HEAD)
    a8 = alpha_of(8)
    ax.add_patch(FancyBboxPatch((cx0, BASE - 13), bw, 26, boxstyle='round,pad=0.2,rounding_size=0.8', fc=HEAD_FACE, ec=HEAD,
                                lw=2.2 if (stage == 8 and t >= 1) else 1, alpha=a8))
    ax.text(cx0 + bw / 2, BASE + 10.6, 'Softmax', ha='center', va='center', fontsize=10.5, fontweight='bold', color='#1F3864', alpha=a8)
    show_p = stage == 8 and t >= 1
    for i, c in enumerate(CLASSES):
        yy = BASE + 7.2 - i * 2.75
        win = show_p and i == PRED
        ax.text(cx0 + 1.0, yy, f'{i}  {c}', ha='left', va='center', fontsize=8.6, color=VIOLET if win else '#1F3864',
                fontweight='bold' if win else 'normal', alpha=a8)
        if show_p:
            L = 8.5 * PROBS[i]
            ax.add_patch(Rectangle((cx0 + 12.3, yy - 0.8), max(L, 0.15), 1.6, fc=VIOLET if win else '#9DB5DB', ec='none'))
            ax.text(cx0 + 12.3 + max(L, 0.15) + 0.4, yy, f'{PROBS[i] * 100:.0f}%' if PROBS[i] >= 0.01 else '<1%',
                    va='center', fontsize=7.8, color=VIOLET if win else '#1F3864', fontweight='bold' if win else 'normal')

    # legenda (riga attiva evidenziata)
    def chip(x, y, w, text, fc='white', hot=False):
        ax.add_patch(FancyBboxPatch((x, y - 1.1), w, 2.2, boxstyle='round,pad=0.05,rounding_size=0.3', fc=fc,
                                    ec=VIOLET if hot else '#7F7F7F', lw=1.6 if hot else 0.8))
        ax.text(x + w / 2, y, text, ha='center', va='center', fontsize=8.6)
        return x + w

    def legend_row(y, name, items, hot, x0=6.2):
        ax.add_patch(FancyBboxPatch((x0, y - 1.15), 11.5, 2.3, boxstyle='round,pad=0.05,rounding_size=0.3',
                                    fc='#E7DDF6' if hot else 'white', ec=VIOLET if hot else 'black', lw=1.6 if hot else 1))
        ax.text(x0 + 5.75, y, name, ha='center', va='center', fontsize=9, fontweight='bold', color=VIOLET if hot else 'black')
        xx = x0 + 13.3
        for k, (w, txt, fc) in enumerate(items):
            if k:
                ax.add_patch(FancyArrowPatch((xx - 1.3, y), (xx - 0.2, y), arrowstyle='-|>', mutation_scale=6, color='#7F7F7F', lw=0.7))
            xx = chip(xx, y, w, txt, fc, hot) + 1.5

    legend_row(6.0, 'ENCODER:', [(14.5, r'Conv, $k_s$ = kernel size', 'white'), (8.5, 'Batch Norm', BN), (5.5, 'ReLU', 'white'),
                                 (14.5, r'Conv, $k_s$ = kernel size', 'white'), (8.5, 'Batch Norm', BN), (5.5, 'ReLU', 'white'),
                                 (16.5, r'MaxPool, $m_p$ = pool size', 'white'), (11, 'Dropout2d (0.1)', 'white')], 1 <= stage <= 5)
    legend_row(2.2, 'GAP:', [(19, 'Global Average Pooling', 'white')], stage == 6)
    legend_row(2.2, 'CLASSIFIER:', [(9.5, 'Dropout (p)', 'white'), (11, 'Linear layer', 'white'), (8, 'Softmax', 'white')],
               stage in (7, 8), x0=50.2)

    plt.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.02)
    buf = io.BytesIO(); fig.savefig(buf, format='png', facecolor='white'); plt.close(fig)
    buf.seek(0); return Image.open(buf).convert('RGB')


frames, durs = [], []
MOVE = 7
for st in range(9):
    if st == 0:
        frames.append(render(0, 1.0)); durs.append(1800)
        continue
    for k in range(MOVE):
        frames.append(render(st, k / MOVE)); durs.append(70)
    frames.append(render(st, 1.0)); durs.append(1700 if st < 8 else 4000)

# palette comune per un GIF più leggero e senza sfarfallii
pal = frames[-1].quantize(colors=128, method=Image.MEDIANCUT)
q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
q[0].save('/home/claude/gif/cnn_flusso.gif', save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=True)
frames[-1].save('/home/claude/gif/ultimo_frame.png')
print(len(frames), 'frame', sum(durs) / 1000, 's')

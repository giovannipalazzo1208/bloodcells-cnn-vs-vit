import math, io
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyBboxPatch, FancyArrowPatch, Circle, Rectangle
from PIL import Image

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
EDGE = '#D9822B'; FACE = '#FFFFFF'; SIDE = '#FBE3CC'; TOP = '#FDF0E3'
HOT_FACE = '#FDEBD8'; HOT_SIDE = '#F5C08A'; HOT_TOP = '#F9D9B5'
CLS_C = '#F4B183'; CLS_HOT = '#E8853A'
HEAD = '#4F81BD'; HEAD_FACE = '#EAF1FA'; HEAD_HOT = '#BBD1EE'
VIOLET = '#5B3A8C'; LN = '#FCE4D6'; ATT = '#FFF2CC'
BASE = 36; SY = BASE - 3.6

src = Image.open('/home/claude/paper/nbx/img_c13_1.png').convert('RGB')
CELL = np.array(src.crop((1263 + 6, 464 + 6, 1455 - 6, 656 - 6)))

CAPTIONS = [
    "Ingresso: l’immagine della cellula (224×224×3) viene divisa in 14×14 = 196 patch da 16×16 pixel",
    "Patch embedding: conv 16×16, stride 16, 192 filtri: ogni patch diventa un vettore da 192  →  14×14×192",
    "Flatten: la griglia 14×14 diventa una sequenza di 196 token da 192 valori  →  196×192",
    "Token: si aggiunge [CLS] in testa e il positional embedding a ogni posizione  →  197×192",
    "Strato Transformer 1: LayerNorm → self-attention (6 teste) → residuo → LayerNorm → MLP → residuo",
    "Strato Transformer 2: ogni token, compreso [CLS], raccoglie informazione da tutti gli altri",
    "Strati da 3 a 8: la stessa operazione si ripete, le dimensioni restano 197×192",
    "Selezione: si tiene solo il token [CLS], che ora riassume l’intera immagine  →  vettore da 192",
    "Classificatore: LayerNorm + strato lineare 192 → 8 punteggi, uno per classe",
    "Softmax: i punteggi diventano probabilità  →  predizione: neutrophil (valori illustrativi)",
]
N_STAGES = len(CAPTIONS)
CLASSES = ['basophil', 'eosinophil', 'erythroblast', 'immature gran.', 'lymphocyte', 'monocyte', 'neutrophil', 'platelet']
PROBS = [0.005, 0.003, 0.004, 0.034, 0.004, 0.012, 0.935, 0.003]
PRED = 6


def render(stage, t):
    fig, ax = plt.subplots(figsize=(16.8, 7.4), dpi=110)
    fig.patch.set_facecolor('white'); ax.axis('off')

    def alpha_of(i):
        if i < stage: return 1.0
        if i == stage: return 0.3 + 0.7 * t
        return 0.22
    hot = lambda i: i == stage and t >= 1
    sa = lambda i: 1.0 if i <= stage else 0.25
    symfc = lambda i: '#E7DDF6' if i == stage else 'white'
    symec = lambda i: VIOLET if i == stage else 'black'
    symlw = lambda i: 2 if i == stage else 1.1

    def box3d(x, h, w, d, i, edge=EDGE, face=FACE, side=SIDE, top=TOP):
        a = alpha_of(i)
        if hot(i) and i > 0: face, side, top = HOT_FACE, HOT_SIDE, HOT_TOP
        y0 = BASE - h / 2; dx, dy = d * 0.75, d * 0.55
        front = [(x, y0), (x + w, y0), (x + w, y0 + h), (x, y0 + h)]
        topf = [(x, y0 + h), (x + w, y0 + h), (x + w + dx, y0 + h + dy), (x + dx, y0 + h + dy)]
        sidef = [(x + w, y0), (x + w + dx, y0 + dy), (x + w + dx, y0 + h + dy), (x + w, y0 + h)]
        for pts, fc in [(sidef, side), (topf, top), (front, face)]:
            ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=edge, lw=2.2 if hot(i) else 1.1, alpha=a))
        return x + w + dx, y0 + h + dy

    def tokens(x, i, h=24, w=3.0, n=12, cls=False, attn=False):
        a = alpha_of(i); y0 = BASE - h / 2; step = h / n
        ax.add_patch(Rectangle((x, y0), w, h, fc=HOT_FACE if hot(i) else 'white', ec=EDGE, lw=2.2 if hot(i) else 1.1, alpha=a))
        for k in range(1, n):
            ax.plot([x, x + w], [y0 + k * step] * 2, color=EDGE, lw=0.5, alpha=0.7 * a)
        if cls:
            ax.add_patch(Rectangle((x, y0 + h - step), w, step, fc=CLS_HOT if hot(i) else CLS_C, ec=EDGE, lw=1.1, alpha=a))
        if attn and hot(i):   # attenzione del token [CLS] verso gli altri token (archi a destra)
            rng = np.random.default_rng(i)
            ys = y0 + h - step / 2
            for k in range(1, n):
                yk = y0 + h - step * (k + 0.5); wgt = rng.uniform(0.15, 1.0)
                ax.annotate('', xy=(x + w, yk), xytext=(x + w, ys),
                            arrowprops=dict(arrowstyle='-', color=VIOLET, lw=0.6 + 2.2 * wgt, alpha=0.25 + 0.6 * wgt,
                                            connectionstyle=f'arc3,rad=-{0.35 + 0.02 * k}'))
        return x + w, y0 + h

    def arrow(x1, x2, i, y=BASE, color=EDGE):
        ax.add_patch(FancyArrowPatch((x1, y), (x2, y), arrowstyle='-|>', mutation_scale=9, color=color, lw=0.9,
                                     alpha=0.85 * (1.0 if i <= stage else 0.25)))
        if i == stage and t < 1:
            px = x1 + (x2 - x1) * t
            ax.add_patch(Circle((px, y), 0.9, color=VIOLET, zorder=8))
            ax.add_patch(Circle((px, y), 1.6, color=VIOLET, alpha=0.25, zorder=7))

    def sym_patch(cx, i, cy=SY, s=1.5):
        ax.add_patch(Rectangle((cx - s, cy - s), 2 * s, 2 * s, fc=symfc(i), ec=symec(i), lw=symlw(i), zorder=5, alpha=sa(i)))
        for q in (-s / 3, s / 3):
            ax.plot([cx + q, cx + q], [cy - s, cy + s], color=symec(i), lw=0.6, zorder=6, alpha=sa(i))
            ax.plot([cx - s, cx + s], [cy + q, cy + q], color=symec(i), lw=0.6, zorder=6, alpha=sa(i))

    def sym_box(cx, letter, i, cy=SY, s=1.4):
        ax.add_patch(Rectangle((cx - s, cy - s), 2 * s, 2 * s, fc=symfc(i), ec=symec(i), lw=symlw(i), zorder=5, alpha=sa(i)))
        ax.text(cx, cy, letter, ha='center', va='center', fontsize=8, fontweight='bold', zorder=6, alpha=sa(i), color=symec(i))

    def sym_plus(cx, i, cy=SY, r=1.5):
        ax.add_patch(Circle((cx, cy), r, fc=symfc(i), ec=symec(i), lw=symlw(i), zorder=5, alpha=sa(i)))
        ax.plot([cx - r * 0.6, cx + r * 0.6], [cy, cy], color=symec(i), lw=1.1, zorder=6, alpha=sa(i))
        ax.plot([cx, cx], [cy - r * 0.6, cy + r * 0.6], color=symec(i), lw=1.1, zorder=6, alpha=sa(i))

    def sym_tr(cx, i, cy=SY, s=1.7):
        ax.add_patch(Polygon([(cx - s, cy), (cx, cy + s), (cx + s, cy), (cx, cy - s)], closed=True, fc=symfc(i), ec=symec(i),
                             lw=symlw(i), zorder=5, alpha=sa(i)))
        ax.plot([cx - s * 0.55, cx + s * 0.55], [cy, cy], color=symec(i), lw=0.9, zorder=6, alpha=sa(i))

    def sym_lin(cx, i, cy=SY, s=1.5):
        ax.add_patch(Polygon([(cx - s * 0.8, cy - s), (cx + s, cy), (cx - s * 0.8, cy + s)], closed=True, fc=symfc(i), ec=symec(i),
                             lw=symlw(i), zorder=5, alpha=sa(i)))

    def label(x, y, txt, i):
        ax.text(x, y, txt, ha='center', va='bottom', fontsize=10, alpha=max(alpha_of(i), 0.35),
                fontweight='bold' if i == stage else 'normal')

    def params(x, lines, i):
        for yy, txt in zip([17.0, 14.2, 11.4], lines):
            ax.text(x, yy, txt, ha='center', fontsize=9.5, alpha=sa(i), color=VIOLET if i == stage else 'black')

    # ---------- input con griglia di patch ----------
    x = 3; hS = 16
    r, top = box3d(x, hS, hS, 6, 0, edge='#7F7F7F', face='white', side='#EDEDED', top='#F5F5F5')
    ax.imshow(CELL, extent=[x, x + hS, BASE - hS / 2, BASE + hS / 2], zorder=3, alpha=alpha_of(0), aspect='auto')
    for k in range(1, 14):
        q = k * hS / 14
        ax.plot([x + q, x + q], [BASE - hS / 2, BASE + hS / 2], color='white', lw=0.6, alpha=0.8, zorder=4)
        ax.plot([x, x + hS], [BASE - hS / 2 + q, BASE - hS / 2 + q], color='white', lw=0.6, alpha=0.8, zorder=4)
    ax.add_patch(Rectangle((x, BASE - hS / 2), hS, hS, fill=False, ec='#7F7F7F', lw=1.1, zorder=4))
    label((x + r) / 2, top + 1.6, '224×224×3', 0)

    # 1 patch embedding
    arrow(r + 0.2, r + 6.6, 1); sym_patch(r + 3.4, 1)
    params(r + 3.4, [r'$k_s$ = [16,16]', 's = 16', 'd = 192'], 1)
    x = r + 7
    r, top = box3d(x, 8.7, 7.4, 3.3, 1)
    label((x + r) / 2, top + 1.6, '14×14×192', 1)

    # 2 flatten
    arrow(r + 0.2, r + 6.6, 2); sym_box(r + 3.4, 'F', 2)
    x = r + 7
    r, top = tokens(x, 2)
    label(x + 1.5, top + 1.6, '196×192', 2)

    # 3 token: [CLS] + pos. emb.
    arrow(r + 0.2, r + 6.6, 3); sym_plus(r + 3.4, 3)
    params(r + 3.4, ['[CLS]', '+ pos. emb.'], 3)
    x = r + 7
    r, top = tokens(x, 3, n=13, cls=True)
    label(x + 1.5, top + 1.6, '197×192', 3)

    # 4-6 encoder
    rx0 = r + 3.2
    arrow(r + 0.2, r + 7.6, 4); sym_tr(r + 3.9, 4)
    x = r + 8
    r1, _ = tokens(x, 4, n=13, cls=True, attn=True)
    arrow(r1 + 0.2, r1 + 6.6, 5); sym_tr(r1 + 3.4, 5)
    x2 = r1 + 7
    r2, _ = tokens(x2, 5, n=13, cls=True, attn=True)
    ax.text(r2 + 3.4, BASE, '· · ·', ha='center', va='center', fontsize=14, color=EDGE, alpha=sa(6))
    arrow(r2 + 6.0, r2 + 12.2, 6); sym_tr(r2 + 9.0, 6)
    x3 = r2 + 12.6
    r3, top3 = tokens(x3, 6, n=13, cls=True, attn=True)
    label(x3 + 1.5, top3 + 1.6, '197×192', 6)
    enc_on = 4 <= stage <= 6
    ax.add_patch(FancyBboxPatch((rx0, BASE - 15.5), r3 - rx0 + 1.6, 33.5, boxstyle='round,pad=0.2,rounding_size=1.2',
                                fc='none', ec=VIOLET if enc_on else '#7F7F7F', lw=1.6 if enc_on else 0.9, ls=(0, (4, 3)),
                                alpha=sa(4)))
    layer_txt = {4: '  (strato 1 di 8)', 5: '  (strato 2 di 8)', 6: '  (strati 3–8)'}.get(stage, '')
    ax.text((rx0 + r3 + 1.6) / 2, BASE + 18.9, 'Transformer encoder  × 8 layer' + layer_txt, ha='center', va='bottom',
            fontsize=10.5, fontweight='bold', color=VIOLET if enc_on else '#7F3F00', alpha=max(sa(4), 0.35))
    cxm = (rx0 + r3 + 1.6) / 2
    for yy, txt in zip([17.0, 14.2, 11.4], ['h = 6 teste,  d = 192', r'$d_{mlp}$ = 768 (GELU)', 'pre-norm, dropout 0.1']):
        ax.text(cxm, yy, txt, ha='center', fontsize=9.5, alpha=sa(4), color=VIOLET if enc_on else 'black')

    # 7 selezione [CLS]
    r = r3 + 1.8
    arrow(r + 0.2, r + 6.4, 7, color='#7F7F7F'); sym_box(r + 3.3, 'C', 7)
    params(r + 3.3, ['token [CLS]'], 7)
    vx, vw, vh = r + 7, 1.6, 12
    ax.add_patch(Rectangle((vx, BASE - vh / 2), vw, vh, fc=CLS_HOT if hot(7) else CLS_C, ec=HEAD, lw=2.2 if hot(7) else 1.1,
                           alpha=alpha_of(7)))
    label(vx + vw / 2, BASE + vh / 2 + 1.2, '192', 7)

    # 8 classificatore
    lx = vx + vw + 7
    arrow(vx + vw + 0.3, lx - 0.4, 8, color=HEAD); sym_lin(vx + vw + 3.4, 8)
    params(vx + vw + 3.4, ['LayerNorm', '+ Linear'], 8)
    ax.add_patch(Rectangle((lx, BASE - 4.5), 1.6, 9, fc=HEAD_HOT if hot(8) else HEAD_FACE, ec=HEAD, lw=2.2 if hot(8) else 1.1,
                           alpha=alpha_of(8)))
    label(lx + 0.8, BASE + vh / 2 + 1.2, '8', 8)

    # 9 softmax
    cx0 = lx + 1.6 + 3.2; bw = 24
    arrow(lx + 1.9, cx0 - 0.3, 9, color=HEAD)
    a9 = alpha_of(9)
    ax.add_patch(FancyBboxPatch((cx0, BASE - 13), bw, 26, boxstyle='round,pad=0.2,rounding_size=0.8', fc=HEAD_FACE, ec=HEAD,
                                lw=2.2 if hot(9) else 1, alpha=a9))
    ax.text(cx0 + bw / 2, BASE + 10.6, 'Softmax', ha='center', va='center', fontsize=10.5, fontweight='bold', color='#1F3864', alpha=a9)
    for i, c in enumerate(CLASSES):
        yy = BASE + 7.2 - i * 2.75; win = hot(9) and i == PRED
        ax.text(cx0 + 1.0, yy, f'{i}  {c}', ha='left', va='center', fontsize=8.6, color=VIOLET if win else '#1F3864',
                fontweight='bold' if win else 'normal', alpha=a9)
        if hot(9):
            L = max(8.5 * PROBS[i], 0.15)
            ax.add_patch(Rectangle((cx0 + 12.3, yy - 0.8), L, 1.6, fc=VIOLET if win else '#9DB5DB', ec='none'))
            ax.text(cx0 + 12.3 + L + 0.4, yy, f'{PROBS[i] * 100:.0f}%' if PROBS[i] >= 0.01 else '<1%', va='center',
                    fontsize=7.8, color=VIOLET if win else '#1F3864', fontweight='bold' if win else 'normal')
    XMAX = cx0 + bw + 2

    # banner e didascalia
    ax.add_patch(FancyBboxPatch((2, 62.6), XMAX * 0.78, 3.6, boxstyle='round,pad=0.25,rounding_size=0.6', fc='#F9D9B5', ec=EDGE, lw=1))
    ax.text(2 + XMAX * 0.39, 64.4, 'ViT (da zero): flusso di un’immagine nella rete', ha='center', va='center', fontsize=14, fontweight='bold')
    ax.text(2, 59.4, f'Passo {stage + 1}/{N_STAGES} · ' + CAPTIONS[stage], fontsize=11.5, va='center', color=VIOLET, fontweight='bold')

    # legenda
    def chip(x, y, w, txt, fc='white', on=False):
        ax.add_patch(FancyBboxPatch((x, y - 1.1), w, 2.2, boxstyle='round,pad=0.05,rounding_size=0.3', fc=fc,
                                    ec=VIOLET if on else '#7F7F7F', lw=1.6 if on else 0.8))
        ax.text(x + w / 2, y, txt, ha='center', va='center', fontsize=8.6)
        return x + w

    def legend_row(y, name, items, on, x0=3.6, namew=14):
        ax.add_patch(FancyBboxPatch((x0, y - 1.15), namew, 2.3, boxstyle='round,pad=0.05,rounding_size=0.3',
                                    fc='#E7DDF6' if on else 'white', ec=VIOLET if on else 'black', lw=1.6 if on else 1))
        ax.text(x0 + namew / 2, y, name, ha='center', va='center', fontsize=9, fontweight='bold', color=VIOLET if on else 'black')
        xx = x0 + namew + 1.8
        for k, (w, txt, fc) in enumerate(items):
            if k:
                ax.add_patch(FancyArrowPatch((xx - 1.3, y), (xx - 0.2, y), arrowstyle='-|>', mutation_scale=6, color='#7F7F7F', lw=0.7))
            xx = chip(xx, y, w, txt, fc, on) + 1.5

    legend_row(7.6, 'PATCH EMBED:', [(24.5, r'Conv, $k_s$ = 16×16, stride 16 (d filtri)', 'white')], stage == 1)
    legend_row(7.6, 'FLATTEN:', [(18, '14×14 → 196 token', 'white')], stage == 2, x0=63)
    legend_row(4.2, 'TOKEN:', [(12, '+ token [CLS]', CLS_C), (17, '+ positional embedding', 'white'), (9, 'Dropout', 'white')], stage == 3)
    legend_row(4.2, 'SELEZIONE:', [(18, 'solo il token [CLS]', CLS_C)], stage == 7, x0=91)
    legend_row(0.8, 'TRANSFORMER:', [(10, 'LayerNorm', LN), (22, 'Multi-head self-attention (h)', ATT), (8.5, '+ residuo', 'white'),
                                     (10, 'LayerNorm', LN), (20, r'MLP d→$d_{mlp}$→d, GELU', 'white'), (8.5, '+ residuo', 'white')], 4 <= stage <= 6)
    legend_row(-2.6, 'CLASSIFIER:', [(10, 'LayerNorm', LN), (11, 'Linear layer', 'white'), (8, 'Softmax', 'white')], stage in (8, 9))

    ax.set_xlim(0, XMAX); ax.set_ylim(-5, 68)
    plt.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    buf = io.BytesIO(); fig.savefig(buf, format='png', facecolor='white'); plt.close(fig)
    buf.seek(0); return Image.open(buf).convert('RGB')


frames, durs = [], []
MOVE = 7
for st in range(N_STAGES):
    if st == 0:
        frames.append(render(0, 1.0)); durs.append(1900); continue
    for k in range(MOVE):
        frames.append(render(st, k / MOVE)); durs.append(70)
    frames.append(render(st, 1.0)); durs.append(1800 if st < N_STAGES - 1 else 4000)

pal = frames[-1].quantize(colors=160, method=Image.MEDIANCUT)
q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
q[0].save('/home/claude/gif/vit_flusso.gif', save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=True)
frames[-1].save('/home/claude/gif/vit_ultimo.png'); frames[5 * 8].save('/home/claude/gif/vit_mid.png')
print(len(frames), 'frame', sum(durs) / 1000, 's')

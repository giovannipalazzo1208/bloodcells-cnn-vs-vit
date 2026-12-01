import io, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, FixedLocator, NullLocator
from PIL import Image
sys.path.insert(0, '/home/claude/paper')
from results_data import MODELS, SHORT, PARAMS, TEST

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12})
COL = ['#4472C4', '#ED7D31', '#70AD47', '#C00000']
VIOLET = '#5B3A8C'; GREY = '#9A9A9A'
P = [p / 1e6 for p in PARAMS]
F = [TEST[m]['F1_macro'][0] for m in MODELS]
S = [TEST[m]['F1_macro'][1] for m in MODELS]
it = lambda v, d=4: f'{v:.{d}f}'.replace('.', ',')

g_cnn = (F[2] - F[0]) * 100; g_vit = (F[3] - F[1]) * 100
r_cnn = P[2] / P[0]; r_vit = P[3] / P[1]

CAPTIONS = [
    'Ogni punto è un modello: F1 macro sul test (media ± std sui 4 fold)\ncontro il numero di parametri',
    f'CNN da zero: {it(P[0], 1)} M parametri, F1 = {it(F[0])} ± {it(S[0])}',
    f'ViT da zero: parametri simili ({it(P[1], 1)} M) ma F1 = {it(F[1])}\nsenza bias induttivo, ~10 mila immagini di training per fold non bastano',
    f'Transfer learning sulla CNN → ResNet-50\n×{r_cnn:.0f} parametri per +{it(g_cnn, 2)} punti di F1',
    f'Transfer learning sul ViT → ViT-B/16\n×{r_vit:.0f} parametri per +{it(g_vit, 2)} punti di F1: il pre-addestramento recupera il ViT',
    'Frontiera di Pareto: CNN, ResNet-50 e ViT-B/16 sono compromessi diversi\nil ViT da zero è dominato dalla CNN (più parametri, meno F1)',
]
N = len(CAPTIONS)
ORDER = {1: 0, 2: 1, 3: 2, 4: 3}            # stadio -> modello che compare
APPEAR = {0: 1, 1: 2, 2: 3, 3: 4}            # modello -> stadio in cui compare
LABEL_OFF = [(10, 8), (12, -14), (-20, 12), (8, 12)]
LABEL_HA = ['left', 'left', 'right', 'left']
VAL_OFF = [(10, -10), (12, -31), (-20, -5), (18, -10)]


def ease(t): return 1 - (1 - t) ** 3


def render(stage, t):
    fig, ax = plt.subplots(figsize=(10.4, 6.4), dpi=110)
    fig.subplots_adjust(left=0.1, right=0.97, top=0.76, bottom=0.135)
    ax.set_xscale('log'); ax.set_xlim(2, 200); ax.set_ylim(0.94, 1.0)
    ax.xaxis.set_major_locator(FixedLocator([2, 5, 10, 20, 50, 100, 200])); ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: it(v, 2)))
    ax.grid(True, color='#E6E6E6', lw=0.8); ax.set_axisbelow(True)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    ax.set_xlabel('Parametri (milioni, scala log)'); ax.set_ylabel('F1 macro sul test')

    fig.text(0.1, 0.935, 'Prestazioni contro costo: i 4 modelli a confronto', fontsize=16, fontweight='bold')
    fig.text(0.1, 0.885, f'Passo {stage + 1}/{N} · ' + CAPTIONS[stage], fontsize=11.5, color=VIOLET, fontweight='bold', va='top', linespacing=1.4)

    def lpos(x, y, frac):   # interpolazione in log-x
        return 10 ** (np.log10(x[0]) + (np.log10(x[1]) - np.log10(x[0])) * frac), y[0] + (y[1] - y[0]) * frac

    # frecce di transfer learning
    for st, a, b, gain, ratio, txtpos in [(3, 0, 2, g_cnn, r_cnn, (6.0, 0.9935)), (4, 1, 3, g_vit, r_vit, (22, 0.958))]:
        if stage < st: continue
        frac = ease(min(t / 0.6, 1)) if stage == st else 1
        x1, y1 = lpos((P[a], P[b]), (F[a], F[b]), 0.06)
        x2, y2 = lpos((P[a], P[b]), (F[a], F[b]), 0.06 + 0.86 * frac)
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1), zorder=2,
                    arrowprops=dict(arrowstyle='-|>', color=VIOLET, lw=2.2, mutation_scale=18, ls='--' if False else '-',
                                    alpha=0.9 if stage == st else 0.45))
        if stage > st or t > 0.6:
            al = 1 if stage > st else min(1.0, (t - 0.6) / 0.4)
            ax.text(*txtpos, f'+{it(gain, 2)} punti F1\n×{ratio:.0f} parametri', fontsize=11, color=VIOLET, alpha=al * (1 if stage == st else 0.6),
                    ha='left', va='center', fontweight='bold' if stage == st else 'normal',
                    bbox=dict(boxstyle='round,pad=0.35', fc='white', ec=VIOLET, lw=1, alpha=al * 0.9))

    # frontiera di Pareto
    if stage == 5:
        frac = ease(min(t / 0.7, 1))
        xs, ys = [P[0], P[2], P[3]], [F[0], F[2], F[3]]
        # disegno progressivo della spezzata (in log-x)
        lx = np.log10(xs); L = np.cumsum([0] + [np.hypot(lx[i + 1] - lx[i], (ys[i + 1] - ys[i]) * 30) for i in range(2)])
        tgt = frac * L[-1]; px, py = [xs[0]], [ys[0]]
        for i in range(2):
            if tgt <= L[i]: break
            f = min((tgt - L[i]) / (L[i + 1] - L[i]), 1)
            xx, yy = lpos((xs[i], xs[i + 1]), (ys[i], ys[i + 1]), f); px.append(xx); py.append(yy)
        ax.plot(px, py, ls=(0, (5, 3)), color='#404040', lw=1.6, zorder=2)
        if t > 0.7:
            al = min(1.0, (t - 0.7) / 0.3)
            ax.add_patch(plt.Rectangle((P[0], 0.94), 200 - P[0], F[0] - 0.94, fc='#EFEFEF', ec='none', alpha=al, zorder=0))
            ax.text(190, 0.9415, 'zona dominata dalla CNN: più parametri e meno F1', fontsize=9.5, color='#707070', alpha=al, va='bottom', ha='right')
            ax.text(120, 0.9965, 'frontiera di Pareto', fontsize=10.5, color='#404040', ha='center', alpha=al)

    # punti
    for j in range(4):
        st = APPEAR[j]
        if stage < st: continue
        if stage == st:
            delay = 0.6 if st in (3, 4) else 0.0
            k = 0 if t < delay else ease((t - delay) / (1 - delay))
        else:
            k = 1
        if k <= 0: continue
        dim = stage == 5 and j == 1
        c = GREY if (dim and t > 0.7) else COL[j]
        cur = stage == st
        ax.errorbar(P[j], F[j], yerr=S[j] * k, fmt='none', ecolor=c, capsize=6 * k, lw=2, zorder=3)
        ax.scatter([P[j]], [F[j]], s=110 * k + (60 * k if cur else 0), color=c, zorder=4,
                   edgecolor=VIOLET if cur else 'white', linewidths=2 if cur else 1)
        if cur and k > 0.3:
            ax.scatter([P[j]], [F[j]], s=900 * k, facecolor='none', edgecolor=VIOLET, alpha=0.35 * (1 - k) + 0.15, lw=1.5, zorder=4)
        lab = SHORT[j] + ('\n(dominato)' if dim and t > 0.7 else '')
        ax.annotate(lab, (P[j], F[j]), textcoords='offset points', xytext=LABEL_OFF[j], ha=LABEL_HA[j],
                    va='center', fontsize=12.5, color=c, alpha=min(1, k * 1.3), fontweight='bold' if cur else 'normal')
        if cur and k > 0.8:
            ax.annotate(f'{it(F[j])} ± {it(S[j])}', (P[j], F[j]), textcoords='offset points',
                        xytext=VAL_OFF[j],
                        ha=LABEL_HA[j], va='center', fontsize=10, color=c)

    # legenda fissa da zero / TL
    fig.text(0.97, 0.015, 'da zero: CNN, ViT  ·  transfer learning (ImageNet): ResNet-50, ViT-B/16', ha='right', fontsize=9.5, color='#606060')

    buf = io.BytesIO(); fig.savefig(buf, format='png', facecolor='white'); plt.close(fig)
    buf.seek(0); return Image.open(buf).convert('RGB')


frames, durs = [], []
MOVE = 12
for st in range(N):
    if st == 0:
        frames.append(render(0, 1.0)); durs.append(2200); continue
    for k in range(MOVE):
        frames.append(render(st, k / MOVE)); durs.append(60)
    frames.append(render(st, 1.0)); durs.append(2600 if st < N - 1 else 5000)

pal = frames[-1].quantize(colors=96, method=Image.MEDIANCUT)
q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
q[0].save('/home/claude/gif/f1_parametri.gif', save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=True)
for i in (MOVE + 1, 2 * (MOVE + 1), 4 * (MOVE + 1), len(frames) - 1):
    frames[i].save(f'/home/claude/gif/f1p_{i}.png')
print(len(frames), 'frame', sum(durs) / 1000, 's', frames[0].size)

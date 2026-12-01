import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from results_data import *

assert sum(TOTAL) == 17074 and sum(RAW_COUNTS) == 17092
assert all(sum(FINAL[k][c] for k in FINAL) == TOTAL[c] for c in range(8))

OUT = 'latex/figures/'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
COL = ['#4472C4', '#ED7D31', '#70AD47', '#C00000']
HATCH = ['', '//', '..', 'xx']

# 1) distribuzione delle classi (pool CV vs test)
cv = np.array([sum(FINAL[f'fold {k}'][c] for k in range(1, 5)) for c in range(8)])
te = np.array(FINAL['test'])
fig, ax = plt.subplots(figsize=(6.6, 2.6))
x = np.arange(8)
ax.bar(x, cv, color='#8EA9DB', label='Pool di cross-validation (80%)')
ax.bar(x, te, bottom=cv, color='#F4B183', label='Test segregato (20%)')
for i in range(8):
    ax.text(i, cv[i] + te[i] + 40, f'{cv[i] + te[i]}', ha='center', fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(CLASSES_IT, rotation=20, ha='right')
ax.set_ylabel('N. immagini'); ax.set_ylim(0, 3700); ax.legend(frameon=False, fontsize=8, loc='upper left')
plt.tight_layout(); fig.savefig(OUT + 'fig_class_distribution.pdf'); plt.close()

# 2) metriche a confronto (test, media +- std sui fold; rombo = ensemble)
keys = [('Accuracy', 'Accuracy', 0), ('P_macro', 'Precision\n(macro)', None), ('R_macro', 'Recall\n(macro)', None),
        ('F1_macro', 'F1\n(macro)', 1), ('F1_w', 'F1\n(weighted)', 2)]
fig, ax = plt.subplots(figsize=(7.0, 2.9))
w = 0.2; x = np.arange(len(keys))
for j, m in enumerate(MODELS):
    mu = [TEST[m][k][0] for k, _, _ in keys]; sd = [TEST[m][k][1] for k, _, _ in keys]
    pos = x - 0.3 + j * w
    ax.bar(pos, mu, w, yerr=sd, capsize=2.5, color=COL[j], hatch=HATCH[j], edgecolor='white', lw=0, label=SHORT[j] + (' (TL)' if j > 1 else ' (da zero)'), error_kw={'lw': 0.8})
    for p, (k, _, e) in zip(pos, keys):
        if e is not None:
            ax.scatter(p, ENS[m][e], marker='D', s=12, color='black', zorder=3)
ax.set_xticks(x); ax.set_xticklabels([l for _, l, _ in keys])
ax.set_ylim(0.93, 1.0); ax.set_ylabel('Valore sul test'); ax.grid(axis='y', alpha=0.3)
ax.scatter([], [], marker='D', s=12, color='black', label='Ensemble dei fold')
ax.legend(ncol=5, fontsize=7.5, frameon=False, loc='upper center', bbox_to_anchor=(0.5, 1.16))
plt.tight_layout(); fig.savefig(OUT + 'fig_metrics_comparison.pdf'); plt.close()

# 3) F1 per classe (media sui fold)
F = np.array([[PC[m][c][2][0] for m in MODELS] for c in range(8)])
fig, ax = plt.subplots(figsize=(5.2, 3.4))
im = ax.imshow(F, cmap='YlGn', vmin=0.88, vmax=1.0, aspect='auto')
for i in range(8):
    for j in range(4):
        ax.text(j, i, f'{F[i, j]:.3f}', ha='center', va='center', fontsize=8, color='white' if F[i, j] > 0.985 else 'black')
ax.set_xticks(range(4)); ax.set_xticklabels([s + ('\n(da zero)' if j < 2 else '\n(TL)') for j, s in enumerate(SHORT)], fontsize=8)
ax.set_yticks(range(8)); ax.set_yticklabels(CLASSES_IT, fontsize=8)
ax.spines[:].set_visible(False); ax.tick_params(length=0)
cb = plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.ax.tick_params(labelsize=7); cb.set_label('F1-score', fontsize=8)
plt.tight_layout(); fig.savefig(OUT + 'fig_f1_per_class.pdf'); plt.close()

# 4) accuratezza vs parametri (costo/beneficio)
fig, ax = plt.subplots(figsize=(3.4, 2.6))
for j, m in enumerate(MODELS):
    ax.errorbar(PARAMS[j] / 1e6, TEST[m]['F1_macro'][0], yerr=TEST[m]['F1_macro'][1], fmt='o', color=COL[j], capsize=3, ms=6)
    ax.annotate(SHORT[j], (PARAMS[j] / 1e6, TEST[m]['F1_macro'][0]), textcoords='offset points',
                xytext=(6, -10 if j == 1 else 5), fontsize=8)
ax.set_xscale('log'); ax.set_xlabel('Parametri (milioni, scala log)'); ax.set_ylabel('F1 macro sul test')
ax.set_xlim(2, 200); ax.set_ylim(0.94, 1.0); ax.grid(alpha=0.3)
plt.tight_layout(); fig.savefig(OUT + 'fig_params_vs_f1.pdf'); plt.close()
print('ok')

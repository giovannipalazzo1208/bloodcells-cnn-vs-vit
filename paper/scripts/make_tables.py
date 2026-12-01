"""Genera le tabelle LaTeX (latex/tables/*.tex) e le macro dei risultati (latex/macros_risultati.tex)
a partire da results_data.py, così i numeri nel paper coincidono con gli output del notebook."""
from results_data import *

T = 'latex/tables/'
import os; os.makedirs(T, exist_ok=True)
pct = lambda v: f'{100 * v:.2f}'
def pms(t): return f'\\pmstd{{{pct(t[0])}}}{{{pct(t[1])}}}'
def best(col_vals, i):  # grassetto sul migliore
    return max(range(len(col_vals)), key=lambda k: col_vals[k]) == i

# ---------------- Tabella dataset ----------------
cv = [sum(FINAL[f'fold {k}'][c] for k in range(1, 5)) for c in range(8)]
rows = []
for c in range(8):
    rows.append(f'{CLASSES_IT[c]} & \\texttt{{{CLASSES[c]}}} & {RAW_COUNTS[c]} & {TOTAL[c]} & {cv[c]} & {FINAL["test"][c]} & \\num{{{100 * TOTAL[c] / sum(TOTAL):.1f}}} \\\\')
open(T + 'tab_dataset.tex', 'w').write(r'''\begin{table}[!t]
\centering
\caption{Composizione del dataset PBC~\cite{acevedo2020dataset} prima e dopo il controllo qualit\`a e suddivisione tra pool di cross-validation e test segregato.}
\label{tab:dataset}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{llrrrrr}
\toprule
Classe & Etichetta & Originali & Dopo QC & Pool CV & Test & \% \\
\midrule
''' + '\n'.join(rows) + f'''
\\midrule
\\textbf{{Totale}} & & {sum(RAW_COUNTS)} & {sum(TOTAL)} & {sum(cv)} & {sum(FINAL['test'])} & 100 \\\\
\\bottomrule
\\end{{tabular}}}}
\\end{{table}}
''')

# ---------------- Tabella iperparametri ----------------
open(T + 'tab_hyperparams.tex', 'w').write(r'''\begin{table}[!t]
\centering
\caption{Iperparametri di addestramento. Il numero di epoche \`e il massimo consentito: l'early stopping sulla F1 macro di validation interrompe prima e ripristina i pesi migliori.}
\label{tab:hyperparams}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lcccc}
\toprule
 & CNN & ViT & ResNet-50 & ViT-B/16 \\
 & (da zero) & (da zero) & (TL) & (TL) \\
\midrule
Inizializzazione & casuale & casuale & ImageNet-1K & ImageNet-1K \\
Epoche (max) / patience & 40 / 8 & 40 / 8 & 15 / 4 & 15 / 4 \\
Batch size & 64 & 64 & 64 & 48 \\
LR testa & \num{1e-3} & \num{5e-4} & \num{1e-3} & \num{5e-4} \\
LR backbone & -- & -- & \num{1e-4} & \num{3e-5} \\
Weight decay & \num{5e-4} & \num{5e-2} & \num{1e-4} & \num{5e-2} \\
Warmup (epoche) & 1 & 3 & 1 & 1 \\
Normalizzazione input & stat. del fold & stat. del fold & ImageNet & ImageNet \\
\midrule
\multicolumn{5}{l}{\footnotesize Comuni: AdamW, warmup lineare + cosine decay, label smoothing 0.1, loss pesata per classe,} \\
\multicolumn{5}{l}{\footnotesize mixed precision fp16, gradient clipping (norma 1), seed 42, GPU NVIDIA Tesla T4.} \\
\bottomrule
\end{tabular}}
\end{table}
''')

# ---------------- Tabella CNN layer per layer ----------------
blocks = [(1, '224{\\times}224{\\times}3', '112{\\times}112{\\times}32', 10208, 0.506),
          (2, '112{\\times}112{\\times}32', '56{\\times}56{\\times}64', 55552, 0.694),
          (3, '56{\\times}56{\\times}64', '28{\\times}28{\\times}128', 221696, 0.694),
          (4, '28{\\times}28{\\times}128', '14{\\times}14{\\times}256', 885760, 0.694),
          (5, '14{\\times}14{\\times}256', '7{\\times}7{\\times}384', 2213376, 0.434)]
rf = [6, 16, 36, 76, 156]
rows = [f'Blocco {b} & ${i}$ & ${o}$ & \\num{{{p}}} & \\num{{{m:.3f}}} & {r} \\\\' for (b, i, o, p, m), r in zip(blocks, rf)]
open(T + 'tab_cnn_layers.tex', 'w').write(r'''\begin{table}[!t]
\centering
\caption{Topologia della CNN addestrata da zero. Ogni blocco contiene due convoluzioni $3{\times}3$ (stride 1, padding 1, senza bias), ciascuna seguita da Batch Normalization e ReLU, poi max pooling $2{\times}2$ e Dropout2d ($p=0.1$). MAC = moltiplicazioni-accumulazioni per immagine; RF = campo recettivo in pixel all'uscita del blocco.}
\label{tab:cnn_layers}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lllrrr}
\toprule
Stadio & Ingresso & Uscita & Parametri & GMAC & RF (px) \\
\midrule
''' + '\n'.join(rows) + r'''
GAP & $7{\times}7{\times}384$ & $384$ & 0 & -- & -- \\
Dropout + Linear & $384$ & $8$ & \num{3080} & \num{0.000} & -- \\
\midrule
\textbf{Totale} & & & \textbf{\num{3389672}} & \textbf{\num{3.02}} & \\
\bottomrule
\end{tabular}}
\end{table}
''')

# ---------------- Tabella ViT da zero ----------------
open(T + 'tab_vit_layers.tex', 'w').write(r'''\begin{table}[!t]
\centering
\caption{Componenti del ViT addestrato da zero ($P=16$, $D=192$, $L=8$ strati, $h=6$ teste, $D_{\mathrm{mlp}}=768$). Il costo complessivo \`e di circa \num{0.85} GMAC per immagine.}
\label{tab:vit_layers}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{llr}
\toprule
Componente & Uscita & Parametri \\
\midrule
Patch embedding (Conv $16{\times}16$, stride 16) & $14{\times}14{\times}192 \rightarrow 196{\times}192$ & \num{147648} \\
Token \texttt{[CLS]} & $1{\times}192$ & \num{192} \\
Positional embedding (appreso) & $197{\times}192$ & \num{37824} \\
Encoder Transformer, 1 strato & $197{\times}192$ & \num{444864} \\
\quad di cui MHSA ($h=6$, $d_h=32$) & & \num{148224} \\
\quad di cui MLP ($192\rightarrow768\rightarrow192$, GELU) & & \num{295872} \\
\quad di cui 2 LayerNorm & & \num{768} \\
Encoder completo ($L=8$) & $197{\times}192$ & \num{3558912} \\
LayerNorm finale & $197{\times}192$ & \num{384} \\
Testa lineare sul token \texttt{[CLS]} & $8$ & \num{1544} \\
\midrule
\textbf{Totale} & & \textbf{\num{3746504}} \\
\bottomrule
\end{tabular}}
\end{table}
''')

# ---------------- Tabella principale: test ----------------
keys = ['Accuracy', 'P_macro', 'R_macro', 'F1_macro', 'F1_w']
rows = []
for i, m in enumerate(MODELS):
    cells = []
    for k in keys:
        s = pms(TEST[m][k])
        if best([TEST[n][k][0] for n in MODELS], i): s = '\\bfseries ' + s
        cells.append(s)
    e = ENS[m]
    ea = f'\\num{{{pct(e[0])}}}'; ef = f'\\num{{{pct(e[1])}}}'
    if best([ENS[n][0] for n in MODELS], i): ea = '\\textbf{' + ea + '}'
    if best([ENS[n][1] for n in MODELS], i): ef = '\\textbf{' + ef + '}'
    tipo = 'TL' if i > 1 else 'da zero'
    rows.append(f'{SHORT[i]} & {tipo} & ' + ' & '.join(cells) + f' & {ea} & {ef} & {e[3]} \\\\')
open(T + 'tab_results_test.tex', 'w').write(r'''\begin{table*}[!t]
\centering
\caption{Risultati sul test segregato (\num{3415} immagini). Colonne 3--7: media $\pm$ deviazione standard dei modelli addestrati nei 4 fold, in percentuale. Colonne 8--10: ensemble dei 4 modelli (media delle probabilit\`a). In grassetto il valore migliore per colonna.}
\label{tab:results_test}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llccccc ccc}
\toprule
 & & \multicolumn{5}{c}{Modelli dei singoli fold (media $\pm$ dev.\ std, \%)} & \multicolumn{3}{c}{Ensemble dei fold} \\
\cmidrule(lr){3-7}\cmidrule(lr){8-10}
Modello & Tipo & Accuracy & Precision$_\mathrm{macro}$ & Recall$_\mathrm{macro}$ & F1$_\mathrm{macro}$ & F1$_\mathrm{weighted}$ & Acc.\ (\%) & F1$_\mathrm{macro}$ (\%) & Errori \\
\midrule
''' + '\n'.join(rows) + r'''
\bottomrule
\end{tabular}}
\end{table*}
''')

# ---------------- Tabella validation CV ----------------
keys = ['Accuracy', 'P_macro', 'R_macro', 'F1_macro', 'F1_w']
rows = []
for i, m in enumerate(MODELS):
    cells = []
    for k in keys:
        s = pms(VAL[m][k])
        if best([VAL[n][k][0] for n in MODELS], i): s = '\\bfseries ' + s
        cells.append(s)
    rows.append(f'{SHORT[i]} ({"TL" if i > 1 else "da zero"}) & ' + ' & '.join(cells) + ' \\\\')
open(T + 'tab_results_cv.tex', 'w').write(r'''\begin{table}[!t]
\centering
\caption{Risultati in cross-validation (4 fold): ogni modello \`e valutato sulla propria porzione di validation; media $\pm$ deviazione standard sui fold, in percentuale.}
\label{tab:results_cv}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lccccc}
\toprule
Modello & Accuracy & Prec.$_\mathrm{macro}$ & Rec.$_\mathrm{macro}$ & F1$_\mathrm{macro}$ & F1$_\mathrm{weighted}$ \\
\midrule
''' + '\n'.join(rows) + r'''
\bottomrule
\end{tabular}}
\end{table}
''')

# ---------------- Tabella per classe ----------------
for idx, (name, lab) in enumerate([('precision', 'Precision'), ('recall', 'Recall'), ('f1', 'F1-score')]):
    pass
rows = []
for c in range(8):
    cells = []
    for i, m in enumerate(MODELS):
        f1 = PC[m][c][2]
        s = pms(f1)
        if best([PC[n][c][2][0] for n in MODELS], i): s = '\\bfseries ' + s
        cells.append(s)
    rows.append(f'{CLASSES_IT[c]} & {FINAL["test"][c]} & ' + ' & '.join(cells) + ' \\\\')
macro = ' & '.join(('\\bfseries ' if best([TEST[n]['F1_macro'][0] for n in MODELS], i) else '') + pms(TEST[m]['F1_macro']) for i, m in enumerate(MODELS))
open(T + 'tab_per_class_f1.tex', 'w').write(r'''\begin{table*}[!t]
\centering
\caption{F1-score per classe sul test segregato (media $\pm$ deviazione standard sui 4 fold, in percentuale). \emph{Supporto} = numero di immagini di test della classe.}
\label{tab:per_class_f1}
\begin{tabular}{lrcccc}
\toprule
Classe & Supporto & CNN (da zero) & ViT (da zero) & ResNet-50 (TL) & ViT-B/16 (TL) \\
\midrule
''' + '\n'.join(rows) + r'''
\midrule
\emph{macro avg} & 3415 & ''' + macro + r''' \\
\bottomrule
\end{tabular}
\end{table*}
''')

rows = []
for c in range(8):
    cells = []
    for m in MODELS:
        cells += [f'\\num{{{pct(PC[m][c][0][0])}}}', f'\\num{{{pct(PC[m][c][1][0])}}}']
    rows.append(f'{CLASSES_IT[c]} & ' + ' & '.join(cells) + ' \\\\')
open(T + 'tab_per_class_pr.tex', 'w').write(r'''\begin{table*}[!t]
\centering
\caption{Precision (P) e recall (R) per classe sul test segregato, media sui 4 fold (\%). Le deviazioni standard sono riportate nel notebook.}
\label{tab:per_class_pr}
\begin{tabular}{l cc cc cc cc}
\toprule
 & \multicolumn{2}{c}{CNN (da zero)} & \multicolumn{2}{c}{ViT (da zero)} & \multicolumn{2}{c}{ResNet-50 (TL)} & \multicolumn{2}{c}{ViT-B/16 (TL)} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}
Classe & P & R & P & R & P & R & P & R \\
\midrule
''' + '\n'.join(rows) + r'''
\bottomrule
\end{tabular}
\end{table*}
''')

# ---------------- Tabella costi ----------------
gmac = ['3.02', '0.85', '4.1', '17.6']
rows = []
for i, m in enumerate(MODELS):
    be, er = BEST_EP[m], EP_RUN[m]
    rows.append(f'{SHORT[i]} ({"TL" if i > 1 else "da zero"}) & \\num{{{PARAMS[i] / 1e6:.2f}}} & $\\approx$\\num{{{gmac[i]}}} & \\num{{{sum(be) / 4:.1f}}} & \\num{{{sum(er) / 4:.1f}}} & \\num{{{TIME_MIN[m]}}} \\\\')
open(T + 'tab_costs.tex', 'w').write(r'''\begin{table}[!t]
\centering
\caption{Complessit\`a e costo di addestramento (medie sui 4 fold, GPU NVIDIA Tesla T4, mixed precision). GMAC per immagine $224{\times}224$; i valori di ResNet-50 e ViT-B/16 sono quelli nominali delle architetture.}
\label{tab:costs}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lrrrrr}
\toprule
Modello & Param.\ (M) & GMAC & Epoca migliore & Epoche eseguite & Min/fold \\
\midrule
''' + '\n'.join(rows) + r'''
\bottomrule
\end{tabular}}
\end{table}
''')

# ---------------- Macro con i numeri chiave (per abstract/testo) ----------------
mac = ['% Generato da make_tables.py: numeri chiave usati nel testo (percentuali)']
names = {'CNN (scratch)': 'CNN', 'ViT (scratch)': 'ViTs', 'ResNet-50 (TL)': 'RN', 'ViT-B/16 (TL)': 'ViTB'}
for m, n in names.items():
    for k, kk in [('Accuracy', 'Acc'), ('F1_macro', 'Fone')]:
        mac.append(f'\\newcommand{{\\{kk}{n}}}{{{pms(TEST[m][k])}}}')
        mac.append(f'\\newcommand{{\\{kk}Val{n}}}{{{pms(VAL[m][k])}}}')
    mac.append(f'\\newcommand{{\\EnsAcc{n}}}{{\\num{{{pct(ENS[m][0])}}}}}')
    mac.append(f'\\newcommand{{\\EnsFone{n}}}{{\\num{{{pct(ENS[m][1])}}}}}')
    mac.append(f'\\newcommand{{\\Err{n}}}{{{ENS[m][3]}}}')
open('latex/macros_risultati.tex', 'w').write('\n'.join(mac) + '\n')
print('ok')

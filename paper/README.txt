PAPER LaTeX - CNN vs ViT su dataset PBC (BloodMNIST originale)

Struttura
  latex/main.tex              file principale (opzioni in testa, cerca "OPZIONE")
  latex/sections/*.tex        una sezione per file (abstract, introduzione, metodi, CNN, ViT, TL, risultati, conclusioni)
  latex/tables/*.tex          tabelle (generate da scripts/make_tables.py)
  latex/macros_risultati.tex  numeri chiave usati nel testo (generato da scripts/make_tables.py)
  latex/figures/              figure (PDF vettoriali + PNG esportati dal notebook)
  latex/references.bib        bibliografia (BibTeX, stile IEEEtran)
  scripts/                    script Python per rigenerare tabelle e figure

Compilazione
  cd latex && latexmk -pdf main.tex
  oppure: pdflatex main, bibtex main, pdflatex main, pdflatex main
  Su Overleaf: carica il contenuto della cartella latex/ e compila main.tex (compilatore pdfLaTeX).

Opzioni principali (latex/main.tex)
  - formato: \documentclass[conference]{IEEEtran} -> journal, onecolumn, ...
  - titolo e autori: \titolo e blocco \author
  - separatore decimale: \sisetup{output-decimal-marker={,}} -> {.} per l'inglese
  - figure facoltative (augmentation, F1 per classe, parametri vs F1): \figextratrue / \figextrafalse

Se rilanci gli esperimenti
  1. aggiorna i numeri in scripts/results_data.py (dagli output del notebook)
  2. dalla cartella principale:  python scripts/make_tables.py   e   python scripts/make_figs.py
  3. sostituisci in latex/figures/ le immagini esportate dal notebook (matrici di confusione, curve di loss, preprocessing)
  4. ricompila

# Classificazione delle cellule del sangue periferico: CNN vs Vision Transformer

> **Progetto universitario** realizzato per l'esame di **AI in Medicina**
> Corso di Laurea Magistrale in Bioingegneria per l'innovazione in medicina, **UniMoRE**, anno accademico [2025/2026]

**Autori:** [Aaron Galetta](https://github.com/aarongaletta) · [Giovanni Palazzo](https://github.com/giovannipalazzo1208)

Confronto tra quattro modelli per la classificazione in 8 classi delle immagini di cellule del sangue periferico del dataset PBC (Acevedo et al., 2020), il dataset originale da cui deriva BloodMNIST:

||Da zero|Transfer learning (ImageNet)|
|-|-|-|
|**CNN**|CNN a 5 blocchi convoluzionali (3,4 M parametri)|ResNet-50 (23,5 M)|
|**Transformer**|ViT-Tiny-like, patch 16, d = 192, 8 layer (3,7 M)|ViT-B/16 (85,8 M)|

Tutti i modelli usano immagini 224×224, la stessa stratified 4-fold cross-validation e lo stesso test set segregato (20%). Su ogni metrica è riportata la deviazione standard tra i fold. Il training usa early stopping sulla F1 macro di validazione e una loss pesata per gestire lo sbilanciamento tra le classi.

<p align="center">
  <img src="assets/animazioni/f1_parametri.gif" width="720" alt="F1 macro contro numero di parametri dei quattro modelli">
</p>

---

## Contenuto del repository

```text
.
├── notebooks/
│   └── BloodCells_CV_4modelli_224.ipynb   # pipeline completa: dati → preprocessing → CV → metriche → confronto
├── paper/
│   ├── paper_bloodcells.pdf               # paper compilato
│   ├── latex/                             # sorgenti LaTeX (IEEEtran), figure, tabelle, bibliografia
│   └── scripts/                           # script per rigenerare tabelle e figure del paper
├── assets/
│   ├── animazioni/                        # GIF del flusso di CNN e ViT, grafico F1 vs parametri (+ script)
│   └── figure/                            # schemi delle architetture e matrici di confusione
├── requirements.txt
└── LICENSE
```

Le immagini del dataset **non** sono incluse nel repository: vanno scaricate dalla fonte originale (vedi sotto).

## Dataset

**A dataset of microscopic peripheral blood cell images for development of automatic recognition systems**
Acevedo A., Merino A., Alférez S., Molina Á., Boldú L., Rodellar J., Mendeley Data, V1, 2020.

* Download: [https://data.mendeley.com/datasets/snkd93bnjr/1](https://data.mendeley.com/datasets/snkd93bnjr/1) (DOI [10.17632/snkd93bnjr.1](https://doi.org/10.17632/snkd93bnjr.1))
* Articolo descrittivo: *Data in Brief* 30 (2020) 105474, DOI [10.1016/j.dib.2020.105474](https://doi.org/10.1016/j.dib.2020.105474)
* Versione ridotta usata come benchmark: [BloodMNIST (MedMNIST v2)](https://medmnist.com/)

Il dataset contiene 17.092 immagini JPG 360×363 di cellule normali in 8 classi: basophil, eosinophil, erythroblast, immature granulocytes, lymphocyte, monocyte, neutrophil, platelet. Dopo il controllo qualità (rimozione di duplicati MD5 e di immagini con etichette in conflitto) ne restano 17.074. Per le condizioni d'uso fa fede la licenza indicata sulla pagina Mendeley.

## Pipeline in breve

1. **Controllo qualità**: deduplicazione MD5, rimozione dei duplicati con etichette diverse.
2. **Split**: 20% di test segregato (stratificato), sul restante 80% stratified 4-fold CV. I fold sono gli stessi per tutti i modelli.
3. **Preprocessing**: center crop 360×360, resize a 224×224, normalizzazione colore di Reinhard (spazio CIELAB, statistiche target calcolate solo sul pool di CV), CLAHE sul canale L.
4. **Augmentation su GPU**: flip, rotazioni di 90°, piccole trasformazioni affini, color jitter.
5. **Training**: cross-entropy pesata per classe con label smoothing 0,1, AdamW, warmup + cosine, mixed precision, early stopping sulla F1 macro con ripristino dei pesi migliori.
6. **Valutazione**: per ogni modello, metriche sul test di ciascun fold (media ± std) e dell'ensemble dei 4 fold (media delle softmax). Sono riportate accuracy, precision, recall e F1 macro e pesate, matrici di confusione 8×8, curve di loss e confronto tra i modelli.

|CNN da zero|ViT da zero|
|-|-|
|![Flusso CNN](assets/animazioni/cnn_flusso.gif)|![Flusso ViT](assets/animazioni/vit_flusso.gif)|

## Risultati sul test set segregato (3.415 immagini)

|Modello|Parametri|Accuracy (media ± std)|F1 macro (media ± std)|F1 macro ensemble|Errori ensemble|
|-|-:|-:|-:|-:|-:|
|CNN da zero|3,39 M|0,9837 ± 0,0024|0,9836 ± 0,0026|0,9866|47|
|ViT da zero|3,75 M|0,9520 ± 0,0039|0,9489 ± 0,0051|0,9558|145|
|ResNet-50 (TL)|23,5 M|0,9892 ± 0,0016|0,9903 ± 0,0014|0,9916|33|
|ViT-B/16 (TL)|85,8 M|0,9908 ± 0,0014|0,9919 ± 0,0012|0,9926|29|

Media ± std calcolate sui 4 modelli dei singoli fold, ciascuno valutato sullo stesso test set. Analisi completa (metriche per classe, costi, discussione) nel [paper](paper/paper_bloodcells.pdf).

## Come usarlo

### Google Colab (consigliato)

1. Scarica lo zip del dataset da Mendeley (`PBC_dataset_normal_DIB.zip`) e caricalo su Google Drive, ad esempio in `MyDrive/Colab Notebooks/`.
2. Apri il notebook in Colab:
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/giovannipalazzo1208/bloodcells-cnn-vs-vit/blob/main/notebooks/BloodCells_CV_4modelli_224.ipynb)
3. Imposta *Runtime → Cambia tipo di runtime → GPU T4*.
4. I percorsi vengono impostati in automatico: lo zip è cercato in `MyDrive/Colab Notebooks/` e i risultati sono salvati in `MyDrive/Colab Notebooks/risultati_cv_bloodcells/`. Se lo zip è altrove, cambia `DRIVE_DIR` nella cella **CONFIGURAZIONE**.
In alternativa imposta `DATA_SOURCE = 'url'` per scaricarlo direttamente da Mendeley.
5. *Esegui tutto*. Se la sessione si disconnette, rilanciando il notebook si riparte dai fold già completati, che sono salvati come `.npz` in `RESULTS_DIR/run_<id>/`.

Il training completo (4 modelli × 4 fold) richiede circa 4 ore su una T4. Gli esperimenti del paper sono stati eseguiti su Google Colab.

### Kaggle

1. Carica lo zip (o la cartella estratta) come *Dataset* e aggiungilo al notebook come input.
2. Attiva l'acceleratore *GPU T4* (*Settings → Accelerator*).
3. Esegui il notebook: i percorsi sotto `/kaggle/input` vengono trovati da soli e i risultati vanno in `/kaggle/working/risultati_cv_bloodcells`.
4. Per conservare i risultati usa *Save Version → Save & Run All (Commit)*: i file in `/kaggle/working` di una sessione interattiva non vengono salvati.

### In locale

```bash
git clone https://github.com/giovannipalazzo1208/bloodcells-cnn-vs-vit.git
cd bloodcells-cnn-vs-vit
pip install -r requirements.txt   # installa PyTorch con il supporto CUDA adatto alla tua GPU
jupyter lab notebooks/BloodCells_CV_4modelli_224.ipynb
```

Metti lo zip del dataset in `data/PBC_dataset_normal_DIB.zip`: il notebook riconosce l'esecuzione locale e salva cache e risultati in `data/` e `risultati_cv_bloodcells/`. Se preferisci altri percorsi, modificali nel ramo `else` della cella **CONFIGURAZIONE**.

### Opzioni utili (dizionario `CFG`)

|Chiave|Default|Significato|
|-|-|-|
|`n_folds`|4|numero di fold della cross-validation|
|`test_size`|0.20|frazione del test set segregato|
|`imbalance`|`'weights'`|`'weights'` (loss pesata), `'sampler'` (oversampling), `'none'`|
|`monitor`|`'f1'`|metrica per l'early stopping: `'f1'` o `'loss'`|
|`color_norm`, `clahe`|`True`|attivano normalizzazione di Reinhard e CLAHE|
|`debug_per_class`|`None`|es. `50` per una prova veloce con poche immagini per classe|

### Paper

Il paper si compila da `paper/latex/` con `latexmk -pdf main.tex`, oppure caricando la cartella su Overleaf. Le istruzioni per rigenerare tabelle e figure sono in [`paper/README.md`](paper/README.md).

## Uso di strumenti di intelligenza artificiale

Durante il progetto sono stati usati strumenti di AI generativa (Claude, Anthropic) come supporto per:

* la scrittura e il debug del codice;
* la stesura e la revisione del testo del paper e di questo README;
* la produzione di figure e animazioni.

Scelte metodologiche, esecuzione degli esperimenti, verifica dei risultati e revisione finale sono state curate dagli autori, che si assumono la responsabilità del contenuto.

## Citazione del dataset

```bibtex
@article{acevedo2020dataset,
  author  = {Acevedo, Andrea and Merino, Anna and Alf{\'e}rez, Santiago and Molina, {\'A}ngel and Bold{\'u}, Laura and Rodellar, Jos{\'e}},
  title   = {A dataset of microscopic peripheral blood cell images for development of automatic recognition systems},
  journal = {Data in Brief},
  volume  = {30},
  pages   = {105474},
  year    = {2020},
  doi     = {10.1016/j.dib.2020.105474}
}
```

## Licenza

Il codice è distribuito con licenza MIT (vedi [LICENSE](LICENSE)). Il dataset resta soggetto alla licenza dei suoi autori e non è redistribuito qui.


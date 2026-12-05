# Does a CNN need to see the chart? Chart images vs numerical sequences on FI-2010

Group project for **20600 Deep Learning for Computer Vision**, Bocconi University (A.Y. 2026/27).

## Description

**Research question.** Given exactly the same information and the same normalisation, does a convolutional
network predict the mid-price direction of limit-order-book (LOB) data better when the data are drawn as
**pixel chart images** (in the style of Jiang, Kelly & Xiu, 2023) or when they are given as **numerical
sequences**?

**Approach.** From the FI-2010 benchmark we build, for every sample, an image and a numerical twin that contain
the same values. We compare an image 2D CNN with a numerical 1D CNN and with the same 2D CNN applied to the numbers,
on 4 representations, 5 horizons and 3 seeds, under 3 label definitions (540 trainings in total). We then study
where the models look (Grad-CAM, temporal masking) and how reliable the differences are (cluster bootstrap).

**Main findings.**
- Image CNNs are competitive but **not consistently better** than the same numbers: the differences are small,
  change sign with the horizon and the target, and images take about 15-20 times longer to train.
- Image and numerical models are both mainly sensitive to the same part of the input: **the most recent bars** of the window (this does not imply that they learn the same patterns).
- This dependence is much stronger with the official FI-2010 labels than with forward-only labels, which suggests
  that the official labels are closely tied to the price move already visible at the end of the window
  (a hypothesis: the exact FI-2010 labelling procedure could not be reconstructed).

## Repository structure

```
.
├── 1_FI2010_data_generation.ipynb         # data processing: FI-2010 files -> images + numbers (train/val/test)
├── 2_FI2010_images_vs_numbers.ipynb       # models, training and evaluation with the official labels
├── 3_FI2010_visual_analysis.ipynb         # activation maps, Grad-CAM, temporal masking
├── 4_FI2010_robustness.ipynb              # cluster bootstrap + forward-only labels, long horizons
├── 5_FI2010_forward_labels_matched.ipynb  # official-label analysis + forward-only labels, matched horizons
│
├── code/                                  # reusable modules imported by the notebooks
│   ├── fi2010_images.py                   #   loading, stock/day segments, OHLC bars, image and number rendering
│   ├── build_manifest.py                  #   finds and verifies the stock/day boundaries
│   ├── export_all.py                      #   writes train/val/test, checks all split rules, exports mid-prices
│   ├── fi2010_dataset.py                  #   PyTorch Dataset and the reference CNN2D / CNN1D models
│   ├── forward_labels.py                  #   forward-only labels, long horizons (notebook 4)
│   ├── forward_matched_labels.py          #   forward-only labels, matched horizons, exact integer arithmetic (notebook 5)
│   └── temporal_masking.py                #   masking procedure shared by notebooks 3, 4 and 5
│
├── data/                                  # generated dataset (output of notebook 1)
├── results/                               # notebook 2: tables, figures, one JSON per run (official labels)
├── visual_analysis/                       # notebook 3: Grad-CAM, activation maps, masking
├── results_forward/                       # notebook 4: bootstrap, forward labels (long horizons), one JSON per run
├── results_forward_matched_corrected/     # notebook 5: forward labels (matched horizons), label analysis, one JSON per run
│
├── hpc/                                   # SLURM scripts for the Bocconi HPC (notebooks 2-5)
├── requirements.txt
└── .gitignore
```

The result folders keep the names that the notebooks read and write, so every notebook runs without changes.

### Where each part of the pipeline lives

| Stage | Code |
|---|---|
| Data processing (segments, bars, images, numbers, labels) | `code/fi2010_images.py`, `code/build_manifest.py`, `code/export_all.py`, notebook 1 |
| Alternative targets | `code/forward_labels.py` (notebook 4), `code/forward_matched_labels.py` (notebook 5) |
| Model definition (CNN2D, CNN1D) | `code/fi2010_dataset.py`; the same definitions in notebook 2, section 3 |
| Training (Adam, class-weighted loss, early stopping) | notebook 2, sections 4 and 6; reused unchanged in notebooks 4 and 5 |
| Evaluation (macro-F1, per class, baselines, bootstrap) | notebooks 2, 4 and 5 |
| Interpretability (Grad-CAM, masking) | notebook 3, `code/temporal_masking.py` |

## Data

Source: **FI-2010** (Ntakaris et al., 2018), `NoAuction / 3.NoAuction_DecPre`, licence CC BY 4.0.
Five Finnish stocks (Nasdaq Nordic) over ten trading days; one row every 10 order-book events, with the 10 best ask
and bid prices and sizes and the official labels (Up / Stationary / Down) for k = 10, 20, 30, 50, 100 events.

- **Split by day, never mixed:** days 1-6 train (41,726 samples), day 7 validation (7,178), days 8-10 test (27,041).
  Every window, including the future needed by the label, stays inside one stock and one day.
- **Sample:** the last 100 best-bid rows -> 20 OHLC bars of 5 rows, min-max scaled inside the window (causal).
- **Representations** (each as an image and as the same numbers):

| | Image | Numbers | Content |
|---|---|---|---|
| A | 64×60 | 4×20 | OHLC bars |
| B | 64×60 | 5×20 | A + 20-bar moving average |
| B′ | 64×60 | 5×20 | A + expanding mean inside the window |
| C | 60×60 | 20×20 | log order-book sizes, 10 ask + 10 bid levels |

`data/` contains the generated dataset (`train/val/test.npz` with all images, numbers, labels and metadata,
the per-sample index files, the verified stock/day manifest with SHA-256 of the source files, `mid_prices.npz`,
the forward labels of notebook 4 (`labels_forward.npz`) and of notebook 5 (`labels_forward_matched_corrected.npz`,
with its diagnostics in `labels_forward_matched_corrected_summary.json`). The fingerprint of the notebook 5 labels
is stored in `results_forward_matched_corrected/label_manifest.json`.

### Raw data (needed only to rebuild `data/` with notebook 1)

The raw files are not in this repository. Download the FI-2010 benchmark from Fairdata
(https://etsin.fairdata.fi/dataset/73eb48d7-4dbc-4a10-a52a-da745b47a649), open the folder
`NoAuction/3.NoAuction_DecPre` and copy these 11 files into a folder `FI2010_raw/` in the repository root,
next to the notebooks:

```
FI2010_raw/
├── Train_Dst_NoAuction_DecPre_CF_1.txt      # day 1
├── Train_Dst_NoAuction_DecPre_CF_7.txt      # days 1-7 (used for training and validation samples)
└── Test_Dst_NoAuction_DecPre_CF_1.txt ... Test_Dst_NoAuction_DecPre_CF_9.txt   # day k+1 (days 8-10 = CF_7, CF_8, CF_9)
```

`data/segments_verified.sha256.txt` lists the SHA-256 of the 11 expected files, so you can check that you
downloaded exactly the same version. `FI2010_raw/` is excluded by `.gitignore`.

## Setup

Tested with Python 3.11 (HPC) and 3.13 (laptop), PyTorch 2.15 with CUDA.

```bash
conda create -n fi2010 python=3.11 -y
conda activate fi2010
pip install -r requirements.txt
```

## How to reproduce

1. **Data (notebook 1, optional).** `data/` is already included. To rebuild it, put the raw files in `FI2010_raw/`
   (see "Raw data" above) and run notebook 1 (about 6 minutes on CPU).
2. **Main experiment (notebook 2, GPU).** 180 trainings, about 1.5-2 hours on one GPU.
3. **Visual analysis (notebook 3).** Needs the model checkpoints written by notebook 2.
4. **Robustness (notebooks 4 and 5, GPU).** 180 trainings each; notebook 5 also reads the outputs of notebooks 3 and 4.

On the Bocconi HPC, from the repository folder:

```bash
mkdir -p logs
j2=$(sbatch --parsable hpc/run_notebook.sh)                              # notebook 2 -> results/
j3=$(sbatch --parsable --dependency=afterok:$j2 hpc/run_notebook3.sh)    # notebook 3 -> visual_analysis/
j4=$(sbatch --parsable --dependency=afterok:$j3 hpc/run_notebook4.sh)    # notebook 4 -> results_forward/
sbatch --dependency=afterok:$j4 hpc/run_notebook5.sh                    # notebook 5 -> results_forward_matched_corrected/
```

Each script saves an executed copy of its notebook. Finished runs are skipped if a job is resubmitted.
On a laptop, `QUICK = True` (notebooks 2 and 4) or `FI2010_QUICK=1` (notebook 5) runs a short check.

**Reproducibility.** Fixed seeds (0, 1, 2) for weights and batch order; the split, the scaling and all thresholds
use training data only; validation is used only for early stopping and for tuning the baselines; the test
set is used once. Notebook 3 checks that the reloaded checkpoints reproduce the notebook 2 test results
(largest macro-F1 difference 0.0003). Small differences can still arise from GPU non-determinism.

**Per-run results.** Every training run has its own JSON file in the result folders (`<model>_k<horizon>_s<seed>.json`,
180 per folder): configuration, training history, validation and test metrics, per-class scores and confusion
matrices. The notebooks rebuild their tables from these files.

**Large files not included.** Model checkpoints and per-sample predictions (about 550 MB) are recreated by
notebooks 2, 4 and 5. They are needed only to re-run notebook 3 and the bootstrap cells without retraining.
Note: if the JSON files of a run are present without its checkpoint and predictions, notebooks 2 and 5 retrain
that run, while notebook 4 skips it only if its test predictions exist.

## Results

Test macro-F1, representation A, mean of 3 seeds. Values are comparable only **within** a label definition.

| Labels | k | Image, 2D CNN | Numbers, 1D CNN | Numbers, 2D CNN |
|---|---|---|---|---|
| Official | 10 | 0.620 | 0.602 | 0.618 |
| Official | 100 | 0.738 | 0.757 | 0.756 |
| Forward, long (h = k rows) | 10 | 0.410 | 0.404 | 0.414 |
| Forward, long (h = k rows) | 100 | 0.395 | 0.385 | 0.382 |
| Forward, matched (h = k/10 rows) | 10 | 0.398 | 0.383 | 0.370 |
| Forward, matched (h = k/10 rows) | 100 | 0.464 | 0.458 | 0.463 |

Macro-F1 lost by the image CNN when the last 5 of 20 bars are masked (A, k = 10): **0.335** with the official labels, 0.120 with forward long labels, 0.091 with forward matched labels. Older bars matter very little (at most 0.006 with the official labels and 0.024 with the forward labels).

Full tables: `results/table_macro_f1.csv`, `results_forward/table_macro_f1_forward.csv`,
`results_forward_matched_corrected/table_macro_f1_forward_matched.csv`; bootstrap intervals in
`results_forward/bootstrap_*.csv` and `results_forward_matched_corrected/bootstrap_*.csv`; interpretability in
`visual_analysis/`.

## Limitations

- Short dataset: 5 stocks and 10 trading days; the test days are calmer (more Stationary) than the training days.
- Images show only the best bid, while the labels use the mid-price (the same for images and numbers).
- Bootstrap intervals use only 15 stock-day groups and do not include seed variability.
- Grad-CAM is an approximate attribution and masking creates artificial inputs: neither gives causal explanations.
- Stock boundaries on test days 8-10 are found from price jumps; stocks 2 and 4 have very similar price levels.
- No hyperparameter tuning: all models use the same settings, which keeps the comparison fair.

## References

- Ntakaris, Magris, Kanniainen, Gabbouj, Iosifidis (2018). *Benchmark dataset for mid-price forecasting of limit
  order book data with machine learning methods.* Journal of Forecasting, 37(8).
- Zhang, Zohren, Roberts (2019). *DeepLOB: Deep convolutional neural networks for limit order books.* IEEE
  Transactions on Signal Processing, 67(11).
- Jiang, Kelly, Xiu (2023). *(Re-)Imag(in)ing price trends.* The Journal of Finance, 78(6).
- Selvaraju et al. (2017). *Grad-CAM: Visual explanations from deep networks via gradient-based localization.* ICCV.

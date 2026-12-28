# Environmental Sound Classification on ESC-50 Using Calibrated Fusion of AST and Partially Fine-Tuned BEATs Models

**Author** · Mohammadali Lotfikooshali  
**Course** · Speech and Speaker Recognition  
**Program** · M.Sc. in Computer Engineering (Artificial Intelligence)  
**University** · Islamic Azad University, Central Tehran Branch, Tehran, Iran

**97.40% accuracy · 97.394% macro-F1 · 1,948 of 2,000 clips classified correctly**

The [notebook](ESC50_AST_BEATs.ipynb) combines a frozen Audio Spectrogram Transformer (AST) with two partially fine-tuned BEATs models. The [prediction file](results/final_2000_predictions.csv) contains one held-out prediction per clip. You can check the reported results and regenerate the figures without loading any model weights or audio.

## Verify the results

Run the following command from the repository root with Python 3.9 or later. It uses only the standard library.

```bash
python verify_results.py
```

The [verification script](verify_results.py) compares the true and predicted labels for every clip. It checks the fold assignments against the filename prefixes, confirms eight clips per class in each fold, and compares the recomputed scores with the [overall metrics](results/metrics.json), [fold scores](results/fold_scores.csv) and [50-class report](results/class_report.csv).

| Outer fold | Clips | Correct | Errors | Accuracy | Macro-F1 |
|:--|--:|--:|--:|--:|--:|
| 1 | 400 | 386 | 14 | 96.50% | 96.318% |
| 2 | 400 | 395 | 5 | 98.75% | 98.745% |
| 3 | 400 | 387 | 13 | 96.75% | 96.733% |
| 4 | 400 | 394 | 6 | 98.50% | 98.482% |
| 5 | 400 | 386 | 14 | 96.50% | 96.472% |
| **Pooled** | **2,000** | **1,948** | **52** | **97.40%** | **97.394%** |

The pooled macro-F1 is the mean of the 50 class F1 scores computed after combining all held-out predictions. The evaluation covers the five official ESC-50 folds. Generalization to an independent dataset remains untested.

![Accuracy and macro-F1 by outer fold. Fold 2 had the highest accuracy at 98.75%.](results/paper_figures/Fig03_fold_accuracy_macro_f1.png)

## Recreate the figures on CPU

In a fresh Python environment, run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python -m jupyterlab ESC50_AST_BEATs.ipynb
```

In a **fresh kernel**, run only the code cell marked **6.1** between Sections 6 and 7. It reads `results/final_2000_predictions.csv` and writes three 300 dpi PNGs to [results/paper_figures](results/paper_figures/). If multiple runs are present, set the last line of the cell to `plot_esc50_figures(predictions_csv="results/final_2000_predictions.csv")` to select the bundled predictions.

<details>
<summary>Figure 4 · Confusion matrix across all five folds</summary>

Rows represent true classes and columns represent predictions. Axis indices follow the alphabetical order of the class labels in the class report. Each row represents 40 clips.

![Aggregated 50-by-50 confusion matrix with true classes on the vertical axis](results/paper_figures/Fig04_confusion_matrix.png)

</details>

<details>
<summary>Figure 5 · F1 scores for the first ten classes alphabetically</summary>

The chart uses the first ten class rows in the report. Seven reached 100% F1. Airplane scored 89.2%, with 37 true positives, 6 false positives and 3 false negatives.

![Per-class F1 scores for airplane through clapping](results/paper_figures/Fig05_first_10_class_f1.png)

</details>

## Method

The ensemble estimates a probability distribution over 50 classes for each five-second clip.

| Branch | Parameters fitted on ESC-50 | Calibration | Final contribution |
|:--|:--|:--|--:|
| AST | Feature standardizer and logistic regression on frozen CLS embeddings | Temperature scaling | 45% |
| BEATs-4 | Encoder blocks 9–12 and classification head | Temperature scaling | 45% |
| BEATs-6 | Encoder blocks 7–12 and classification head | None | 10% |

For each outer fold, the notebook holds out 400 clips. It uses 1,200 clips for initial training and the lowest-numbered remaining fold of 400 clips for inner validation. This step selects the logistic regression regularization parameter and the number of training epochs for each BEATs branch.

For AST and BEATs-4, the notebook fits temperatures on two stratified halves of the validation fold and takes their geometric mean separately for each branch. The selected classifiers are refitted on all 1,600 development clips. The ensemble averages the two calibrated distributions and combines that average with BEATs-6 at a 90/10 ratio.

## Train a new ensemble

The repository includes the training code and saved evaluation outputs. Model checkpoints, fitted classifiers, audio and probability caches are excluded.

1. Install CUDA-enabled PyTorch and a matching torchaudio build. Run `python -m pip install -r requirements-training.txt`. The dependency list describes the setup and does not pin the complete original environment.
2. The default project directory for a fresh checkout is `ESC50_End_to_End_Project/`. Set the environment variable `ESC50_PROJECT_ROOT` before starting Jupyter to choose another directory.
3. Place a trusted [BEATs](https://github.com/microsoft/unilm/tree/master/beats) Iter3+ AS2M initialization at `<project root>/models/BEATs/BEATs_iter3_plus_AS2M.pt`. The training code expects a backbone checkpoint with `finetuned_model=False`. Check the source of the checkpoint before loading it.
4. Run Sections 1–6 in order. The notebook looks for [ESC-50](https://github.com/karolpiczak/ESC-50), the BEATs implementation and the [pretrained AST model](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593). Missing resources may require network access.
5. New runs write to `<project root>/esc50_retrained_calibrated_ensemble_v2/`. Run `python verify_results.py "<run directory>/results"` to check a new evaluation. Run cell 6.1 immediately after Section 6 to plot that run.

Existing checkpoints and matching caches can be reused. Choose a separate project directory for a clean retraining run. Training results may vary with the hardware, dependencies and numerical execution.

### Optional Gradio demo

Section 7 loads five fitted AST classifiers, ten BEATs checkpoints, five calibration files and the run protocol. Set `GUI_RUN_DIR` to a completed local run. The demo averages five fold ensembles on an input recording. The paper's evaluation instead uses the single held-out prediction for each clip.

## Source of the included results

The overall metrics come from the saved Section 6 output. The fold table and class report were regenerated from the archived predictions using Section 6, and the figures were regenerated using Section 6.1. The public notebook retains the recorded evaluation outputs. It replaces machine-specific paths, omits local runtime logs and requires a local BEATs initialization for training.

The verification script checks the published numbers against the stored predictions. It does not rerun training or establish how the original models were trained.

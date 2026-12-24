# TuniFrag

**TuniFrag: A Benchmark of Subword Tokenizer Fragmentation Effects in Fine-Tuned Transformer Encoders for North African Arabizi**

TuniFrag couples 11,590 Tunisian social-media posts (62.5% Arabizi / Latin script, 35.8% Arabic script) with a
leakage-controlled evaluation protocol, and compares **18 systems** on identical exact-text-grouped folds.
This repository holds the labels' documentation, fold assignments, out-of-fold predictions, result tables and code.

**Authors / contact:** Mahjoubi Azer (mahjoubiazer@gmail.com) · Samawel Jaballi, LaBRI, University of Bordeaux (samawel.jaballi@u-bordeaux.fr)

## Dataset and labels

- Raw merged dataset provided by **Samawel Jaballi** (LaBRI, University of Bordeaux).
- `label_binary`: `0` = reliable / positive / satisfied statement (non-complaint); `1` = **negative claim**
  (misinformation, complaint, accusation or dissatisfaction). Without external evidence a false negative claim
  cannot be told apart from a justified complaint, so the scheme groups them; the original codebook label name
  "misinformation" is kept in the files, but the task is not independent fact-checking.
- Labels were pre-labelled locally with Ollama. Four candidates were compared (Llama 3.1 8B, Llama 3.1 70B,
  Jais 13B, Qwen 2.5 7B); **Qwen 2.5 7B** performed best and was retained. Its raw agreement with the final
  labels was **93.6%**; the remaining **6.4%** were corrected. Mahjoubi Azer and Samawel Jaballi each reviewed every post independently;
  posts where their labels differed were resolved jointly, so the final labels are 100% human-verified.
- Twenty exact-text groups (74 rows) with conflicting labels are excluded from the modeling sample.
- Details: [`DATASHEET.md`](./DATASHEET.md), [`annotation_guidelines.md`](./annotation_guidelines.md), [`prompts/`](./prompts/).

---

## 1. What the study does

We compare 18 classifiers for binary label prediction on 11,590 mostly Tunisian
social-media posts (62.5% Latin-script/Arabizi, 35.8% Arabic-script, 1.7% mixed):

| Family | Models |
|---|---|
| Lexical | TF–IDF word 1–2, character 2–4 / 3–5 / 4–6, word + character; LinearSVC, logistic regression, multinomial / complement naive Bayes |
| Neural (from scratch) | TextCNN, packed BiLSTM |
| Frozen encoders | MARBERT, XLM-R base (mean-pooled features + LinearSVC) |
| Fully fine-tuned encoders | MARBERT, MARBERTv2, XLM-R base, CAMeLBERT-DA, DziriBERT |

All models use **the same exact-text-grouped five-fold cross-validation**, repeated with
seeds 13, 29 and 47, so every post gets one out-of-fold prediction per model and seed and
no identical text ever crosses train/validation/test. Comparisons use cluster bootstrap
intervals (1,000 resamples), paired group-swap tests (5,000 permutations) and Holm correction.

**Main results** (macro-F1, mean ± SD over three seeds)

| Model | Macro-F1 |
|---|---|
| XLM-R (fine-tuned) | **0.9026 ± 0.0021** |
| DziriBERT (fine-tuned) | 0.8873 ± 0.0008 |
| MARBERT (fine-tuned) | 0.8851 ± 0.0016 |
| MARBERTv2 (fine-tuned) | 0.8850 ± 0.0005 |
| Word + character TF–IDF + LinearSVC | 0.8829 ± 0.0007 |
| Character 3–5 TF–IDF + LinearSVC | 0.8781 ± 0.0018 |
| CAMeLBERT-DA (fine-tuned) | 0.8692 ± 0.0032 |
| XLM-R (frozen) + LinearSVC | 0.8508 ± 0.0010 |
| MARBERT (frozen) + LinearSVC | 0.8370 ± 0.0004 |

Fine-tuned XLM-R is the only model that beats both lexical references in every seed
(Holm-adjusted p = 0.0030). Tokenizer fertility on Latin-script posts orders the encoders
exactly as their scores do (XLM-R 1.44 subwords/word … CAMeLBERT-DA 3.28).

**Robustness checks (seed 13, same folds).** A learning-rate search (1e-5 / 2e-5 / 3e-5, up to 6 epochs,
selected per fold on inner validation) leaves the conclusions unchanged: XLM-R 0.9045 vs 0.9048 at 2e-5
(Holm p = 1.00), still +0.0223 over the hybrid (Holm p = 0.0008). A few-shot **Llama 3.2 3B** baseline
(8 examples per fold, Ollama, temperature 0) reaches only **0.7305** macro-F1, below every trained system (three-seed means 0.8370–0.9026; on the
same seed-13 folds it is 0.1743 below XLM-R, 0.1516 below word+char and 0.1462 below char 3–5 fixed,
Holm p = 0.0006). Files: [`results/lr_search/`](./results/lr_search/),
[`results/llm_fewshot/`](./results/llm_fewshot/). Values in the article that are not in the other result
files (fine-tuned paired tests, scores by script, tokenizer coverage, routing, error overlap, per-tag script
shares) are in [`results/analysis/`](./results/analysis/).

---

## 2. Repository structure

```
README.md                      this file
DATASHEET.md                   dataset documentation (provenance, labels, permissions)
annotation_guidelines.md       label definitions, validation and conflict rules
prompts/                       Ollama pre-labelling prompt and model-selection notes
LICENSE, LICENSE-DATA          MIT (code) and CC-BY-4.0 (metadata, splits, predictions)
requirements.txt               Python packages and versions
data/                          place modeling_progress.csv here (see data/README.md)
folds/grouped_folds.csv        exact fold assignment of every post, for all three seeds
code/
  run_expanded_suite.py        lexical, neural and frozen-encoder models (Tables 2-4)
  combine_multiseed_results.py merges the three seeds; bootstrap + paired tests (Table 3)
  run_character_ablation.py    fixed-range n-gram ablation (Tables 5-6)
  finetuning_pilot.py          CPU throughput pilot (Table 7)
  finetune_grouped_cv.py       full fine-tuning of the encoders on the same folds (Table 9)
  fewshot_llm.py               few-shot LLM baseline via Ollama
  build_figures.py, build_ablation_figure.py   figures
  run_on_windows.bat, run_marbertv2.bat, run_lr_search.bat, run_llm_fewshot.bat
                               one-click Windows launchers (Miniconda + NVIDIA GPU)
analysis/
  paired_tests_finetuned.py    fine-tuned vs lexical paired tests, language subgroups,
                               script-routed combination (Tables 9-10, Section 5.7)
  tokenizer_coverage.py        tokenizer fertility / UNK / truncation by script (Table 11)
predictions/
  finetuned_oof_predictions.csv.gz         out-of-fold predictions of every fine-tuned run
                                           (model, seed, fold, row, pred)
  lexical_ablation_oof_predictions.csv.gz  out-of-fold predictions of the ablation models
results/                       every aggregate table reported in the paper (CSV / JSON)
```

No file in this repository contains post text. Predictions are linked to posts only by
row index into the cleaned sample (see Section 4).

---

## 3. Setup

```bash
conda create -n ftstudy python=3.12 -y && conda activate ftstudy
pip install torch --index-url https://download.pytorch.org/whl/cu124   # or the CPU build
pip install -r requirements.txt
```

Put the dataset at `data/modeling_progress.csv` (SHA-256
`8dd80e440eef9064ec07b618c45be943d472b854d921a585a19f2caf2b48b9bc`).
All scripts check the row count (11,590 after cleaning) and the fine-tuning script stops
if the reference model does not reproduce the paper's per-seed scores, which guarantees
identical folds.

**Hardware used.** Lexical, neural and frozen models: CPU. Fine-tuning: one NVIDIA
GeForce RTX 3050 Laptop GPU (4 GB). Median time per fine-tuning fit: MARBERT 585 s,
MARBERTv2 781 s, XLM-R 2,050 s, CAMeLBERT-DA 311 s, DziriBERT 289 s (15 fits per model).

---

## 4. Data preparation (applied identically by every script)

1. keep rows with a non-missing `label_binary` and non-empty `text_original` and `text_normalized` (11,664 rows);
2. drop **all** rows of the 20 `text_normalized` groups that carry both labels (74 rows);
3. reset the index → 11,590 rows; `row` in `folds/grouped_folds.csv` and in the prediction
   files refers to this cleaned order (`source_row_index` maps back to the original CSV).

Folds: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)` on
`claim_group_id`; inside each outer training set, the first fold of
`StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed+100+fold)` is the
validation partition. `folds/grouped_folds.csv` stores the result
(`seed<s>_test_fold`, `seed<s>_val_in_fold`) so the splits can be used without rerunning this code.

---

## 5. Reproducing the paper

| Paper item | Command |
|---|---|
| Tables 2–4, Figures 2–7 (main comparison, paired tests, source transfer) | `python code/run_expanded_suite.py --seed 13` (and 29, 47), then `python code/combine_multiseed_results.py` |
| Tables 5–6, Figure 8 (n-gram ablation) | `python code/run_character_ablation.py` |
| Table 9 (fine-tuned encoders) | `python code/finetune_grouped_cv.py --csv data/modeling_progress.csv --outdir results_ft --models marbert,xlmr,camelbert_da,dziribert,marbertv2` |
| Table 9 paired tests vs both references, Table 10, script routing | `python analysis/paired_tests_finetuned.py` |
| Table 11 (tokenizer coverage) | `python analysis/tokenizer_coverage.py` |
| Learning-rate search | `code/run_lr_search.bat`, or `finetune_grouped_cv.py --seeds 13 --max-epochs 6 --lr 1e-5 --tag lr1e-5` (and 3e-5) |
| Few-shot LLM baseline | `code/run_llm_fewshot.bat`, or `python code/fewshot_llm.py --model llama3.2:3b` with Ollama running |

Fine-tuning is resumable: each finished (model, seed, fold) is saved before the next
starts, so an interrupted run continues where it stopped.

Model checkpoints (Hugging Face Hub revisions used):

| Model | Hub id | Revision |
|---|---|---|
| MARBERT | `UBC-NLP/MARBERT` | `88e1fa192dd723cf0b3563500aec46209762eb22` |
| MARBERTv2 | `UBC-NLP/MARBERTv2` | `fe88db9db8ccdb0c4e1627495f405c44a5f89066` |
| XLM-R base | `FacebookAI/xlm-roberta-base` | `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089` |
| CAMeLBERT-DA | `CAMeL-Lab/bert-base-arabic-camelbert-da` | `231698eab9ebf0ae7b518a64277b81b2fe829f2d` |
| DziriBERT | `alger-ia/dziribert` | `4722886048b304627caaeed800733e6376f5d13d` |

---

## 6. Limitations (summary)

The target is agreement with the file's recorded labels, not verified factual truth;
two source tags supply 97.73% of the sample; grouping covers exact normalized text only;
each encoder was fine-tuned with one configuration in the main run. See the paper's
limitations section and `DATASHEET.md`.

## 7. Citation

```bibtex
@misc{azer2026tunifrag,
  title        = {TuniFrag: A Benchmark of Subword Tokenizer Fragmentation Effects in Fine-Tuned Transformer Encoders for North African Arabizi},
  author       = {Azer, Mahjoubi and Jaballi, Samawel},
  year         = {2026},
  howpublished = {GitHub repository},
  url          = {https://github.com/MahjoubiAzer1/arabic-social-media-finetuning},
  note         = {Dataset provided by LaBRI; binary labels pre-labelled with Qwen 2.5 7B via Ollama and human-verified/adjudicated by the authors}
}
```

## 8. License

Code: MIT ([`LICENSE`](./LICENSE)). Dataset metadata, derived splits and predictions: CC-BY-4.0 ([`LICENSE-DATA`](./LICENSE-DATA)). Raw text remains subject to each original source licence.

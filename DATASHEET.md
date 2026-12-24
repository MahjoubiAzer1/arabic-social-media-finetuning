# Datasheet for TuniFrag (`modeling_progress.csv`)

## Motivation
- **Purpose:** Comparative benchmark of Arabic, Tunisian Arabic, and Arabizi social-media classifiers under grouped five-fold cross-validation.
- **Target (`label_binary`):** File-supplied binary label mapped as:
  - `0` = reliable / positive / satisfied statement (non-complaint);
  - `1` = **negative claim**: misinformation, complaint, accusation or dissatisfaction (codebook label name: "misinformation").
  - Records with empty `label_binary` (`not_applicable`, `ambiguous`) are excluded from the binary modeling sample.
- **Scope:** The endpoint is prediction of the **file-supplied `label_binary`**. It is not independent external fact-checking. The paper calls label 1 a "negative claim": without external evidence a false negative claim cannot be told apart from a justified complaint, so the scheme groups them. "Misinformation" is kept only as the codebook label name.

## Composition
- **Original file:** 60,000 rows across 10 recorded `source_dataset` tags (`CTAB`, `TD_Multi`, `TSAC`, `TUNIZI`, `CSTA`, `TArC`, `PoliTun`, `BOUTEF`, `hatetune.tn`, `bully.tn`).
- **Binary analysis subset:** 11,590 rows (6,433 `label_binary = 0`; 5,157 `label_binary = 1`) after:
  - requiring populated `label_binary` and nonempty `text_original` and `text_normalized` (11,664 rows);
  - excluding 20 `text_normalized` groups (74 rows) that contained conflicting binary labels.
- **Recorded language/script:** ~62.5% Latin/Arabizi, ~35.8% Arabic-script, ~1.7% mixed.
- **Source concentration:** `CTAB` (5,906) and `TD_Multi` (5,421) account for 97.73% of the binary subset. `TD_Multi` is dominated by consumer/service/app reviews (e.g., Jumia, Orange, BT, BIAT) with both positive and complaint/negative texts.

## Collection Process & Provenance
- **Raw merged file provider:** Samawel Jaballi, LaBRI laboratory, University of Bordeaux (`samawel.jaballi@u-bordeaux.fr`).
- **Source-tag caveat:** Recorded `source_dataset` values are metadata from the supplied CSV and do not independently verify original release provenance. Original releases such as TSAC, TUNIZI, and TArC annotate sentiment or morpho-syntax, not veracity; `label_binary` reflects the separate labelling step described below.

## Annotation & Label Validation Pipeline
- **Step 1 — Local model selection (Ollama):**
  - Candidate models compared: Llama 3.1 8B, Llama 3.1 70B, Jais 13B, Qwen 2.5 7B.
  - **Qwen 2.5 7B** performed best on the validation sample and was retained for the full pre-labelling pass.
  - Prompt, output schema, and settings: `prompts/annotate_label_binary.txt` and `prompts/README.md`.
- **Step 2 — Full human verification and adjudication:**
  - Validators: **Mahjoubi Azer** (`mahjoubiazer@gmail.com`) and **Samawel Jaballi** (`samawel.jaballi@u-bordeaux.fr`).
  - Procedure: both authors independently reviewed every pre-labelled post; a script flagged the posts where their two labels differed, and these were resolved jointly.
  - Raw agreement between Qwen 2.5 7B outputs and final adjudicated labels: **93.6%**.
  - The remaining **6.4%** erroneous or uncertain outputs were corrected and adjudicated to consensus by both validators.
  - Final released `label_binary` reflects **100% human-verified/adjudicated labels**.
- **Step 3 — Conflict screening:**
  - 20 exact-text (`text_normalized` / `claim_group_id`) groups covering 74 rows had conflicting binary labels and were excluded from the modeling sample. The original CSV is unchanged.

## Uses & Limitations
- **Intended use:** Grouped cross-validation benchmarking (five-fold `StratifiedGroupKFold`, seeds 13, 29, 47), source-tag transfer between `CTAB` and `TD_Multi`, and subgroup analysis by script/language/topic/source.
- **Limitations:**
  - Labels are LLM-assisted (Qwen 2.5 7B via Ollama) and double-checked independently by both authors with joint resolution of disagreements.
  - `TD_Multi` and `CTAB` dominate; small-source subgroups are descriptive only.
  - Exact-text grouping controls duplicate normalized strings, not paraphrase or semantic-claim equivalence.
  - The endpoint is agreement with the file-supplied human-verified `label_binary`, not independent factual verification.

## Distribution & Licences
- **Code licence:** MIT (`LICENSE`).
- **Dataset metadata / derived splits:** CC-BY-4.0 (`LICENSE-DATA`).
- **Original source terms:** Governed by each `source_dataset` release (CTAB, TD_Multi, TSAC, TUNIZI, CSTA, TArC, PoliTun, BOUTEF, hatetune.tn, bully.tn). Where redistribution of raw text is restricted, release IDs/hashes, splits, and derived features only.

## Maintenance & Contact
- **Contact 1:** Mahjoubi Azer — `mahjoubiazer@gmail.com`
- **Contact 2 (data provider, LaBRI):** Samawel Jaballi — `samawel.jaballi@u-bordeaux.fr`
- **Version:** Current public release reflects the human-verified Qwen 2.5 7B-assisted labels. Earlier unverified label files are deprecated.

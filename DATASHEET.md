# Datasheet: `modeling_progress.csv`

Structured after *Datasheets for Datasets* (Gebru et al.). Facts that can be read from the
file itself are filled in. Items marked **[TO FILL]** need information that only the data
owners or annotators have; reviewers will look for them.

---

## 1. Motivation

- **Purpose.** Binary label prediction on North African, mostly Tunisian, social-media
  posts, used to compare lexical, neural and Transformer classifiers under grouped evaluation.
- **Creators / funding.** [TO FILL]

## 2. Composition

- **File:** `modeling_progress.csv`, 60,000 rows,
  SHA-256 `8dd80e440eef9064ec07b618c45be943d472b854d921a585a19f2caf2b48b9bc`.
- **Columns:** `post_id`, `text_original`, `text_normalized`, `language`, `script`,
  `code_switching`, `topic`, `label`, `label_binary`, `source_dataset`, `claim_group_id`, `split`.
- **Labels (`label`):** `not_applicable` 41,143 · `ambiguous` 7,193 · `reliable` 6,476 ·
  `misinformation` 5,188. `label_binary` = 0 (reliable) / 1 (misinformation); empty otherwise.
- **Analysis sample:** 11,590 posts (6,433 label 0 · 5,157 label 1) after removing 74 rows in
  20 exact-text groups with conflicting labels.
- **Script (`language`) in the sample:** latin 7,243 (62.5%) · arabic 4,148 (35.8%) · mixed 199 (1.7%).
- **Topics in the sample:** commerce 3,118 · technology 3,092 · service 1,982 · security 1,144 ·
  transport 851 · other 814 · finance 347 · health 103 (others smaller).

| `source_dataset` | Rows in file | Label 0 in sample | Label 1 in sample | Original resource / licence |
|---|---:|---:|---:|---|
| CTAB | 13,874 | 3,278 | 2,628 | [TO FILL] |
| TD_Multi | 10,999 | 3,042 | 2,379 | [TO FILL] |
| TSAC | 13,564 | 45 | 65 | Medhaffar et al. 2017 (sentiment) · licence [TO FILL] |
| TUNIZI | 6,381 | 19 | 24 | Fourati et al. 2020 (Arabizi sentiment) · licence [TO FILL] |
| CSTA | 5,494 | 29 | 27 | [TO FILL] |
| TArC | 4,352 | 1 | 1 | Gugliotta & Dinarelli 2020 · licence [TO FILL] |
| PoliTun | 3,000 | 2 | 5 | [TO FILL] |
| BOUTEF | 2,000 | 15 | 14 | [TO FILL] |
| hatetune.tn | 168 | 2 | 14 | [TO FILL] |
| bully.tn | 168 | 0 | 0 | [TO FILL] |

- **Duplicates.** `claim_group_id` maps one-to-one to `text_normalized`; 410 sample rows have
  exact text present under more than one source tag.
- **Personal information.** [TO FILL: do posts contain names, handles, phone numbers? How were they handled?]

## 3. Collection and annotation

- **How were posts collected, and when?** [TO FILL]
- **What does `text_normalized` change relative to `text_original`?** [TO FILL]
- **Who assigned `label` (number of annotators, native speakers, background)?** [TO FILL]
- **Annotation guidelines — definition of `reliable`, `misinformation`, `ambiguous`,
  `not_applicable`, with examples:** [TO FILL]
- **Were labels assigned per post or inherited from the source corpora? How were source
  labels mapped (e.g., from sentiment classes)?** [TO FILL]
- **Was there human review / adjudication? Inter-annotator agreement (e.g., Cohen's κ on a
  double-annotated subset)?** [TO FILL]
- **How were `language`, `script`, `topic` and `code_switching` assigned (manual, automatic)?** [TO FILL]

## 4. Known issues

- 20 exact-text groups (74 rows) carry both labels; they are excluded from the analysis, not adjudicated.
- Two tags (CTAB, TD_Multi) supply 97.73% of the analysis sample.
- The `split` column in the file is not used; all splits are regenerated (see `folds/`).

## 5. Distribution and permissions

- **Can the text be redistributed?** [TO FILL — depends on each source corpus's licence and
  platform terms]. If not, release only `post_id`, `claim_group_id`, labels and
  `folds/grouped_folds.csv`, plus instructions to rebuild the text from the original corpora.
- **Licence of the released file:** [TO FILL]
- **Contact for questions / takedown requests:** [TO FILL]

## 6. Intended and prohibited uses

- Intended: research on Arabic / Arabizi text classification and evaluation methodology.
- Not intended: automated moderation, censorship or content removal without human review;
  any claim that `label_binary` represents verified factual truth.

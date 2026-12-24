"""Draw the error-analysis sample of Online Resource 1, Sect. S6.

Selects posts misclassified by BOTH fine-tuned XLM-R and word+char TF-IDF in all three seeds,
samples up to N posts stratified by recorded language tag, and writes an annotation sheet.
Requires the raw file data/modeling_progress.csv (not redistributed) inside the repository.

    python sample_errors.py --repo <repo path> --n 120 --out error_sample_sheet.csv
"""
import argparse
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True)
ap.add_argument("--n", type=int, default=120)
ap.add_argument("--seed", type=int, default=2026)
ap.add_argument("--out", default="error_sample_sheet.csv")
a = ap.parse_args()
R = a.repo.rstrip("/") + "/"

# cleaned corpus, same rules as every experiment script (README, Sect. 4)
raw = pd.read_csv(R + "data/modeling_progress.csv")
ok = raw.label_binary.notna() & raw.text_original.fillna("").str.strip().ne("") & raw.text_normalized.fillna("").str.strip().ne("")
d = raw[ok].copy()
conf = d.groupby("text_normalized").label_binary.nunique()
d = d[~d.text_normalized.isin(conf[conf > 1].index)].reset_index().rename(columns={"index": "source_row_index"})
assert len(d) == 11590, len(d)
d["row"] = np.arange(len(d))

ft = pd.read_csv(R + "predictions/finetuned_oof_predictions.csv.gz")
lex = pd.read_csv(R + "predictions/lexical_ablation_oof_predictions.csv.gz")
lex = lex[lex.model == "word_char_3_5"].merge(d[["source_row_index", "row"]], on="source_row_index")
gold = d.set_index("row").label_binary.astype(int)

both = None
for s in (13, 29, 47):
    x = ft[(ft.model == "xlmr") & (ft.seed == s)].set_index("row").pred
    h = lex[lex.seed == s].set_index("row").y_pred
    w = set(x.index[x != gold.loc[x.index]]) & set(h.index[h != gold.loc[h.index]])
    both = w if both is None else both & w
cand = d[d.row.isin(both)]
print(f"posts misclassified by both systems in all seeds: {len(cand)}")

frac = a.n / len(cand)
sample = cand.groupby("language", group_keys=False).apply(
    lambda g: g.sample(max(1, round(len(g) * frac)), random_state=a.seed))
cols = ["row", "source_row_index", "source_dataset", "language", "topic", "label_binary", "text_original"]
sheet = sample[[c for c in cols if c in sample.columns]].copy()
for c in ["category_annotator_A", "category_annotator_B", "category_final", "english_gloss", "notes"]:
    sheet[c] = ""
sheet.to_csv(a.out, index=False)
print(f"wrote {len(sheet)} posts to {a.out}")
print("Categories: 1 implicit/ironic negativity, 2 mixed evaluation, 3 missing context, "
      "4 code-switching, 5 Arabizi spelling/digit ambiguity, 6 label noise, 7 other")

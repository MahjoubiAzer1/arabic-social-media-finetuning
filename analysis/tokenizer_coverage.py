#!/usr/bin/env python3
"""Tokenizer fertility, unknown-token rate and truncation by script subset (Table 11).
Usage: python analysis/tokenizer_coverage.py --csv data/modeling_progress.csv
Downloads the five tokenizers from the Hugging Face Hub at the revisions used in the paper."""
import argparse
import numpy as np, pandas as pd
from transformers import AutoTokenizer
P = argparse.ArgumentParser(); P.add_argument('--csv', default='data/modeling_progress.csv'); P.add_argument('--out', default='results/finetune/tokenizer_coverage.csv'); A = P.parse_args()
REV = {'UBC-NLP/MARBERT': '88e1fa192dd723cf0b3563500aec46209762eb22', 'UBC-NLP/MARBERTv2': 'fe88db9db8ccdb0c4e1627495f405c44a5f89066',
       'FacebookAI/xlm-roberta-base': 'e73636d4f797dec63c3081bb6ed5c7b0bb3f2089', 'CAMeL-Lab/bert-base-arabic-camelbert-da': '231698eab9ebf0ae7b518a64277b81b2fe829f2d',
       'alger-ia/dziribert': '4722886048b304627caaeed800733e6376f5d13d'}
raw = pd.read_csv(A.csv, low_memory=False)
x = raw.loc[raw.label_binary.notna()].copy(); x['y'] = x.label_binary.astype(int)
for c in ('text_original', 'text_normalized'): x[c] = x[c].fillna('').astype(str).str.strip()
x = x.loc[x.text_original.ne('') & x.text_normalized.ne('')].copy()
conf = set(x.groupby('text_normalized').y.nunique().loc[lambda q: q > 1].index)
c = x.loc[~x.text_normalized.isin(conf)].reset_index(drop=True)
rows = []
for hub, rev in REV.items():
    tk = AutoTokenizer.from_pretrained(hub, revision=rev)
    for g in ['latin', 'arabic']:
        tx = c.loc[c.language.astype(str) == g, 'text_normalized'].tolist()
        enc = tk(tx, add_special_tokens=False)['input_ids']; n = sum(map(len, enc))
        rows.append({'tokenizer': hub, 'script': g, 'fertility': n / sum(len(t.split()) for t in tx),
                     'unk_pct': 100 * sum(e.count(tk.unk_token_id) for e in enc) / n, 'truncated_pct': 100 * np.mean([len(e) > 126 for e in enc])})
pd.DataFrame(rows).to_csv(A.out, index=False); print(pd.DataFrame(rows).round(3))

#!/usr/bin/env python3
"""Paired group-aware tests of the fine-tuned encoders against the two fixed lexical
references (character 3-5 and word 1-2 + character 3-5 TF-IDF + LinearSVC), the
language-subgroup scores, and the script-routed MARBERT/XLM-R combination
(Tables 9, 10 and the routing result in Section 5.7).

Usage:  python analysis/paired_tests_finetuned.py --csv data/modeling_progress.csv
Inputs: predictions/finetuned_oof_predictions.csv.gz and predictions/lexical_ablation_oof_predictions.csv.gz
"""
import argparse, re
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, accuracy_score
P = argparse.ArgumentParser(); P.add_argument('--csv', default='data/modeling_progress.csv')
P.add_argument('--preds', default='predictions/finetuned_oof_predictions.csv.gz'); P.add_argument('--ablation', default='predictions/lexical_ablation_oof_predictions.csv.gz')
P.add_argument('--out', default='results/finetune'); A = P.parse_args()

raw = pd.read_csv(A.csv, low_memory=False)
x = raw.loc[raw.label_binary.notna()].copy(); x['y'] = x.label_binary.astype(int)
for c in ('text_original', 'text_normalized'): x[c] = x[c].fillna('').astype(str).str.strip()
x = x.loc[x.text_original.ne('') & x.text_normalized.ne('')].copy()
conf = set(x.groupby('text_normalized').y.nunique().loc[lambda q: q > 1].index)
clean = x.loc[~x.text_normalized.isin(conf)].copy(); orig_idx = clean.index.to_numpy(); clean = clean.reset_index(drop=True)
Y = clean.y.to_numpy(); G = clean.claim_group_id.astype(str).to_numpy(); N = len(clean)
lang = clean.language.astype(str).to_numpy()

class C: bootstrap = 1000; permutations = 5000
src = open(__file__.replace('analysis/paired_tests_finetuned.py', 'code/finetune_grouped_cv.py')).read()
ns = {'np': np, 'pd': pd, 'A': C}
for fn in ['macro_from_cm', 'group_confusions', 'paired_group_inference', 'holm']:
    exec(re.search(r'\ndef ' + fn + r'\(.*?(?=\ndef |\n# ---)', src, re.S).group(0), ns)
pgi, holm = ns['paired_group_inference'], ns['holm']

FT = pd.read_csv(A.preds)
def load(mk, s):
    d = FT[(FT.model == mk) & (FT.seed == s)]; o = np.full(N, -1, np.int8)
    o[d.row.to_numpy()] = d.pred.to_numpy(); assert (o >= 0).all(); return o
abl = pd.read_csv(A.ablation); pos = {r: i for i, r in enumerate(orig_idx)}
def ablp(model, s):
    d = abl[(abl.model == model) & (abl.seed == s)]; o = np.full(N, -1, np.int8)
    o[d.source_row_index.map(pos).to_numpy()] = d.y_pred.to_numpy(); return o

S = [13, 29, 47]; M = ['marbert', 'xlmr', 'camelbert_da', 'dziribert', 'marbertv2']
rows = []
for k, mk in enumerate(M):
    for s in S:
        e = load(mk, s)
        for ref, r in [('char_3_5', ablp('char_3_5', s)), ('word_char_3_5', ablp('word_char_3_5', s))]:
            t = pgi(Y, r, e, G, s, k)
            rows.append({'model': mk, 'seed': s, 'reference': ref, 'macro_f1': f1_score(Y, e, average='macro'),
                         'diff_model_minus_ref': -t['diff_char35_minus_model'], 'ci_low': -t['ci_high'], 'ci_high': -t['ci_low'], 'p_raw': t['p_raw']})
t = pd.DataFrame(rows)
for ref in t.reference.unique():
    m = t.reference == ref; t.loc[m, 'p_holm'] = holm(t.loc[m, 'p_raw'].to_numpy())
t.to_csv(f'{A.out}/paired_tests_by_seed.csv', index=False)
print(t.groupby(['model', 'reference']).agg(f1=('macro_f1', 'mean'), diff=('diff_model_minus_ref', 'mean'),
      lo=('ci_low', 'min'), hi=('ci_high', 'max'), p_holm_max=('p_holm', 'max')).round(4))

sub = []
for g in ['latin', 'arabic']:
    m = lang == g
    for name, get in [(mk, (lambda mk: lambda s: load(mk, s))(mk)) for mk in M] + [(r, (lambda r: lambda s: ablp(r, s))(r)) for r in ['char_3_5', 'word_char_3_5']]:
        v = [f1_score(Y[m], get(s)[m], average='macro') for s in S]
        sub.append({'language': g, 'model': name, 'macro_f1': np.mean(v), 'sd': np.std(v, ddof=1)})
pd.DataFrame(sub).to_csv(f'{A.out}/language_subgroups.csv', index=False)

ar = lang == 'arabic'; rr = []
for k, am in enumerate(['marbert', 'marbertv2']):
    for s in S:
        routed = np.where(ar, load(am, s), load('xlmr', s))
        r1 = pgi(Y, routed, load('xlmr', s), G, s, 10 + k)
        rr.append({'arabic_model': am, 'seed': s, 'routed_f1': f1_score(Y, routed, average='macro'),
                   'diff_vs_xlmr': r1['diff_char35_minus_model'], 'p_raw': r1['p_raw']})
r = pd.DataFrame(rr); r['p_holm'] = holm(r.p_raw.to_numpy()); r.to_csv(f'{A.out}/script_routing.csv', index=False)
print(r.round(4))

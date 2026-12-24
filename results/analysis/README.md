# Analysis outputs (traceability for the article)

These files hold the values in the article and Online Resource 1 that are not stored
elsewhere in `results/`. They are computed from `predictions/*.csv.gz`, the fold file and
the released result tables. No post text is included.

| File | Article |
|---|---|
| `finetuned_oof_metrics.csv` | Table 4 (fine-tuned rows) |
| `finetuned_paired_vs_char35_summary.csv`, `..._by_seed.csv` | Table 6 (vs. char 3–5 fixed) |
| `finetune_paired_vs_hybrid_summary.csv`, `..._by_seed.csv` | Table 6 (vs. word+char) |
| `finetuned_by_script.csv` | Table 7, Fig. 5 (macro-F1 by recorded script) |
| `tokenizer_coverage.csv` | Table 7, Fig. 6 (fertility, UNK rate, truncation) |
| `script_routing_summary.csv`, `..._by_seed.csv` | Sect. 5.3, Eq. 5 (script routing) |
| `error_overlap_xlmr_vs_wordchar.csv` | Table 10, Fig. 8, Eq. 6 (error overlap, oracle, FPR/FNR) |
| `llm_fewshot_by_script.csv` | Sect. 5.6 (LLM by script) |
| `source_tag_script_share.csv` | Table 1 (label counts and Latin-script share per source tag) |

Seed-13-only results (learning-rate search, few-shot LLM) are in `../lr_search/` and `../llm_fewshot/`.

# Prompt and Local Model Selection

## Candidate models (Ollama)
- Llama 3.1 8B
- Llama 3.1 70B
- Jais 13B
- Qwen 2.5 7B

## Selected model
- **Qwen 2.5 7B** (best validation performance; retained for full pre-labelling).
- Prompt: `annotate_label_binary.txt`
- Decoding: temperature = 0, top_p = 1.0 (greedy, deterministic output). No random seed applies to the labelling step; the seeds 13, 29 and 47 are used only for the cross-validation splits and model training reported in the paper.

## Validation
- Raw agreement with final adjudicated labels: **93.6%**.
- Remaining **6.4%** corrected/adjudicated by Mahjoubi Azer and Samawel Jaballi.
- 20 exact-text groups (74 rows) with conflicting labels excluded.

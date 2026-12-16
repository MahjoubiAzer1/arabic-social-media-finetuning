# Annotation Guidelines for `label_binary`

## Target
Assign one binary label to each social-media record:
- `0` — reliable / positive / satisfied statement (non-complaint);
- `1` — misinformation / negative complaint / accusation / dissatisfaction statement;
- `ABSTAIN` — neutral, ambiguous, not_applicable, or no checkable complaint/claim.

## Evidence and context
- Judge the intended statement in its context (product/service review, complaint, accusation, factual claim).
- Do not penalize spelling variation, transliteration, dialect, emojis, hashtags, or missing diacritics.
- Do not let tone alone override meaning; use the main statement of the post.

## Script/language
- Text may be MSA, Tunisian/Maghrebi dialect, Latin-script Arabizi, French–Arabic code-switching, or mixed script.

## Source caveats
- `TSAC`, `TUNIZI`, `TArC` originally annotate sentiment/morpho-syntax; `label_binary` is a separate mapping for this study.
- `TD_Multi` contains app/service/commerce reviews (Jumia, Orange, BT, BIAT, etc.).

## Conflict handling
- 20 `text_normalized` / `claim_group_id` groups (74 rows) with conflicting binary labels were excluded from modeling.
- Empty `label_binary` (`not_applicable`, `ambiguous`) were not recoded and are excluded from the binary sample.

## Validation
- Pre-labelling: Qwen 2.5 7B via Ollama (selected among Llama 3.1 8B, Llama 3.1 70B, Jais 13B, Qwen 2.5 7B).
- Procedure: both authors independently reviewed every pre-labelled post; a script flagged the posts where their two labels differed, and these were resolved jointly (the separate pre-reconciliation label files were not retained, so inter-annotator agreement cannot be reported).
- Raw agreement with final labels: 93.6%; remaining 6.4% corrected/adjudicated by Mahjoubi Azer and Samawel Jaballi.
- Final labels: 100% human-verified/adjudicated.

## Contact
- Mahjoubi Azer — `mahjoubiazer@gmail.com`
- Samawel Jaballi (LaBRI, University of Bordeaux) — `samawel.jaballi@u-bordeaux.fr`

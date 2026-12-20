# Source and result audit

## Decision

All provided source versions are retained. This is a privacy-cleaned archival release candidate, suitable for author review before uploading to GitHub. It is **not** a reproducibility-certified or clinical-ready release.

## Materials inspected

- Original, intermediate (1), and final (2) notebooks.
- G32_7_RQ3_Part2.py.
- Aneurysm_Final_Research_Backup_G35.zip: 310 entries, including the inventory itself.
- Latest saved Research_Manuscript_Verified_Update.zip (main.tex) and the supplied manuscript PDF, version 11.

## Source inventory and preservation

| File | Total cells | Code cells | Output records removed |
| --- | ---: | ---: | ---: |
| Original notebook | 31 | 31 | 0 |
| Intermediate notebook (1) | 55 | 42 | 114 |
| Final notebook (2) | 186 | 155 | 127 |

All 228 code cells remain in their original notebook order, including the earliest notebook's unique cells 29–31. Every intermediate notebook cell has an identical source/type counterpart in the final notebook. The final notebook covers G35.2. The separate Python script is distinct from final notebook cell 168 (G32.4): the two differ in protocol initialization, Part 2 guards and loop restrictions, so both were retained. The script was copied byte-for-byte; neither version was selected retrospectively as the definitive executed version.

### Exact types of changes

- Cleared 241 notebook output records and set execution counts to null. Stripped Kaggle dataset linkage metadata, execution metadata, trust metadata and potential attachments; kept kernel/language metadata.
- Replaced the original Kaggle account component in private input paths with REPLACE_WITH_DATA_OWNER. Retained the folder structure and working paths.
- Replaced the six explicit study identifiers by required environment lookups (one exclusion, two visual checks, three flagged scan cases). Removed illustrative subject/session tokens from a comment; generalized the exclusion print label and comments.
- Generalized one personal-name comment. No method, threshold, loss, seed, training loop, number or metric was edited. The original private values must be supplied locally for equivalent execution.
- No original cell was deleted, merged or reorganized within a notebook. SOURCE_AUDIT.tsv lists the one-based changed cell positions for each file.

The original notebooks remain unchanged outside the new package. No credentials were discovered by the targeted source scan (common password/key/token patterns, credential file references, email-like strings, long identifier strings). This is not an exhaustive secret/security certification. Do not commit outputs after re-execution.

## Static validation performed in this audit

- Parsed and compiled each of 228 code cells and the standalone script with Python syntax checking, using the IPython input transformer for notebook magic/shell lines. All passed. No experimental cell or script was executed.
- Compared sanitized source of each cell with the original after the explicitly documented substitutions. All passed. Confirmed exact byte equality of the separate script.
- Verified absence of original explicit subject/session tokens and account path in the packaged notebook JSON; verified outputs/attachments absent and execution counts cleared.
- Recomputed SHA-256 and size for every one of the 309 records in the G35 final backup inventory: **309/309 matched**. The inventory itself is the 310th archive member and is not self-listed.
- Checked all 19 RQ3 model-level test summaries against their archived per-scan CSVs: each has 592 scan rows; TP, FP and FN totals match for every model. No per-scan records are included in the release.
- G35 records 132 successful final checks and 11,248 scan-model evaluations. The 132 checks were reported by the original experiment, not independently rerun here. The hash and CSV checks above are the new audit checks.

## Comparison with the final paper

| Item | G35 evidence (within private backup) | Agreement |
| --- | --- | --- |
| Frozen RQ1 ensemble | frozen_final_model/frozen_model_config.json: five models, mean probability, 96³ patch, 48³ stride, 0.8 mm stated spacing, threshold 0.19333623349666595 | Matches reported protocol |
| Internal RQ1 | independent_testing/lausanne/test_summary.csv: 43 scans, 29 lesions, TP/FP/FN 15/13/14, sensitivity 51.72%, FP/scan 0.302 | Matches |
| External RQ1 | independent_testing/rsna/test_summary.csv: 592 scans, 303 lesions, TP/FP/FN 92/148/211, sensitivity 30.36%, FP/scan 0.250 | Matches |
| Test counts | RQ1 test manifests: Lausanne 24 positive/19 negative, RSNA 260 positive/332 negative | Matches |
| Sensitivity gap | RQ1_performance_difference.csv: 21.36 points (95% CI 2.89–42.10) | Matches |
| RQ2 | RQ2_main_findings.csv: Siemens 3 T gap 23.10 points; no causal explanation established by available factors | Matches, exploratory |
| RQ3 partition and training | rq3_config.json and training_completion_summary.json: 120 training/27 validation/592 test, 18 runs, 3,000 updates per run; validation manifest has 14 lesions | Matches |
| RQ3 calibrated sensitivity | RQ3_aggregate_results.csv and source test summary: source 18.48%; FT30/60/120 18.37/21.45/25.63%; SC30/60/120 4.95/3.74/5.83% | Matches paper Table VIII |
| RQ3 fine-tune vs source | RQ3_adaptation_recovery.csv: FT120 gain 7.15 points, 95% CI 4.04–10.28 | Matches paper |
| RQ3 descriptive FROC at 0.5 FP/scan | RQ3_FROC_presentation_table.csv: source 25.41%, FT120 28.60%, SC120 8.47%; FT120 minus source 3.19 points | Matches paper Table IX and Discussion |
| G35 verification | final_research_verification.json and final_backup_scope.json: 132 checks, no failed checks, 19 RQ3 models and 11,248 scan-model evaluations | Matches paper |

The comparison covers key reported results and protocol fields, not an independent reimplementation of every table, confidence interval or figure. The paper's limitations (low source sensitivity, RSNA patient independence unverified, small calibration sample, spacing uncertainty, test-derived FROC points, and conditional bootstrap intervals) remain unchanged.

## Dependencies required or missing

- Direct imports: numpy, pandas, scipy, scikit-learn, matplotlib, torch, SimpleITK, nibabel, huggingface-hub, MONAI, tqdm, IPython. Jupyter support is provided as an additional runtime requirement.
- In the audit environment, import availability checks found torch, SimpleITK, nibabel, MONAI, huggingface_hub and tqdm absent. These were not installed and experiments were not run. The other checked packages were discoverable; compatibility and versions were not tested. nbformat was also absent; the notebooks were checked as JSON plus transformed Python syntax, not by executing Jupyter.
- MONAI 1.5.1 is the only explicit package pin found in the code. The original full package lock, GPU/CUDA versions, Kaggle image and exact package versions are not established. Do not claim complete environment reproducibility.
- The optional exploratory BrainSegFounder experiment downloads model_weights_UKB-pretrain.pt from smilelab/BrainSegFounder; the checkpoint and any required provider access/license are not included. No download was performed.
- Original Lausanne scans/masks and source tables, original RSNA Tier A converted arrays and lookup tables, and prepared scan arrays/manifests are required privately. The provided notebooks assume some upstream source preparation has already occurred; the full upstream DICOM-to-NPZ conversion and original source-table generation scripts were not identified in the four supplied code files. Obtain these separately if a complete raw-data-to-results reproduction is required.
- Earlier incremental backup/recovery states (notably G20/G21, G28, G29, G30, G31 and RQ3 Part 1/2 progress) are referenced. G35 explicitly says previous backups are required for full history and excludes original imaging, notebooks, raw RQ3 candidate records and full model FROC arrays. G35 is not a complete runtime environment.
- Part 2 depends on restored functions (rq3_load_model, rq3_predict, rq3_candidates, rq3_match, sha256_file), constants and earlier results. No verified standalone complete Part 1 driver was found in the supplied four files.
- One optional pooled out-of-fold FROC figure is recorded as missing in the G35 scope. It is not needed for the final paper's primary conclusions but is part of the historical gap.

## Exclusions and release status

Excluded the entire original G35 backup (including 23 checkpoints, scan-level CSV/JSON/NPZ and all figures) and the manuscript source/PDF from the GitHub candidate. Excluded medical images, sensitive outputs, private metadata and identifiers. Only source, general documentation, a dependency list and ignore rules are delivered. No results were changed or recalculated into the paper. No GitHub repository was created, modified or published.

Before public release: review the package with your supervisor and coauthor, confirm permissions and a code license, add any missing preparation/Part 1 code if available, and test a clean environment with authorized data. Choose private visibility initially if permission is not settled. Only add a code-availability statement to the manuscript after a repository exists and its actual access status is confirmed.

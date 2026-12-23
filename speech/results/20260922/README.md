# Conformer-CTC Experiment Results (2026-09-22)

This package is a public numeric export of real experiments—not new training runs and not a formal 4-algorithm × 5-seed benchmark. It contains 19 distinct branch records including interruptions and numerical failures; parent segments shared across continuation branches must not be double-counted as independent trials.

## Latest Four-Algorithm Comparison (Updated 2026-09-23)

![Four-algorithm seed 42 comparison](comparisons/seed42_updated_adamw/seed42_comparison.png)

AdamW in this figure uses the completed `adamw_hold498703` branch instead of the earlier 1%-peak continuation curve; the other three algorithms are unchanged. Only the plot presentation was updated—no new training or metric modifications occurred.
[SVG](comparisons/seed42_updated_adamw/seed42_comparison.svg) · [Data & Branch Notes](comparisons/seed42_updated_adamw/README.md). The prior plot is archived at [historical_figures/500k_resume_1pct.png](historical_figures/500k_resume_1pct.png).

## AdamW Non-Zero Learning Rate Continuation

Resumed from step 498,703 of the 500k parent branch, holding the checkpoint's actual learning rate `3.5261731702440425e-08` fixed without decaying to zero first or re-warming.
Terminated cleanly at step 584,593 via validation plateau stopping; both nodes exited with status 0, and the final 16-rank checkpoint matches the termination event.
Cumulative pure training time: `115200.13611185201` s (continuation added `16800.0222897951` s, ~4 h 40 m).
Final evaluation: Test WER 4.7348%, Val WER 8.3117%, CTC loss (test / val) 0.148761 / 0.286733.
Best validation checkpoint (step 547,775): Val WER 8.2956%, corresponding Test WER 4.7167%.
Stopped after 6 consecutive full validations failed to reduce validation WER by at least 0.0005 relative to the effective baseline (an engineering plateau rule, not a mathematical convergence proof).

![AdamW continuation overview](adamw_hold498703/overview.png)

[Continuation zoom plot](adamw_hold498703/continuation_zoom.png) · [SVG](adamw_hold498703/continuation_zoom.svg) · [Zoom evaluation CSV](adamw_hold498703/continuation_evaluations.csv). The zoom plot's x-axis shows pure training hours elapsed since resumption and zooms the y-axis (non-zero origin), plotting the resumption point plus 7 new full evaluation points without smoothing.

## Files and Conventions

- Each branch directory contains `summary.json`, `configuration.json`, `evaluations.csv`, `training.csv`, `events.public.jsonl`, and PNG/SVG plots.
- WER values in CSV/JSON are ratios; plots and tables below display percentages. Times are cumulative pure training seconds including parent segments, excluding downtime.
- `evaluations.csv` contains real full filtered-split evaluations; training batch loss and full test/validation CTC loss are kept strictly separate.
- `events.public.jsonl` is a derived public numeric log, not the complete raw hash chain. Raw logs and checkpoints remain on local/original storage.
- Missing measurements are never imputed; non-finite diagnostics are explicitly recorded as strings rather than converted to zero.
- `configuration.json` reflects the actual run manifest. Missing legacy fields are not guessed, and the public training entry point does not automatically replicate every legacy resumption path.
- `best_validation` picks the lowest validation WER (earliest on ties); `test_at_best_validation` is the test metric at that same evaluation; `last_*` denotes the final full evaluation.
- Legacy `algorithm_failure + max_training_seconds/max_steps` means the old target was not reached within budget—not NaN, OOM, or hardware failure.
- User stops and external interruptions report only the last completed full evaluation, without fabricating WER at the exact kill moment.
- Filtering rules: `test-clean` has 2,472 utterances (of 2,620); `dev-clean + dev-other` has 5,348 utterances (of 5,567).
- Because dropout, regularization, stopping criteria, and runtime conditions vary across branches, these results are descriptive and do not support causal optimizer rankings or statistical significance claims.
- Legacy unclipped Nesterov failures and stabilization diagnostics are documented in `historical_attempts.json` (diagnostic entries without WER remain empty).
- Only executed experiments are recorded here; remaining seeds have not been run and mixed configs are not aggregated into five-seed scores.
- Credentials, SSH materials, internal host addresses, private paths, raw audio, transcripts, and large checkpoints are excluded.
- Rows below represent distinct branch records that share parent segments; do not sum times or evaluation counts across rows as disjoint compute.
- `historical_figures/` archives the four previous comparison plots; legacy reference lines shown there do not represent the current plateau stopping rule.

## Branch Results

| Experiment | Stop Reason / Status | Last Eval Step | Cumulative Pure Training (s) | Last Test WER | Last Val WER | Test WER at Best Val |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [nadamw_cosine500k](nadamw_cosine500k/summary.json) | test_target_reached | 443091 | 88800.060 | 4.5497% | 8.2083% | 4.5497% |
| [nadamw_inverse_sqrt](nadamw_inverse_sqrt/summary.json) | max_training_seconds | 505351 | 101780.087 | 5.5906% | 9.5952% | 5.6673% |
| [nadamw_cosine99999_floor1pct](nadamw_cosine99999_floor1pct/summary.json) | max_training_seconds | 506404 | 101780.185 | 5.0396% | 8.7952% | 4.8771% |
| [nadamw_500k_resume_floor1pct](nadamw_500k_resume_floor1pct/summary.json) | validation_plateau | 574307 | 115200.019 | 4.5361% | 8.0199% | 4.4593% |
| [nadamw_99999_resume_floor1pct](nadamw_99999_resume_floor1pct/summary.json) | validation_plateau | 191921 | 38400.008 | 4.9696% | 8.6121% | 4.9832% |
| [nadamw_original99999](nadamw_original99999/summary.json) | max_steps | 99999 | 20012.951 | 4.9832% | 8.4668% | 4.9832% |
| [adamw_cosine500k](adamw_cosine500k/summary.json) | max_training_seconds | 515821 | 101780.046 | 4.7190% | 8.3009% | 4.7167% |
| [adamw_inverse_sqrt](adamw_inverse_sqrt/summary.json) | max_training_seconds | 508029 | 101780.041 | 6.8595% | 11.5507% | 6.9543% |
| [adamw_cosine99999_floor1pct](adamw_cosine99999_floor1pct/summary.json) | max_training_seconds | 489260 | 101780.112 | 5.5002% | 9.4606% | 5.1277% |
| [adamw_500k_resume_floor1pct](adamw_500k_resume_floor1pct/summary.json) | validation_plateau | 595679 | 117600.104 | 5.2315% | 8.9707% | 4.7167% |
| [adamw_99999_resume_floor1pct](adamw_99999_resume_floor1pct/summary.json) | validation_plateau | 256217 | 50400.035 | 5.3648% | 9.3766% | 5.3919% |
| [adamw_original99999](adamw_original99999/summary.json) | max_steps | 99999 | 19673.255 | 5.4731% | 9.2905% | 5.4731% |
| [nadamw_legacy_cosine_continuation](nadamw_legacy_cosine_continuation/summary.json) | test_target_reached | 275554 | 55200.139 | 4.5610% | 7.9531% | 4.5610% |
| [adamw_legacy_cosine_user_stopped](adamw_legacy_cosine_user_stopped/summary.json) | stopped_by_user | 400130 | 79200.072 | 14.7373% | 21.8361% | 5.3332% |
| [nesterov_linear_clip1](nesterov_linear_clip1/summary.json) | max_training_seconds | 512355 | 101780.073 | 7.9297% | 13.0162% | 7.9072% |
| [heavy_ball_linear_continuation](heavy_ball_linear_continuation/summary.json) | stopped_by_user | 441634 | 86400.168 | 8.5168% | 13.7689% | 8.5168% |
| [adamw_hold498703](adamw_hold498703/summary.json) | validation_plateau | 584593 | 115200.136 | 4.7348% | 8.3117% | 4.7167% |
| [nadamw_seed1234_interrupted](nadamw_seed1234_interrupted/summary.json) | interrupted | 35731 | 7200.053 | 9.5735% | 14.7767% | 9.5735% |
| [nesterov_original_failed](nesterov_original_failed/summary.json) | failed | — | — | No full eval | No full eval | No full eval |

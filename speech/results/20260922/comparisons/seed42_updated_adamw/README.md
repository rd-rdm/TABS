# Four-Algorithm Seed 42 Comparison: Updated AdamW Non-Zero LR Continuation

Figure published on 2026-09-23; experiment records current through 2026-09-22. This matches the designated latest local four-algorithm comparison plot.

![Four-algorithm comparison](seed42_comparison.png)

[SVG](seed42_comparison.svg) · [Plot Data & Summary JSON](seed42_comparison_results.json)

| Curve | Actual Branch | Full Test Eval Points | Final Test WER |
| --- | --- | ---: | ---: |
| NadamW | [500k + 1%-peak floor continuation](../../nadamw_500k_resume_floor1pct/summary.json) | 48 | 4.5361% |
| AdamW | [Resumed at step 498,703 holding non-zero LR](../../adamw_hold498703/summary.json) | 48 | 4.7348% |
| Nesterov | [Linear decay row11 + clip1](../../nesterov_linear_clip1/summary.json) | 43 | 7.9297% |
| Heavy Ball | [Legacy linear decay continuation](../../heavy_ball_linear_continuation/summary.json) | 37 | 8.5168% |

Only AdamW was replaced; curve data for the other three algorithms is identical to the prior plot. AdamW resumed from parent step 498,703 and held the actual learning rate `3.5261731702440425e-08` fixed, rather than decaying to zero and lifting to a 1% peak floor. Only parent points up to step 498,703 are kept before appending the 7 new full evaluation points.

The x-axis shows cumulative pure training hours and WER is in percent (JSON stores WER as a ratio). Dashed vertical lines mark resumption boundaries. All points are real full filtered `test-clean` evaluations without smoothing, interpolation, or double-counted parent time. Because endpoints and configs differ, these curves cannot be used for a five-seed statistical ranking.

The `sources` field in plot metadata points strictly to CSVs and summaries inside this public results package—no private cluster or local log paths are included. The earlier 1%-peak version remains archived at [historical comparison plot](../../historical_figures/500k_resume_1pct.png) alongside its original branch data.

In the AdamW [continuation zoom plot](../../adamw_hold498703/continuation_zoom.png), the x-axis shows additional pure training hours after resumption with a zoomed y-axis. The best-validation checkpoint is step 547,775 (Test WER 4.7167%), while the final step 584,593 has Test WER 4.7348%; both are reported separately.

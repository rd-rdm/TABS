# Code and result provenance

This is a public, deployment-neutral export of the project's Conformer-CTC NPU implementation. Private infrastructure orchestration is intentionally not exported. No bound training source or active experiment was changed to create this release.

## Upstream sources

- Conformer architecture: https://arxiv.org/abs/2005.08100
- AlgoPerf 2023 benchmark: https://arxiv.org/abs/2306.07179v1
- Main workload source: https://github.com/mlcommons/algorithmic-efficiency/tree/27774a6e5cb4c0f9a879bf7216306306da3e2ebc/algorithmic_efficiency/workloads/librispeech_conformer
- The historical model header credits the PyTorch implementation's relationship to Google init2winit/model_lib/conformer.py.
- Historical AdamW configuration provenance additionally references commit 7970388e739aca7612672ed3f931ca8e007605b5 of algorithmic-efficiency. Other optimizer provenance is retained in its YAML.

## Exact historical model files

| Exported file | SHA256 |
| --- | --- |
| conformer_benchmark/model/historical/models.py | 0efb4880527c9f52d483064c3efcd551ac6ed0e24a866f509f8002531c58c13a |
| conformer_benchmark/model/historical/preprocessor.py | ced1cb318b6ad212b889a34efa2767fd1447ff5aafb98c2a05269dfd826f37ef |
| conformer_benchmark/model/historical/spectrum_augmenter.py | b953bb4f95543a75fb6f9e3cb6eaee159180bf49b54ee1e99d26d6c749374c20 |

The upstream models.py SHA256 was 68d99fcc5bf5b12a23876d8f9393f1b8689a06f9667a394bea2a873e10499957. The local Ascend compatibility adaptation materializes contiguous tensor layouts around the query-scaling/view path; it does not change the model dimensions or introduce an RNN-T head. Preprocessing and SpecAugment files match the locked historical upstream bytes.

The subtree's .gitattributes disables automatic line-ending conversion so these byte-level hashes survive Git publication and cross-platform checkout. Original trailing blank lines are retained rather than changing historical source/configuration hashes for formatting alone.

## Public export differences

The core model and optimizer formulas are copied from the v20 cosine-floor source without modification. The public runner and CLI add the user-approved validation-plateau stopping policy; the legacy stopping path remains available. The deployment-specific project_queue module and SSH/container dispatch scripts are omitted. Public instructions use the torchrun entry point.

The default NadamW/AdamW YAMLs are the actual v20 cosine-floor configuration. Default Nesterov is the previously run linear row11/clip1 configuration; default Heavy Ball is the previously run linear candidate.

Old NadamW/AdamW configuration variants remain under configs/history/. The formal protocol's internal node addresses are replaced by node-a/node-b. Its draft status is retained: this export does not certify formal readiness. A reusable environment plan, where supplied, describes the runtime target, not a new successful preflight on the reader's machine.

## Stopping-policy amendment

The public CLI defaults to plateau stopping: full validation every 2400 pure training seconds, min_delta=0.0005 WER, and six subsequent observations without effective improvement after initializing a post-decay reference. Small improvements accumulate against that reference. The actual lowest validation WER is tracked independently for checkpoint selection. There is no training-time, training-step or test-target stop in plateau mode. Legacy mode remains explicit for prior protocols and schedules without a finite floor.

The local publication tests passed: 115 passed, one Linux-Gloo test skipped on Windows. New synthetic CPU runner tests exercised the plateau termination path, ignored legacy time/test targets, hash-verified selected checkpoints, and preserved abnormal failure records. CLI defaults and both original cosine peaks, warmups and constant floors were also checked. This does not constitute a new NPU plateau run.

No live source was patched or process restarted by this export. Existing NPU observations below predate migration to the new stopping policy. The public runner rejects unverified legacy-to-plateau resumes; it does not silently reinterpret parent timing or checkpoints.

## Results

### 2026-09-22 results-only update

See [the new results index](../results/20260922/README.md) for 19 separately identified
experiment records, including failed/interrupted attempts and the completed AdamW
exact-nonzero-learning-rate continuation. These include actual deployed plateau
continuations, unlike the older September 11 observations described below.
The training code and prior snapshot are unchanged by this update.
The public CSV/JSONL records are whitelisted numerical derivatives, not the original
private hash-chained streams; no claims of end-to-end hash verification are made
for the derivatives. Original metrics and counts are preserved and checked.
The continuation's parent history is cut at the selected checkpoint; later parent
observations are not inherited. Shared parent observations in different branch
directories do not represent independent trials. The actual final and lowest-
validation-selected results are reported separately. This is not a complete
four-optimizer, five-seed benchmark or a reproduction of the original RNN-T paper.

### Preserved September 11 snapshot

results/metrics_snapshot.json is a whitelisted numerical export from existing full evaluation records. Source hashes are retained for traceability; the raw private log files are not distributed. This public JSON is not the original hash-chained event stream and cannot by itself verify all training provenance. In-progress records are explicitly marked as snapshots.

No speech recordings, transcripts, checkpoints, usernames, private node addresses, SSH material or access credentials are distributed. The full local experiment archive remains separate and unchanged.

The public CPU tests retain the original numerical assertions. Configuration-specific fixtures were routed to the matching archived schedule, and Nesterov assertions reflect the executed row11/clip1 configuration. Training tests explicitly allow the published non-certified experiment configuration; the default freeze guard is still tested and unchanged.

## License

The historical workload is Apache-2.0; see ../LICENSE. Preserve upstream notices when redistributing. This export does not relicense external runtime packages, datasets or container images; their respective terms still apply.

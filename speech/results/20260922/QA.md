# Publication checks

- Scope: result artifacts and the two speech README files only; no training code changes.
- 19 main attempt records, including interruptions and numerical failure, were checked.
- Every exported WER agrees with word_errors/reference_words to absolute tolerance 1e-12.
- Public evaluation CSV, summary records and numerical event extracts agree.
- Child result histories match selected-parent events plus continuation events where a complete result exists.
- AdamW hold498703 excludes parent observations after498703; final584593, best validation547775.
- All recorded post-restore learning rates equal3.5261731702440425e-08.
- README relative links resolve; JSON files parse; exported evaluation CTC losses are finite.
- The new AdamW overview was visually inspected: axes, four panels and resume marker are readable.
- New export text was scanned for private usernames/paths/addresses, private-key headers and credential assignments; no matches.
- Original local evidence, old plots and the previous public metrics_snapshot.json were preserved.
- This is archive/format verification, not a new training rerun, statistical significance test or formal certification.

## September 23 figure update

- The user-selected four-algorithm PNG is copied byte-for-byte; SVG publication copies only normalize line endings and remove trailing whitespace, without changing drawing content.
- Each plotted Test WER point and its step, cumulative training seconds, CTC loss and word counts matches the existing public evaluation CSV exactly: NadamW48, AdamW48, Nesterov43, Heavy Ball37.
- Only the AdamW comparison branch changes. The three other curves, historical figures, experiment data and training code remain unchanged.
- Comparison metadata references public result paths instead of private/local source locations.
- The AdamW continuation zoom and its measured data are included; its axes explicitly distinguish added training hours from cumulative hours.

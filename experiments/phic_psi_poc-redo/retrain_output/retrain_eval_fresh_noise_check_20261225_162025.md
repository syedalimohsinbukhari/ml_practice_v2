# Check of the re-drawn training noise

**Generated**: 2026-12-25 16:20 +05:00
**Script**: `fresh_noise_check.py` (auto-generated report, do not hand-edit).
**Setup**: first 2000 training events as the noise pool, 512 drawn events, seed 0.

| Check | Value | Verdict |
|---|---|---|
| each drawn row is one stored row of its own detector, shifted and signed | True | PASS |
| standard deviation, drawn / stored | 31.653 / 31.654 | PASS |
| power ratio drawn / stored, 16 bands | 0.995 to 1.008 | PASS |
| correlation between two draws | +0.00010 | PASS |
| correlation with the event's own noise | +0.00005 | PASS |

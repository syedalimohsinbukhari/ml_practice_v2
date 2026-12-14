# GW multi-head parameter estimation

Deep-learning regression of compact-binary parameters (chirp mass, mass
ratio, merger time, SNR — optionally sky/orientation angles) from
dual-detector whitened strain in `combined_repackaged.hdf`, using a shared
trunk with configurable output heads and a pluggable model zoo.

## Documentation map

| doc | what's in it |
|-----|--------------|
| [`PLAN.md`](ml_practice_plan.md) | the design document: objectives, decisions and their rationale, milestones |
| [`docs/pipeline/overview.md`](docs/pipeline/overview.md) | end-to-end data flow, module map, design invariants |
| [`docs/pipeline/data.md`](docs/pipeline/data.md) | HDF5 loading, target transforms, dataset construction |
| [`docs/pipeline/training.md`](docs/pipeline/training.md) | head registry, losses, collapse safeties, callbacks, **full YAML config reference**, run-directory contents |
| [`docs/pipeline/evaluation.md`](docs/pipeline/evaluation.md) | evaluate script, physics sanity checks, trunk comparison, caveats |
| [`docs/pipeline/testing.md`](docs/pipeline/testing.md) | test suite map and workflow rules |
| [`docs/models/*.md`](docs/models/) | one per trunk: architecture, rationale, provenance, config knobs |
| [`structure.md`](structure.md) | HDF5 file layout |

## Quick start (lab GPU machine)

```bash
uv sync --locked                               # exact versions from uv.lock
pytest -m "not slow"                           # quick test suite
python scripts/train.py configs/smoke.yaml     # pre-flight end-to-end check
python scripts/run_all.py configs/resnet1d.yaml  # train + plot_run + evaluate
```

`scripts/run_all.py` chains `train.py` → `plot_run.py` → `evaluate.py` for one
config so none of the three gets forgotten; each also runs standalone if you
only need one step (e.g. re-plotting or re-evaluating an existing run).

Outputs land in `runs/<name>/` — checkpoints, per-epoch history, live
scatter PNGs, diagnostics CSV, TensorBoard logs, history/diagnostics summary
plots (`plot_run.py`), and evaluation metrics/plots (`evaluate.py`).

> Local development note: code is written/checked on a CPU-only machine;
> tests and training run on the lab GPU machine only.

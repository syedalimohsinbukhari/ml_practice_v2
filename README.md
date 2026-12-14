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

## Dependencies

`uv.lock` holds the exact version of every package, and `.python-version` pins the Python version.
The ranges in `pyproject.toml` only limit how far an upgrade can move the direct dependencies.

To set up or update any other PC, pull the latest commit and install exactly what is locked:

```bash
git pull
uv sync --locked
```

To upgrade, do it on one machine only (the lab GPU machine):

```bash
uv lock --upgrade                              # newest versions the constraints allow
uv sync --locked
pytest -m "not slow"
```

If the tests pass, commit and push `uv.lock`.
To undo an upgrade that has not been committed:

```bash
git restore uv.lock && uv sync --locked
```

Do not run `uv lock --upgrade` on the other PCs, because its result depends on what has been released by that day.
The NVIDIA driver is not covered by the lock.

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

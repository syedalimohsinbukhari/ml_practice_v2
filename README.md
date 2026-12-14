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
The CPU-only laptop is an exception to the plain `uv sync --locked`; see the next section.

## CPU-only laptop (T530) setup

The T530 is for writing code and CPU-only checks; tests and training run on the lab GPU machine.
The lock pins `tensorflow[and-cuda]`, which pulls in about a dozen large NVIDIA packages that this laptop never uses.

### Sync without the NVIDIA packages (usual choice)

```bash
uv sync --locked $(grep -oP '^name = "\Knvidia-[^"]+' uv.lock | sed 's/^/--no-install-package /')
```

This skips every NVIDIA package in the lock, so it keeps working after an upgrade changes their versions.
It also removes any NVIDIA packages already installed in `.venv`.
TensorFlow then runs on the CPU and may log a `cuInit` error on import, which is expected here.
Add `--offline` to use only what is already in the `uv` cache.

A plain `uv run` or `uv sync` installs the skipped packages again, downloading any that are not cached.
Use `uv run --no-sync` to run something without that.

### Copy NVIDIA packages from another PC over Ethernet

Use this only if the laptop needs the full locked environment and you want to avoid the download.
The other PC must run Linux and already have the locked versions in its `uv` cache.
The local copy step was rehearsed on this laptop, but the transfer over `ssh` has not been tried yet (written 2026-12-14).

1. Connect the two PCs with an Ethernet cable.
2. Give each wired port a fixed address; `ip -br link` shows the port's name.

   ```bash
   # on the laptop
   sudo nmcli con add type ethernet ifname enp0s25 con-name direct ipv4.method manual ipv4.addresses 10.10.10.1/24
   # on the other PC, with its own port name
   sudo nmcli con add type ethernet ifname <port> con-name direct ipv4.method manual ipv4.addresses 10.10.10.2/24
   ```

3. On the other PC, make sure the SSH server is installed and running (`openssh-server`).
4. On the laptop, run `ssh-copy-id user@10.10.10.2` once, so the copy does not stop to ask for a password.
5. From the repository root on the laptop, list in `PKGS` the packages that are missing, then copy and install them.

   ```bash
   REMOTE=user@10.10.10.2
   PKGS="nvidia-cudnn-cu12 nvidia-cublas-cu12 nvidia-nccl-cu12"
   for pkg in $PKGS; do
       ver=$(grep -A1 "^name = \"$pkg\"\$" uv.lock | sed -n 's/^version = "\(.*\)"/\1/p')
       ssh "$REMOTE" "cd ~/.cache/uv && for e in wheels-v*/pypi/$pkg/$ver-*x86_64*; do echo \$e; if [ -L \$e ]; then realpath --relative-to=. \$e; fi; done" |
           rsync -a -r --files-from=- "$REMOTE":.cache/uv/ ~/.cache/uv/
   done
   uv sync --locked --offline
   ```

   If the last command reports a missing package, the other PC does not have that version either.

6. Remove the temporary connection afterwards with `sudo nmcli con delete direct`.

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

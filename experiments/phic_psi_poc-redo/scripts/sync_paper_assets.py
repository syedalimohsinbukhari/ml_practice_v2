"""Copy every figure and generated table the paper uses into ../gw_research_paper, per ``paper_registry.yaml``.

This only copies files that already exist; it regenerates nothing.
Run the producer named in the registry first if a source is stale or missing.
Figures and generated tables are never edited in the paper repo: an edit there is overwritten by the next sync.

Usage (from the repository root)::

    python experiments/phic_psi_poc-redo/scripts/sync_paper_assets.py            # copy
    python experiments/phic_psi_poc-redo/scripts/sync_paper_assets.py --dry-run  # list what would change
    python experiments/phic_psi_poc-redo/scripts/sync_paper_assets.py --check    # verify, change nothing

``--check`` exits 1 if a generated table is out of date with its run outputs, a paper copy differs from its source,
the paper includes a figure or table that the registry does not list, or it holds a typed table that the registry
does not list.
Needs PyYAML (declared in ``pyproject.toml``).
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

import yaml

import make_tables

EXP = Path(__file__).resolve().parents[1]
PAPER = EXP.parents[2] / "gw_research_paper"
REGISTRY = Path(__file__).resolve().parent / "paper_registry.yaml"
KINDS = ("figures", "tables")


def active_entries(registry: dict) -> list[tuple[str, str, dict]]:
    return [(kind, slug, entry) for kind in KINDS for slug, entry in registry[kind]["active"].items()]


def differs(source: Path, dest: Path) -> bool:
    return not dest.is_file() or source.read_bytes() != dest.read_bytes()


def uncommented(path: Path) -> str:
    return "\n".join(re.split(r"(?<!\\)%", line)[0] for line in path.read_text().splitlines())


def paper_problems(registry: dict) -> list[str]:
    """Things the paper uses that the registry does not account for, and the reverse."""
    listed = {entry["dest"] for _, _, entry in active_entries(registry)}
    typed_allowed: dict[str, int] = {}
    for entry in registry["tables"]["no_known_source"].values():
        typed_allowed[entry["file"]] = typed_allowed.get(entry["file"], 0) + 1

    used, problems = set(), []
    for path in sorted(PAPER.glob("*.tex")):
        text = uncommented(path)
        for name in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text):
            used.add(name)
        for name in re.findall(r"\\input\{(generated/[^}]+)\}", text):
            used.add(name if name.endswith(".tex") else f"{name}.tex")
        typed = len(re.findall(r"\\begin\{table\*?\}", text))
        if typed > typed_allowed.get(path.name, 0):
            problems.append(f"UNREGISTERED typed table in {path.name}: generate it, or list it under no_known_source")
    problems += [f"UNREGISTERED, used by the paper: {name}" for name in sorted(used - listed)]
    problems += [f"UNUSED, listed as active but not used by the paper: {name}" for name in sorted(listed - used)]
    return problems


def stale_generated() -> list[str]:
    return [f"OUT OF DATE with its run outputs: {path.relative_to(EXP)} (run scripts/make_tables.py)"
            for path, text in make_tables.outputs().items() if not path.is_file() or path.read_text() != text]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="list what would be copied")
    mode.add_argument("--check", action="store_true", help="verify everything is in sync; change nothing")
    args = parser.parse_args()

    if not PAPER.is_dir():
        sys.exit(f"paper repo not found: {PAPER}")
    registry = yaml.safe_load(REGISTRY.read_text())

    problems = stale_generated()
    for kind, slug, entry in active_entries(registry):
        source, dest = EXP / entry["source"], PAPER / entry["dest"]
        if not source.is_file():
            problems.append(f"MISSING source for {kind[:-1]} {slug}: {entry['source']} ({entry['producer']})")
        elif not differs(source, dest):
            continue
        elif args.check:
            problems.append(f"DIFFERS from source: paper's {entry['dest']}")
        elif args.dry_run:
            print(f"would copy {entry['source']} -> {entry['dest']}")
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)
            print(f"copied {entry['source']} -> {entry['dest']}")

    problems += paper_problems(registry) if args.check else []
    for problem in problems:
        print(problem, file=sys.stderr)
    if not problems:
        print("in sync" if args.check else "done")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

"""Build the Moodle delivery zip from the repository, with only the files the graders need.

Usage (from the repository root):  python scripts/make_delivery_zip.py [--name Group15_TextMining.zip]

Included: README, requirements, environment, notebooks (with outputs), src/, tests/, scripts/run_all.py,
results/sentiment_findings.csv, submissions/Group15_Version03.csv and empty data/raw and data/processed folders.
Excluded: the data itself, docs/ (internal notes), caches and older submission files.
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INCLUDE = [
    "README.md",
    "requirements.txt",
    "requirements-dev.txt",
    "environment.yml",
    "notebooks/_setup.py",
    "notebooks/01_eda.ipynb",
    "notebooks/02_preprocessing.ipynb",
    "notebooks/03_genre_classification.ipynb",
    "notebooks/04_sentiment_analysis.ipynb",
    "notebooks/05_conclusion_annexes.ipynb",
    "scripts/run_all.py",
    "results/sentiment_findings.csv",
    "submissions/Group15_Version03.csv",
    "data/raw/.gitkeep",
    "data/processed/.gitkeep",
]
INCLUDE_DIRS = ["src", "tests"]


def check_notebook(path: Path) -> list[str]:
    """Problems a grader would notice: missing outputs, errors, execution counts out of order."""
    nb = json.loads(path.read_text(encoding="utf-8"))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    counts = [c.get("execution_count") for c in code
              if any(line.strip() and not line.lstrip().startswith("#") for line in "".join(c["source"]).splitlines())]
    problems = []
    if any(n is None for n in counts):
        problems.append("a code cell was not run")
    elif counts != sorted(counts) or len(set(counts)) != len(counts):
        problems.append("execution counts are not in ascending order")
    if any(o.get("output_type") == "error" for c in code for o in c.get("outputs", [])):
        problems.append("a cell has an error output")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="Group15_TextMining.zip")
    args = parser.parse_args()

    files = [ROOT / f for f in INCLUDE]
    for d in INCLUDE_DIRS:
        files += sorted(p for p in (ROOT / d).rglob("*") if p.is_file() and "__pycache__" not in p.parts)

    missing = [str(f.relative_to(ROOT)) for f in files if not f.exists()]
    problems = {f.name: check_notebook(f) for f in files if f.suffix == ".ipynb" and f.exists()}
    problems = {k: v for k, v in problems.items() if v}
    if missing or problems:
        print("Not building the zip:")
        for m in missing:
            print(f"  missing file: {m}")
        for name, issues in problems.items():
            print(f"  {name}: {'; '.join(issues)}")
        sys.exit(1)

    out = ROOT / args.name
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            zf.write(f, f.relative_to(ROOT))
    print(f"Wrote {out.name}: {len(files)} files, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()

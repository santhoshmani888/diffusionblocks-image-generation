"""Check repository-local references and checkpoint arithmetic without PyTorch."""
import csv
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/specialization_dynamics"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_docs():
    for target in ("src/dblocks/dynamics.py", "tests/test_dynamics.py",
                   "CITATION.cff", "docs/specialization-findings.md"):
        require((ROOT / target).is_file(), f"Missing {target}")
    for doc in ROOT.rglob("*.md"):
        if any(part.startswith(".") for part in doc.relative_to(ROOT).parts):
            continue
        text = doc.read_text(encoding="utf-8")
        require(text.count("```") % 2 == 0, f"Unclosed code block in {doc}")
        for link in re.findall(r"\]\(([^)]+)\)", text):
            if link.startswith(("#", "http:", "https:", "mailto:")):
                continue
            path = doc.parent / link.split("#")[0]
            require(path.is_file(), f"{doc.name} links to missing {link}")


def check_results():
    def read(name):
        with (RESULTS / name).open(newline="") as stream:
            return list(csv.DictReader(stream))

    regions = ("high", "mid", "low")
    rows = read("summary.csv")
    expected = {(e, r) for e in (10, 60, 100) for r in regions}
    require(len(rows) == len(expected), "Expected nine checkpoint-region pairs")
    values = {}
    for row in rows:
        epoch, region = int(row["epoch_label"]), row["region"]
        expected.remove((epoch, region))
        assigned = float(row[region])
        other = min(float(row[k]) for k in regions if k != region)
        for metric, ref in (("gain", float(row["baseline"])), ("margin", other)):
            value = 100 * (1 - assigned / ref)
            require(math.isclose(value, float(row[metric + "_pct"]), abs_tol=1e-8),
                    f"{epoch} {region} {metric} mismatch")
            values[epoch, region, metric] = value
    changes = read("changes.csv")
    expected = {(r, m) for r in regions for m in ("gain", "margin")}
    require(len(changes) == len(expected), "Expected six endpoint differences")
    for row in changes:
        r, m = row["region"], row["metric"]
        expected.remove((r, m))
        delta = values[100, r, m] - values[10, r, m]
        require(math.isclose(delta, float(row["change_100_minus_10_pp"]), abs_tol=1e-8),
                f"{r} {m} change mismatch")


if __name__ == "__main__":
    check_docs()
    check_results()
    print("PASS: local file links, nine gain/margin pairs and six changes")

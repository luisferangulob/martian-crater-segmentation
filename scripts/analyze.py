"""Generate reproducible statistics and optional panels from authorized saved records."""

import argparse
import csv
import json
from validate_analysis import sha256
from pathlib import Path

from martian_craters.analysis import overlap_ecdf, residual_rows, score_table, size_summary


def write_table(folder, name, rows):
    """Export the same observations as a typed JSON array and a flat CSV."""
    (folder / f"{name}.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    if not rows:
        return
    with (folder / f"{name}.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(folder, result, size, residuals, units):
    """Draw PR, diameter agreement and size recall as separate statistical panels."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = []
    if result["curve"]:
        fig, ax = plt.subplots()
        ax.step([r["recall"] for r in result["curve"]],
                [r["precision"] for r in result["curve"]], where="post")
        ax.set(xlim=(0, 1), ylim=(0, 1.05), xlabel="Catalog-reference recall", ylabel="Catalog-reference precision",
               title=f"Saved scores ≥ {result['minimum_score']:g}, mask IoU ≥ 0.50")
        panels.append(("precision_recall", fig))
    if size:
        fig, ax = plt.subplots()
        valid = [v for v in size if v["references"]]
        ax.bar([f"{v['lower']:g}–<{v['upper']:g}\n(n={v['references']})" for v in valid],
               [v["recall"] for v in valid])
        ax.set(xlabel=f"Catalog diameter ({units})", ylabel="Catalog-reference recall", ylim=(0, 1.05))
        panels.append(("size_recall", fig))
    if residuals:
        fig, (ax, err) = plt.subplots(ncols=2, figsize=(10, 4))
        x = [v["reference"] for v in residuals]
        y = [v["observed"] for v in residuals]
        ax.scatter(x, y)
        lo, hi = min(x+y), max(x+y)
        ax.plot([lo, hi], [lo, hi], linestyle="--", color="0.45")
        ax.set(xlabel=f"Reference diameter ({units})", ylabel=f"Observed diameter ({units})")
        err.scatter(x, [v["relative"]*100 for v in residuals])
        err.axhline(0, linestyle="--", color="0.45")
        err.set(xlabel=f"Reference diameter ({units})", ylabel="Relative difference (%)")
        panels.append(("diameter_agreement", fig))
    for name, fig in panels:
        fig.tight_layout()
        for extension in ("svg", "png"):
            fig.savefig(folder / f"{name}.{extension}", dpi=300)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path, help="JSON containing score vector and full prediction/reference IoU matrix")
    parser.add_argument("output", type=Path, help="New output directory")
    parser.add_argument("--figures", action="store_true", help="Render charts using the figures extra")
    args = parser.parse_args()
    records = json.loads(args.records.read_text())
    # The archive floor is mandatory. Truncated scores cannot extend a PR curve.
    result = score_table(records["ious"], records["scores"], minimum_score=records["archive_score_floor"])
    units = records.get("diameter_unit")
    sizes = records.get("catalog_diameters", [])
    if sizes and len(sizes) != result["catalog_objects"]:
        parser.error("Provide one catalog diameter for every IoU column")
    pairs = records.get("diameter_pairs", [])
    if (sizes or pairs) and not units:
        parser.error("State the diameter unit for all paired or binned measurements")
    by_size = size_summary(sizes, result["operating_columns"], records["diameter_edges"]) if sizes else []
    residuals = residual_rows([v["reference"] for v in pairs], [v["observed"] for v in pairs])
    args.output.mkdir(parents=True, exist_ok=False)
    write_table(args.output, "precision_recall", result.pop("curve"))
    write_table(args.output, "ranked_predictions", result.pop("predictions"))
    write_table(args.output, "size_recall", by_size)
    write_table(args.output, "diameter_residuals", residuals)
    write_table(args.output, "overlap_ecdf", overlap_ecdf(records.get("sample_overlaps", [])))
    result["scope"] = records["scope"]
    result["diameter_unit"] = units
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if args.figures:
        result["curve"] = json.loads((args.output / "precision_recall.json").read_text())
        plot(args.output, result, by_size, residuals, units)
    receipt = dict(source_sha256=sha256(args.records),
                   outputs={p.name: sha256(p) for p in sorted(args.output.iterdir())})
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()

"""Report paired clean-defense costs and select settings from scored JSONL."""

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.eval.dataset import load_subset_manifest
from src.eval.defense_costs import analyze_costs
from src.eval.logging import RESULT_FIELDS


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--settings", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/subset_vqav2.json",
                        help="labels the selection 'dev' if every row is a development example")
    parser.add_argument("--max-drop-pp", type=float, default=3.0)
    parser.add_argument("--keep", type=int, choices=(1, 2), default=2)
    args = parser.parse_args(argv)
    try:
        rows = []
        for path in args.results:
            for number, line in enumerate(path.read_text().splitlines(), 1):
                if line.strip():
                    try:
                        row = json.loads(line)
                        if not isinstance(row, dict):
                            raise ValueError("expected a JSON object")
                        missing = [field for field in RESULT_FIELDS if field not in row]
                        if missing:
                            raise ValueError(f"missing required fields: {', '.join(missing)}")
                        rows.append(row)
                    except ValueError as exc:
                        raise ValueError(f"{path}:{number}: {exc}") from exc
        report, selected = analyze_costs(rows, json.loads(args.settings.read_text()),
                                         max_drop_pp=args.max_drop_pp, keep=args.keep)
        dev_ids = {str(e.question_id) for e in load_subset_manifest(args.manifest, split="dev")}
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "defense_costs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows({**row, "defense_params": json.dumps(row["defense_params"], sort_keys=True)} for row in report)
    # These measured parameter choices are an auditable report artifact. A full
    # runner config must also specify its attack, subset, and other run settings.
    (args.output_dir / "selected_defense_settings.json").write_text(json.dumps({
        **({"selection_split": "dev"} if {str(row["example_id"]) for row in rows} <= dev_ids else {}),
        "max_drop_pp": args.max_drop_pp, "keep": args.keep, "groups": selected,
    }, indent=2) + "\n")
    lines = ["| Model / encoder / seed | Defense | Parameters | N | Clean accuracy | Drop (pp) | Added latency (ms) | Added latency IQR (ms) | Selected |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    escape = lambda value: str(value).replace("|", "\\|").replace("\n", " ")
    for row in report:
        lines.append("| " + " | ".join(map(escape, (
            f"{row['model']} / {row['vision_encoder']} / {row['seed']}", row["defense"],
            json.dumps(row["defense_params"], sort_keys=True), row["n"],
            f"{100 * row['accuracy']:.2f}%", f"{row['accuracy_drop_pp']:.3f}",
            f"{row['added_latency_ms']:.3f}", f"{row['added_latency_iqr_ms']:.3f}",
            "yes" if row["selected"] else "no"))) + " |")
    (args.output_dir / "defense_costs.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote {len(report)} paired setting comparisons to {args.output_dir}")


if __name__ == "__main__":
    main()

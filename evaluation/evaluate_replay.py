"""Summarize paired controlled-replay results and test intervention effects.

Each input row represents one detector, tracker, sequence, and replay
condition.  The same sequence under the unperturbed condition is used as the
paired control.  This is the only inferential analysis used by the paper: the
historical tracking matrix is intentionally left descriptive because it does
not share one controlled execution path.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel, wilcoxon


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "evaluation/results/raw_detection_replay_unified/replay_metrics_by_sequence.csv"
DEFAULT_OUTPUT_DIR = ROOT / "evaluation/results/replay_analysis"
METRICS = ("MOTA", "IDF1", "HOTA", "IDSW", "FP", "FN")
IDENTIFIERS = ("model", "tracker", "sequence")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute sequence-paired statistics for controlled detection replay."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--control",
        nargs="+",
        default=["jitter_level=none", "confidence_level=none"],
        metavar="COLUMN=VALUE",
        help="Column constraints defining the unperturbed replay condition.",
    )
    parser.add_argument(
        "--condition-columns",
        nargs="+",
        default=["jitter_level", "confidence_level"],
        help="Columns whose unique combinations define replay interventions.",
    )
    parser.add_argument("--metrics", nargs="+", default=list(METRICS))
    parser.add_argument(
        "--include-combined",
        action="store_true",
        help="Also analyze conditions that change more than one intervention variable.",
    )
    return parser.parse_args()


def parse_constraints(values: list[str]) -> dict[str, str]:
    constraints = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Expected COLUMN=VALUE, received: {value}")
        column, expected = value.split("=", 1)
        constraints[column] = expected
    return constraints


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Replay table not found: {path}")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Replay table is empty: {path}")
    return rows


def condition_name(row: dict[str, str], columns: list[str]) -> str:
    return ",".join(f"{column}={row[column]}" for column in columns)


def is_control(row: dict[str, str], constraints: dict[str, str]) -> bool:
    return all(row.get(column) == value for column, value in constraints.items())


def changed_columns(row: dict[str, str], constraints: dict[str, str]) -> list[str]:
    return [column for column, value in constraints.items() if row.get(column) != value]


def paired_p_values(control: np.ndarray, intervention: np.ndarray) -> tuple[float, float]:
    differences = intervention - control
    t_p = float("nan")
    if len(differences) >= 2 and not np.isclose(differences.std(ddof=1), 0.0):
        t_p = float(ttest_rel(intervention, control).pvalue)
    wilcoxon_p = float("nan")
    if not np.allclose(differences, 0.0):
        try:
            wilcoxon_p = float(wilcoxon(intervention, control).pvalue)
        except ValueError:
            pass
    return t_p, wilcoxon_p


def holm_adjust(rows: list[dict], p_column: str, output_column: str) -> None:
    valid = [
        (index, float(row[p_column]))
        for index, row in enumerate(rows)
        if np.isfinite(float(row[p_column]))
    ]
    valid.sort(key=lambda item: item[1])
    running_maximum = 0.0
    for rank, (index, p_value) in enumerate(valid):
        adjusted = min(1.0, (len(valid) - rank) * p_value)
        running_maximum = max(running_maximum, adjusted)
        rows[index][output_column] = running_maximum
    for row in rows:
        row.setdefault(output_column, float("nan"))


def analyze(
    rows: list[dict[str, str]],
    condition_columns: list[str],
    control_constraints: dict[str, str],
    metrics: list[str],
    include_combined: bool,
) -> tuple[list[dict], list[dict]]:
    required = set(IDENTIFIERS) | set(condition_columns) | set(metrics) | set(control_constraints)
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"Replay table is missing columns: {', '.join(sorted(missing))}")

    by_model_tracker: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        by_model_tracker[(row["model"], row["tracker"])].append(row)

    summary_rows, test_rows = [], []
    for (model, tracker), group in sorted(by_model_tracker.items()):
        controls = {row["sequence"]: row for row in group if is_control(row, control_constraints)}
        if not controls:
            raise ValueError(f"No control rows found for {model} + {tracker}.")
        conditions: dict[str, dict[str, dict]] = defaultdict(dict)
        for row in group:
            if not include_combined and len(changed_columns(row, control_constraints)) > 1:
                continue
            conditions[condition_name(row, condition_columns)][row["sequence"]] = row

        for condition, sequence_rows in sorted(conditions.items()):
            sequences = sorted(set(controls) & set(sequence_rows))
            for metric in metrics:
                values = np.asarray([float(sequence_rows[name][metric]) for name in sequences])
                summary_rows.append(
                    {
                        "model": model,
                        "tracker": tracker,
                        "condition": condition,
                        "metric": metric,
                        "n_sequences": len(values),
                        "mean": float(values.mean()),
                        "sample_std": float(values.std(ddof=1)) if len(values) > 1 else float("nan"),
                    }
                )
                if all(is_control(sequence_rows[name], control_constraints) for name in sequences):
                    continue
                changed = changed_columns(sequence_rows[sequences[0]], control_constraints)
                intervention_family = changed[0] if len(changed) == 1 else "combined"
                control_values = np.asarray([float(controls[name][metric]) for name in sequences])
                differences = values - control_values
                t_p, wilcoxon_p = paired_p_values(control_values, values)
                test_rows.append(
                    {
                        "model": model,
                        "tracker": tracker,
                        "condition": condition,
                        "intervention_family": intervention_family,
                        "metric": metric,
                        "n_sequences": len(values),
                        "mean_delta": float(differences.mean()),
                        "sample_std_delta": (
                            float(differences.std(ddof=1)) if len(differences) > 1 else float("nan")
                        ),
                        "paired_t_p": t_p,
                        "wilcoxon_p": wilcoxon_p,
                    }
                )

    # Correct across the levels of each geometry or confidence intervention
    # family for a fixed model, tracker, and response metric.
    families: dict[tuple[str, str, str, str], list[dict]] = defaultdict(list)
    for row in test_rows:
        families[
            (row["model"], row["tracker"], row["metric"], row["intervention_family"])
        ].append(row)
    for family in families.values():
        holm_adjust(family, "paired_t_p", "paired_t_holm_p")
        holm_adjust(family, "wilcoxon_p", "wilcoxon_holm_p")
    return summary_rows, test_rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    rows = read_rows(args.input.resolve())
    summary, tests = analyze(
        rows,
        args.condition_columns,
        parse_constraints(args.control),
        args.metrics,
        args.include_combined,
    )
    output_dir = args.output_dir.resolve()
    write_csv(output_dir / "replay_summary.csv", summary)
    write_csv(output_dir / "replay_paired_tests.csv", tests)
    print(f"Wrote paired replay evaluation to {output_dir}")


if __name__ == "__main__":
    main()

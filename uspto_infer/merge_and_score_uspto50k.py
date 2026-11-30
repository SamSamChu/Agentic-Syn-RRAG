#!/usr/bin/env python3
"""Merge distributed predictions and calculate USPTO-50K Top-k accuracy."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from rdkit import Chem, RDLogger


RDLogger.DisableLog("rdApp.error")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge rank outputs and score atom-map-insensitive exact SMILES accuracy."
    )
    parser.add_argument("--predictions-dir", required=True)
    parser.add_argument("--dataset", required=True, help="Reference USPTO-50K JSON/JSONL.")
    parser.add_argument("--merged-output", default=None)
    parser.add_argument("--metrics-output", default=None)
    return parser.parse_args()


def read_json_records(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        first = handle.read(1)
        handle.seek(0)
        if first.lstrip().startswith("["):
            records = json.load(handle)
            if not isinstance(records, list):
                raise ValueError(f"Expected a JSON array in {path}")
            return records
        return [json.loads(line) for line in handle if line.strip()]


def canonicalize(smiles: object) -> str | None:
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    try:
        molecule = Chem.MolFromSmiles(smiles.strip())
        if molecule is None:
            return None
        for atom in molecule.GetAtoms():
            if atom.HasProp("molAtomMapNumber"):
                atom.ClearProp("molAtomMapNumber")
        return Chem.MolToSmiles(molecule, doRandom=False, canonical=True)
    except Exception:
        return None


def load_predictions(predictions_dir: Path) -> tuple[list[dict], dict]:
    config_path = predictions_dir / "run_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing run metadata: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    expected_files = [
        predictions_dir / f"predictions_rank{rank:02d}.jsonl"
        for rank in range(int(config["num_processes"]))
    ]
    missing_files = [str(path) for path in expected_files if not path.is_file()]
    if missing_files:
        raise FileNotFoundError(f"Missing rank prediction files: {missing_files}")

    rows: list[dict] = []
    for path in expected_files:
        rows.extend(read_json_records(path))
    return rows, config


def expected_source_indices(references: list[dict], task_type: str) -> list[int]:
    if task_type == "all":
        return list(range(len(references)))
    return [
        index
        for index, reference in enumerate(references)
        if str(reference.get("Task type")) == task_type
    ]


def validate_and_sort(
    rows: list[dict],
    references: list[dict],
    expected_indices: list[int],
) -> list[dict]:
    expected_set = set(expected_indices)
    by_index: dict[int, dict] = {}
    for row in rows:
        index = int(row["source_index"])
        if index in by_index:
            raise ValueError(f"Duplicate source_index in predictions: {index}")
        if index < 0 or index >= len(references):
            raise ValueError(f"Out-of-range source_index in predictions: {index}")
        if index not in expected_set:
            raise ValueError(
                f"source_index {index} does not belong to the selected task type"
            )
        reference_task = str(references[index].get("Task type"))
        if str(row.get("Task type")) != reference_task:
            raise ValueError(
                f"Task type mismatch at source_index {index}: "
                f"{row.get('Task type')!r} != {reference_task!r}"
            )
        by_index[index] = row

    missing = sorted(expected_set.difference(by_index))
    if missing:
        preview = missing[:20]
        raise ValueError(
            f"Predictions are incomplete: missing {len(missing)} records; first indices: {preview}"
        )
    return [by_index[index] for index in expected_indices]


def calculate_metrics(rows: list[dict], references: list[dict], num_samples: int) -> dict:
    correct: defaultdict[str, int] = defaultdict(int)
    totals: defaultdict[str, int] = defaultdict(int)
    invalid_predictions = 0
    invalid_gold = 0
    wrong_prediction_counts = 0

    for row in rows:
        source_index = int(row["source_index"])
        reference = references[source_index]
        task_type = str(reference["Task type"])
        gold = canonicalize(reference["output"])
        if gold is None:
            invalid_gold += 1

        predictions = row.get("predicted_answer")
        if not isinstance(predictions, list):
            raise ValueError(
                f"predicted_answer must be a list at source_index {source_index}"
            )
        if len(predictions) != num_samples:
            wrong_prediction_counts += 1

        hit = False
        for prediction in predictions:
            canonical_prediction = canonicalize(prediction)
            if canonical_prediction is None:
                invalid_predictions += 1
                continue
            if gold is not None and canonical_prediction == gold:
                hit = True

        totals[task_type] += 1
        correct[task_type] += int(hit)

    by_task = {}
    for task_type in sorted(totals, key=str.casefold):
        by_task[task_type] = {
            "correct": correct[task_type],
            "total": totals[task_type],
            "accuracy": correct[task_type] / totals[task_type],
        }

    total = sum(totals.values())
    total_correct = sum(correct.values())
    return {
        "top_k": num_samples,
        "num_records": total,
        "overall": {
            "correct": total_correct,
            "total": total,
            "accuracy": total_correct / total if total else 0.0,
        },
        "by_task": by_task,
        "invalid_gold": invalid_gold,
        "invalid_predictions": invalid_predictions,
        "records_with_unexpected_prediction_count": wrong_prediction_counts,
    }


def main() -> None:
    args = parse_args()
    predictions_dir = Path(args.predictions_dir).resolve()
    dataset_path = Path(args.dataset).resolve()
    merged_path = (
        Path(args.merged_output).resolve()
        if args.merged_output
        else predictions_dir / "predictions_merged.jsonl"
    )
    metrics_path = (
        Path(args.metrics_output).resolve()
        if args.metrics_output
        else predictions_dir / "metrics.json"
    )

    references = read_json_records(dataset_path)
    rows, run_config = load_predictions(predictions_dir)
    source_total_records = int(
        run_config.get("source_total_records", run_config["total_records"])
    )
    if source_total_records != len(references):
        raise ValueError(
            "Dataset size differs from the inference run: "
            f"{len(references)} != {source_total_records}"
        )
    task_type = str(run_config.get("task_type", "all"))
    if task_type not in {"all", "Retro", "forward"}:
        raise ValueError(f"Unsupported task_type in run_config.json: {task_type!r}")
    selected_indices = expected_source_indices(references, task_type)
    if int(run_config["total_records"]) != len(selected_indices):
        raise ValueError(
            "Selected dataset size differs from the inference run: "
            f"{len(selected_indices)} != {run_config['total_records']}"
        )
    rows = validate_and_sort(rows, references, selected_indices)
    metrics = calculate_metrics(rows, references, int(run_config["num_samples"]))

    merged_path.parent.mkdir(parents=True, exist_ok=True)
    with merged_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    print(f"Top-{metrics['top_k']} overall: {metrics['overall']['accuracy']:.6f} ")
    for task_type, result in metrics["by_task"].items():
        print(
            f"  {task_type}: {result['accuracy']:.6f} "
            f"({result['correct']}/{result['total']})"
        )
    print(f"Merged predictions: {merged_path}")
    print(f"Metrics: {metrics_path}")


if __name__ == "__main__":
    main()

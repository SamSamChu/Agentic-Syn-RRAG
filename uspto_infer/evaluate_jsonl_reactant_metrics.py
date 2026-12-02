#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rdkit import Chem, RDLogger

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from utils.reaction_plausibility import check_reactant_scaffold_conservation

RDLogger.DisableLog("rdApp.*")

DEFAULT_GOLD = os.path.join(SCRIPT_DIR, "data", "test_50k_class.json")
DEFAULT_TOP_KS = (1, 3, 5, 10)


GOLD_REACTANT_FIELDS = (
    "gold",
    "gold_canonical",
    "reactants",
    "reactant",
    "patent_reactants",
    "gold_reactants",
    "gold_answer",
    "answer",
    "output",
)
PRODUCT_FIELDS = (
    "product_canonical",
    "product",
    "Products",
    "products",
    "patent_products",
    "target",
    "target_smiles",
)
INDEX_FIELDS = ("__metric_index", "index", "idx", "sample_idx", "id", "source_index")


METRICS = (
    "accuracy",
    "smiles_valid",
    "elemental_consistent",
    "scaffold_valid",
    "all_checks",
)

NON_ACCURACY_METRICS = tuple(metric for metric in METRICS if metric != "accuracy")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate uspto_infer JSONL reactant candidates with the syn_rrag "
            "reactant metrics. Historical index/product/candidates JSONL is also supported."
        )
    )
    parser.add_argument(
        "--predictions",
        nargs="+",
        required=True,
        help=(
            "One or more JSONL files in infer predicted_answer format or historical "
            "syn_rrag candidates[*].smiles format."
        ),
    )
    parser.add_argument(
        "--gold",
        default=DEFAULT_GOLD,
        help="Gold JSONL/CSV/JSON file. Default: data/test_50k_class.json",
    )
    parser.add_argument(
        "--task_type",
        "--task-type",
        dest="task_type",
        choices=("Retro", "forward", "all"),
        default="Retro",
        help="Task records to evaluate. Reactant metrics normally use Retro. Default: Retro.",
    )
    parser.add_argument(
        "--top_ks",
        default="1,3,5,10",
        help="Comma-separated top-k values. Default: 1,3,5,10",
    )
    parser.add_argument(
        "--index_col",
        default=None,
        help="Gold index column. Auto-detected by default.",
    )
    parser.add_argument(
        "--product_col",
        default=None,
        help="Gold product column. Auto-detected by default.",
    )
    parser.add_argument(
        "--reactants_col",
        default=None,
        help="Gold reactants column. Auto-detected by default; prefers 'gold'.",
    )
    parser.add_argument(
        "--output_prefix",
        default=None,
        help=(
            "Optional output prefix. Writes *_summary.json and *_per_record.csv. "
            "With multiple prediction files, the prediction stem is appended."
        ),
    )
    parser.add_argument(
        "--scaffold_timeout",
        type=int,
        default=5,
        help="Timeout in seconds for scaffold conservation checks. Default: 5",
    )
    parser.add_argument(
        "--keep_atom_maps",
        action="store_true",
        help="Keep atom maps during canonical comparison. Default strips atom maps.",
    )
    parser.add_argument(
        "--progress_every",
        type=int,
        default=250,
        help="Print progress every N records while evaluating. Use 0 to disable. Default: 250",
    )
    parser.add_argument(
        "--skip_scaffold",
        action="store_true",
        help="Debug mode: skip scaffold_valid and all_checks scaffold computation.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=1,
        help="Number of worker processes for per-record metric evaluation. Default: 1",
    )
    return parser.parse_args()


def parse_top_ks(value: str) -> Tuple[int, ...]:
    top_ks = tuple(sorted({int(item) for item in value.split(",") if item.strip()}))
    if not top_ks or any(k <= 0 for k in top_ks):
        raise ValueError("--top_ks must contain positive integers")
    return top_ks


def load_jsonl(path: str) -> List[dict]:
    rows: List[dict] = []
    with open(path, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_no}")
            rows.append(row)
    return rows


def load_records(path: str) -> List[dict]:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".jsonl":
        return load_jsonl(path)
    if ext == ".csv":
        with open(path, newline="", encoding="utf-8-sig") as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    if ext == ".json":
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        if isinstance(data, list):
            return [row for row in data if isinstance(row, dict)]
        if isinstance(data, dict):
            for key in ("records", "data", "examples", "rows"):
                value = data.get(key)
                if isinstance(value, list):
                    return [row for row in value if isinstance(row, dict)]
            return [data]
    raise ValueError(f"Unsupported file format: {path}")


def selected_task(row: dict, task_type: str) -> bool:
    if task_type == "all":
        return True
    value = row.get("Task type", row.get("task_type"))
    return value in (None, "") or str(value) == task_type


def extract_class_label(row: dict) -> str:
    existing = row.get("class_label")
    if existing not in (None, ""):
        return str(existing)
    text = str(row.get("question", row.get("instruction", "")) or "")
    match = re.search(
        r"(?:synthesis\s+)?reaction class(?:ification)?\s+(?:is|=)\s*([^.;,?\n]+)",
        text,
        flags=re.IGNORECASE,
    )
    return match.group(1).strip() if match else ""


def source_index_sort_key(item: Tuple[int, dict]) -> Tuple[int, int]:
    offset, row = item
    try:
        return 0, int(row["source_index"])
    except (KeyError, TypeError, ValueError):
        return 1, offset


def load_prediction_records(path: str, task_type: str) -> Tuple[List[dict], dict]:
    """Load either infer records or historical syn_rrag candidate records.

    Infer rows are adapted in memory only. The input JSONL is never rewritten.
    """
    raw_records = load_jsonl(path)
    infer_flags = ["predicted_answer" in row for row in raw_records]
    if any(infer_flags) and not all(infer_flags):
        raise ValueError(
            f"Mixed prediction schemas in {path}: every row must use the same schema"
        )
    input_schema = "infer" if infer_flags and all(infer_flags) else "syn_rrag"
    selected = [
        (offset, row)
        for offset, row in enumerate(raw_records)
        if selected_task(row, task_type)
    ]

    if input_schema == "infer":
        selected.sort(key=source_index_sort_key)
        seen_source_indices = set()
        records: List[dict] = []
        for metric_index, (_, row) in enumerate(selected):
            predictions = row.get("predicted_answer")
            if not isinstance(predictions, list):
                raise ValueError(
                    f"predicted_answer must be a list at source_index "
                    f"{row.get('source_index')!r}"
                )
            source_index = row.get("source_index")
            if source_index not in (None, ""):
                key = str(source_index)
                if key in seen_source_indices:
                    raise ValueError(f"Duplicate source_index in {path}: {source_index}")
                seen_source_indices.add(key)
            records.append(
                {
                    "index": metric_index,
                    "source_index": source_index,
                    "product": row.get("product", row.get("Products", "")),
                    "class_label": extract_class_label(row),
                    "candidates": [
                        {"rank": rank, "smiles": str(smiles or "")}
                        for rank, smiles in enumerate(predictions, start=1)
                    ],
                }
            )
    else:
        records = [dict(row) for _, row in selected]

    meta = {
        "input_schema": input_schema,
        "task_type": task_type,
        "source_records_loaded": len(raw_records),
        "records_after_task_filter": len(records),
    }
    return records, meta


def first_existing(row: dict, names: Sequence[str]) -> Optional[str]:
    for name in names:
        if name in row and row[name] not in (None, ""):
            return name
    return None


def split_raw_components(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        parts: List[str] = []
        for item in value:
            if isinstance(item, dict):
                parts.extend(split_raw_components(item.get("smiles", "")))
            else:
                parts.extend(split_raw_components(item))
        return parts
    text = str(value).strip()
    if not text:
        return []
    return [part.strip() for part in text.replace("|", ".").split(".") if part.strip()]


def clear_atom_maps(mol: Chem.Mol) -> Chem.Mol:
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return mol


@lru_cache(maxsize=None)
def canonicalize_component(smiles: str, keep_atom_maps: bool = False) -> Optional[str]:
    try:
        mol = Chem.MolFromSmiles(str(smiles or "").strip())
    except Exception:
        return None
    if mol is None:
        return None
    if not keep_atom_maps:
        clear_atom_maps(mol)
    try:
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    except Exception:
        return None


@lru_cache(maxsize=None)
def canonical_components_from_parts(
    parts: Tuple[str, ...],
    keep_atom_maps: bool = False,
) -> Optional[Tuple[str, ...]]:
    if not parts:
        return tuple()
    canonical = []
    for part in parts:
        item = canonicalize_component(part, keep_atom_maps=keep_atom_maps)
        if item is None:
            return None
        canonical.append(item)
    return tuple(sorted(canonical))


def canonical_components(value: Any, keep_atom_maps: bool = False) -> Optional[List[str]]:
    result = canonical_components_from_parts(
        tuple(split_raw_components(value)),
        keep_atom_maps=keep_atom_maps,
    )
    if result is None:
        return None
    return list(result)


@lru_cache(maxsize=None)
def canonical_join_from_parts(
    parts: Tuple[str, ...],
    keep_atom_maps: bool = False,
) -> Optional[str]:
    items = canonical_components_from_parts(parts, keep_atom_maps=keep_atom_maps)
    if items is None:
        return None
    return ".".join(items)


def canonical_join(value: Any, keep_atom_maps: bool = False) -> Optional[str]:
    return canonical_join_from_parts(
        tuple(split_raw_components(value)),
        keep_atom_maps=keep_atom_maps,
    )


@lru_cache(maxsize=None)
def elements_from_parts(parts: Tuple[str, ...]) -> Optional[frozenset[str]]:
    if not parts:
        return frozenset()
    found = set()
    for smiles in parts:
        try:
            mol = Chem.MolFromSmiles(smiles)
        except Exception:
            return None
        if mol is None:
            return None
        found.update(atom.GetSymbol() for atom in mol.GetAtoms())
    return frozenset(found)


@lru_cache(maxsize=None)
def element_consistent_from_parts(reactant_parts: Tuple[str, ...], product: str) -> bool:
    reactant_elements = elements_from_parts(reactant_parts)
    product_elements = elements_from_parts(tuple(split_raw_components(product)))
    if reactant_elements is None or product_elements is None:
        return False
    return product_elements.issubset(reactant_elements)


@lru_cache(maxsize=None)
def scaffold_valid_from_parts(
    reactant_parts: Tuple[str, ...],
    product: str,
    timeout: int,
) -> bool:
    if not reactant_parts:
        return False
    try:
        result = check_reactant_scaffold_conservation(
            list(reactant_parts),
            product,
            timeout=timeout,
        )
    except Exception:
        return False
    return bool(result.get("valid"))


def sorted_candidate_smiles(record: dict) -> List[str]:
    candidates = record.get("candidates") or []
    if not isinstance(candidates, list):
        return []

    def rank_of(item: Any) -> int:
        if not isinstance(item, dict):
            return 10**9
        try:
            return int(item.get("rank", 10**9))
        except Exception:
            return 10**9

    smiles = []
    for item in sorted(candidates, key=rank_of):
        if isinstance(item, dict):
            value = item.get("smiles", "")
        else:
            value = item
        smiles.append(str(value or "").strip())
    return smiles


def candidate_metrics(
    reactants: Any,
    product: str,
    gold_reactants: str,
    scaffold_timeout: int,
    keep_atom_maps: bool,
    skip_scaffold: bool = False,
) -> Dict[str, bool]:
    parts = tuple(split_raw_components(reactants))
    pred_join = canonical_join_from_parts(parts, keep_atom_maps=keep_atom_maps)
    valid = pred_join is not None

    accuracy = False
    if valid:
        pred_set = set(canonical_components_from_parts(parts, keep_atom_maps=keep_atom_maps) or [])
        gold_set = set(canonical_components(gold_reactants, keep_atom_maps=keep_atom_maps) or [])
        accuracy = bool(gold_set and gold_set.issubset(pred_set))

    elemental = bool(valid and element_consistent_from_parts(parts, product))
    scaffold = False
    if not skip_scaffold:
        scaffold = bool(valid and scaffold_valid_from_parts(parts, product, scaffold_timeout))

    return {
        "accuracy": accuracy,
        "smiles_valid": bool(valid),
        "elemental_consistent": elemental,
        "scaffold_valid": scaffold,
        "all_checks": bool(valid and elemental and scaffold),
    }


def build_gold_lookup(
    path: str,
    index_col: Optional[str],
    product_col: Optional[str],
    reactants_col: Optional[str],
    keep_atom_maps: bool,
    task_type: str,
) -> Tuple[Dict[str, dict], Dict[str, dict], dict]:
    source_rows = load_records(path)
    rows = [row for row in source_rows if selected_task(row, task_type)]
    benchmark_schema = any(
        "Task type" in row and ("Products" in row or "output" in row)
        for row in source_rows
    )
    if benchmark_schema:
        prepared_rows = []
        for metric_index, source_row in enumerate(rows):
            row = dict(source_row)
            row["__metric_index"] = metric_index
            if not row.get("class_label"):
                row["class_label"] = extract_class_label(row)
            prepared_rows.append(row)
        rows = prepared_rows

    by_index: Dict[str, dict] = {}
    by_product: Dict[str, dict] = {}
    skipped = 0
    duplicate_indices: Counter[str] = Counter()

    for row in rows:
        idx_name = index_col or first_existing(row, INDEX_FIELDS)
        product_name = product_col or first_existing(row, PRODUCT_FIELDS)
        reactants_name = reactants_col or first_existing(row, GOLD_REACTANT_FIELDS)
        if not reactants_name:
            skipped += 1
            continue

        reactants = str(row.get(reactants_name, "") or "").strip()
        if not reactants:
            skipped += 1
            continue

        item = {
            "index": str(row[idx_name]) if idx_name and row.get(idx_name) not in (None, "") else "",
            "product": str(row.get(product_name, "") or "") if product_name else "",
            "reactants": reactants,
            "class_label": extract_class_label(row),
            "reactants_field": reactants_name,
            "product_field": product_name or "",
            "index_field": idx_name or "",
        }

        if item["index"]:
            duplicate_indices[item["index"]] += 1
            by_index[item["index"]] = item
        if item["product"]:
            product_key = canonical_join(item["product"], keep_atom_maps=keep_atom_maps)
            if product_key:
                by_product[product_key] = item

    meta = {
        "path": path,
        "records_loaded": len(source_rows),
        "task_type": task_type,
        "records_after_task_filter": len(rows),
        "records_skipped_without_reactants": skipped,
        "index_keys": len(by_index),
        "product_keys": len(by_product),
        "duplicate_index_count": sum(1 for count in duplicate_indices.values() if count > 1),
    }
    return by_index, by_product, meta


def find_gold_record(
    pred_record: dict,
    by_index: Dict[str, dict],
    by_product: Dict[str, dict],
    keep_atom_maps: bool,
) -> Tuple[Optional[dict], str]:
    idx = pred_record.get("index")
    if idx is not None and str(idx) in by_index:
        return by_index[str(idx)], "index"

    product_key = canonical_join(pred_record.get("product", ""), keep_atom_maps=keep_atom_maps)
    if product_key and product_key in by_product:
        return by_product[product_key], "product"

    return None, "missing"


def evaluate_prepared_record(task: dict) -> dict:
    record = task["record"]
    gold_record = task["gold_record"]
    match_method = task["match_method"]
    top_ks = task["top_ks"]
    scaffold_timeout = task["scaffold_timeout"]
    keep_atom_maps = task["keep_atom_maps"]
    skip_scaffold = task["skip_scaffold"]

    product = str(record.get("product", "") or "")
    candidates = sorted_candidate_smiles(record)
    row = {
        "index": record.get("index"),
        "class_label": record.get("class_label"),
        "gold_class_label": "",
        "match_method": match_method,
        "product_match": "",
        "product": product,
        "gold_product": "",
        "gold_reactants": "",
        "num_candidates": len(candidates),
    }
    result = {
        "offset": task["offset"],
        "row": row,
        "matched": 0,
        "missing_gold": 0,
        "product_mismatch": 0,
        "match_method": match_method,
        "candidate_count": len(candidates),
        "successes": {k: {metric: 0 for metric in METRICS} for k in top_ks},
        "mean_sums": {k: {metric: 0.0 for metric in METRICS} for k in top_ks},
        "every_counts": {k: {metric: 0 for metric in METRICS} for k in top_ks},
    }

    if gold_record is None:
        result["missing_gold"] = 1
        for k in top_ks:
            for metric in METRICS:
                row[f"top{k}_{metric}"] = ""
                row[f"top{k}_{metric}_mean"] = ""
                row[f"top{k}_{metric}_every"] = ""
        return result

    result["matched"] = 1
    gold_product = str(gold_record.get("product", "") or "")
    gold_reactants = str(gold_record.get("reactants", "") or "")
    if not product and gold_product:
        product = gold_product
        row["product"] = product
    pred_product_key = canonical_join(product, keep_atom_maps=keep_atom_maps)
    gold_product_key = canonical_join(gold_product, keep_atom_maps=keep_atom_maps)
    products_match = bool(pred_product_key and gold_product_key and pred_product_key == gold_product_key)
    if not products_match:
        result["product_mismatch"] = 1

    row.update(
        {
            "gold_class_label": gold_record.get("class_label", ""),
            "product_match": int(products_match),
            "gold_product": gold_product,
            "gold_reactants": gold_reactants,
        }
    )

    product_for_metrics = gold_product or product
    candidate_results = [
        candidate_metrics(
            candidate,
            product=product_for_metrics,
            gold_reactants=gold_reactants,
            scaffold_timeout=scaffold_timeout,
            keep_atom_maps=keep_atom_maps,
            skip_scaffold=skip_scaffold,
        )
        for candidate in candidates
    ]

    for k in top_ks:
        current = candidate_results[:k]
        for metric in METRICS:
            passed_count = sum(1 for candidate_result in current if candidate_result[metric])
            passed = passed_count > 0
            fraction = passed_count / len(current) if current else 0.0
            every = int(bool(current) and passed_count == len(current))

            row[f"top{k}_{metric}"] = int(passed)
            row[f"top{k}_{metric}_mean"] = fraction
            row[f"top{k}_{metric}_every"] = every

            if passed:
                result["successes"][k][metric] += 1
            result["mean_sums"][k][metric] += fraction
            result["every_counts"][k][metric] += every

    return result


def evaluate_prediction_file(
    prediction_path: str,
    gold_by_index: Dict[str, dict],
    gold_by_product: Dict[str, dict],
    gold_meta: dict,
    top_ks: Sequence[int],
    scaffold_timeout: int,
    keep_atom_maps: bool,
    progress_every: int = 0,
    skip_scaffold: bool = False,
    num_workers: int = 1,
    task_type: str = "Retro",
) -> Tuple[dict, List[dict]]:
    records, prediction_meta = load_prediction_records(prediction_path, task_type)
    successes = {k: {metric: 0 for metric in METRICS} for k in top_ks}
    mean_sums = {k: {metric: 0.0 for metric in METRICS} for k in top_ks}
    every_counts = {k: {metric: 0 for metric in METRICS} for k in top_ks}
    per_record_by_offset: Dict[int, dict] = {}
    matched = 0
    matched_by = Counter()
    product_mismatch = 0
    missing_gold = 0
    candidate_count_hist = Counter()

    tasks = []
    for offset, record in enumerate(records, start=1):
        gold_record, match_method = find_gold_record(
            record,
            gold_by_index,
            gold_by_product,
            keep_atom_maps=keep_atom_maps,
        )
        tasks.append(
            {
                "offset": offset,
                "record": record,
                "gold_record": gold_record,
                "match_method": match_method,
                "top_ks": tuple(top_ks),
                "scaffold_timeout": scaffold_timeout,
                "keep_atom_maps": keep_atom_maps,
                "skip_scaffold": skip_scaffold,
            }
        )

    def absorb(result: dict) -> None:
        nonlocal matched, product_mismatch, missing_gold
        matched += result["matched"]
        missing_gold += result["missing_gold"]
        product_mismatch += result["product_mismatch"]
        matched_by[result["match_method"]] += 1
        candidate_count_hist[str(result["candidate_count"])] += 1
        per_record_by_offset[result["offset"]] = result["row"]
        for k in top_ks:
            for metric in METRICS:
                successes[k][metric] += result["successes"][k][metric]
                mean_sums[k][metric] += result["mean_sums"][k][metric]
                every_counts[k][metric] += result["every_counts"][k][metric]

    worker_count = max(1, int(num_workers or 1))
    if worker_count == 1:
        for index, task in enumerate(tasks, start=1):
            if progress_every and (index == 1 or index % progress_every == 0 or index == len(tasks)):
                print(
                    f"[{os.path.basename(prediction_path)}] evaluating {index}/{len(tasks)}",
                    file=sys.stderr,
                    flush=True,
                )
            absorb(evaluate_prepared_record(task))
    else:
        print(
            f"[{os.path.basename(prediction_path)}] using {worker_count} worker processes",
            file=sys.stderr,
            flush=True,
        )
        completed = 0
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            futures = [executor.submit(evaluate_prepared_record, task) for task in tasks]
            for future in as_completed(futures):
                absorb(future.result())
                completed += 1
                if progress_every and (
                    completed == 1 or completed % progress_every == 0 or completed == len(tasks)
                ):
                    print(
                        f"[{os.path.basename(prediction_path)}] completed {completed}/{len(tasks)}",
                        file=sys.stderr,
                        flush=True,
                    )

    per_record = [per_record_by_offset[offset] for offset in sorted(per_record_by_offset)]
    metrics_summary: Dict[str, Dict[str, dict]] = {}
    for k in top_ks:
        key = f"top_{k}"
        metrics_summary[key] = {}
        for metric in METRICS:
            count = successes[k][metric]
            metrics_summary[key][metric] = {
                "count": count,
                "total": matched,
                "rate": count / matched if matched else None,
                "mean_sum": mean_sums[k][metric],
                "mean_rate": mean_sums[k][metric] / matched if matched else None,
                "every_count": every_counts[k][metric],
                "every_rate": every_counts[k][metric] / matched if matched else None,
            }

    summary = {
        "prediction_file": prediction_path,
        "prediction_name": os.path.splitext(os.path.basename(prediction_path))[0],
        "prediction_input": prediction_meta,
        "gold": gold_meta,
        "records_loaded": len(records),
        "records_matched_to_gold": matched,
        "records_missing_gold": missing_gold,
        "match_methods": dict(matched_by),
        "product_mismatch_count": product_mismatch,
        "candidate_count_histogram": dict(sorted(candidate_count_hist.items(), key=lambda item: int(item[0]))),
        "top_ks": list(top_ks),
        "metrics": metrics_summary,
        "skip_scaffold": skip_scaffold,
        "num_workers": worker_count,
        "metric_notes": {
            "accuracy": "Gold canonical reactant component set is a subset of the predicted component set.",
            "smiles_valid": "At least one candidate in top-k can be parsed and canonicalized by RDKit.",
            "elemental_consistent": "Product element set is a subset of the predicted reactant element set.",
            "scaffold_valid": "check_reactant_scaffold_conservation returns valid=True. In --skip_scaffold mode this is forced to false.",
            "all_checks": "Same candidate passes smiles_valid, elemental_consistent, and scaffold_valid.",
            "mean_rate": "Average per-record fraction of top-k candidates passing the metric.",
            "every_rate": "Fraction of records where every candidate in top-k passes the metric.",
        },
    }
    return summary, per_record

def format_count_rate(item: dict) -> str:
    rate = item["rate"]
    if rate is None:
        return f"{item['count']}/{item['total']} (NA)"
    return f"{item['count']}/{item['total']} ({rate * 100:.2f}%)"


def print_accuracy_table(summary: dict) -> None:
    print("reactant accuracy (top-k)")
    header = ["metric"] + [f"top-{k}" for k in summary["top_ks"]]
    row = ["accuracy"]
    for k in summary["top_ks"]:
        row.append(format_count_rate(summary["metrics"][f"top_{k}"]["accuracy"]))
    print("\t".join(header))
    print("\t".join(row))


def print_metric_table(summary: dict, value_key: str, label: str) -> None:
    header = [f"metric ({label})"] + [f"top-{k}" for k in summary["top_ks"]]
    print("\t".join(header))
    for metric in NON_ACCURACY_METRICS:
        row = [metric]
        for k in summary["top_ks"]:
            item = summary["metrics"][f"top_{k}"][metric]
            if value_key == "rate":
                row.append(format_count_rate(item))
            elif value_key == "mean_rate":
                rate = item["mean_rate"]
                row.append(
                    f"{item['mean_sum']:.2f}/{item['total']} (NA)"
                    if rate is None
                    else f"{item['mean_sum']:.2f}/{item['total']} ({rate * 100:.2f}%)"
                )
            elif value_key == "every_rate":
                rate = item["every_rate"]
                row.append(
                    f"{item['every_count']}/{item['total']} (NA)"
                    if rate is None
                    else f"{item['every_count']}/{item['total']} ({rate * 100:.2f}%)"
                )
            else:
                raise ValueError(f"Unknown value key: {value_key}")
        print("\t".join(row))


def print_summary(summary: dict) -> None:
    print("=" * 80)
    print(f"PREDICTIONS: {summary['prediction_file']}")
    print(
        "Loaded {records_loaded}; matched gold {records_matched_to_gold}; "
        "missing gold {records_missing_gold}; product mismatches {product_mismatch_count}".format(
            **summary
        )
    )
    print_accuracy_table(summary)
    print()
    print_metric_table(summary, "rate", "any")
    print()
    print_metric_table(summary, "mean_rate", "mean")
    print()
    print_metric_table(summary, "every_rate", "every")


def output_paths(prefix: str, prediction_path: str, multiple: bool) -> Tuple[str, str]:
    if multiple:
        stem = os.path.splitext(os.path.basename(prediction_path))[0]
        prefix = f"{prefix}_{stem}"
    return f"{prefix}_summary.json", f"{prefix}_per_record.csv"


def write_outputs(
    prefix: str,
    prediction_path: str,
    multiple: bool,
    summary: dict,
    per_record: List[dict],
) -> None:
    summary_path, per_record_path = output_paths(prefix, prediction_path, multiple)
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    if per_record:
        with open(per_record_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(per_record[0].keys()))
            writer.writeheader()
            writer.writerows(per_record)
    print(f"Wrote {summary_path}")
    print(f"Wrote {per_record_path}")


def main() -> None:
    args = parse_args()
    top_ks = parse_top_ks(args.top_ks)
    keep_atom_maps = bool(args.keep_atom_maps)
    gold_by_index, gold_by_product, gold_meta = build_gold_lookup(
        args.gold,
        args.index_col,
        args.product_col,
        args.reactants_col,
        keep_atom_maps=keep_atom_maps,
        task_type=args.task_type,
    )

    all_summaries = []
    multiple = len(args.predictions) > 1
    for prediction_path in args.predictions:
        summary, per_record = evaluate_prediction_file(
            prediction_path,
            gold_by_index=gold_by_index,
            gold_by_product=gold_by_product,
            gold_meta=gold_meta,
            top_ks=top_ks,
            scaffold_timeout=args.scaffold_timeout,
            keep_atom_maps=keep_atom_maps,
            progress_every=args.progress_every,
            skip_scaffold=args.skip_scaffold,
            num_workers=args.num_workers,
            task_type=args.task_type,
        )
        all_summaries.append(summary)
        print_summary(summary)
        if args.output_prefix:
            write_outputs(args.output_prefix, prediction_path, multiple, summary, per_record)

    if args.output_prefix and multiple:
        combined_path = f"{args.output_prefix}_combined_summary.json"
        with open(combined_path, "w", encoding="utf-8") as handle:
            json.dump(all_summaries, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        print(f"Wrote {combined_path}")


if __name__ == "__main__":
    main()

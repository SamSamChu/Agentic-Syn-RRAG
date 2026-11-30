#!/usr/bin/env python3
"""USPTO-50K inference with adaptive OOM batch splitting.

The requested batch boundary is preserved. When generation runs out of GPU
memory, only that batch is recursively split, for example 8 -> 4 -> 2 -> 1.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
from pathlib import Path

import torch
from accelerate import Accelerator
from datasets import load_dataset
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig


REQUIRED_COLUMNS = {"instruction", "output", "Task type"}
CPU_THREADS = 1
DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run data-parallel beam-search inference on USPTO-50K."
    )
    parser.add_argument("--model", required=True, help="Final Hugging Face model directory.")
    parser.add_argument("--dataset", required=True, help="USPTO-50K test JSON/JSONL file.")
    parser.add_argument("--output-dir", required=True, help="Directory for per-rank predictions.")
    parser.add_argument("--num-samples", type=int, default=10, help="Beam width and returned Top-k.")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size per process/GPU.")
    parser.add_argument(
        "--oom-split",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Recursively split only an OOM batch into halves. "
            "For batch size 8 the fallback is 8 -> 4 -> 2 -> 1. Default: enabled."
        ),
    )
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--dtype", choices=DTYPES, default="bfloat16")
    parser.add_argument(
        "--task-type",
        choices=("all", "Retro", "forward"),
        default="Retro",
        help="Generate all records or only one task type. Default: Retro.",
    )
    parser.add_argument(
        "--add-special-tokens",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Pass add_special_tokens to tokenization. Default: disabled.",
    )
    parser.add_argument(
        "--attn-implementation",
        choices=("auto", "eager", "sdpa", "flash_attention_2"),
        default="sdpa",
        help="Attention implementation passed to from_pretrained. Default: sdpa.",
    )
    parser.add_argument(
        "--use-model-defaults",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Compatibility flag; historical generation always uses false.",
    )
    parser.add_argument(
        "--decode-until-eos",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Decode only tokens before the first EOS and strip whitespace. Default: enabled.",
    )
    return parser.parse_args()


def render_prompts(tokenizer, questions: list[str]) -> list[str]:
    messages = [[{"role": "user", "content": question}] for question in questions]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def build_generation(tokenizer, args: argparse.Namespace) -> GenerationConfig:
    """Build GenerationConfig in the same order as llama_uspto50k/infer.py."""
    generation = GenerationConfig(
        do_sample=False,
        num_beams=1,
        max_new_tokens=args.max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=True,
        length_penalty=0.0,
        min_new_tokens=1,
    )
    generation.length_penalty = 1.0
    generation.num_beams = args.num_samples
    generation.num_return_sequences = args.num_samples
    return generation


def decode_predictions(
    tokenizer,
    token_ids: torch.Tensor,
    generation: GenerationConfig,
    decode_until_eos: bool,
) -> list[str]:
    if not decode_until_eos:
        return tokenizer.batch_decode(token_ids, skip_special_tokens=True)

    decoded: list[str] = []
    eos_token_id = generation.eos_token_id
    eos_token_ids = [eos_token_id] if isinstance(eos_token_id, int) else eos_token_id
    for row in token_ids:
        ids = row.tolist()
        ends = [index for index, token in enumerate(ids) if token in eos_token_ids]
        if ends:
            ids = ids[: ends[0]]
        decoded.append(tokenizer.decode(ids, skip_special_tokens=True).strip())
    return decoded


def collect_runtime_info(device: torch.device) -> dict:
    packages = (
        "transformers",
        "tokenizers",
        "safetensors",
        "accelerate",
        "datasets",
        "numpy",
    )
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "packages": versions,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }


def increment_batch_count(stats: dict, field: str, batch_size: int) -> None:
    counts = stats[field]
    key = str(batch_size)
    counts[key] = counts.get(key, 0) + 1


def generate_once(
    model,
    tokenizer,
    generation: GenerationConfig,
    device: torch.device,
    args: argparse.Namespace,
    questions: list[str],
) -> list[str]:
    """Generate one physical batch and return flattened sample-major beams."""
    prompts = render_prompts(tokenizer, questions)
    inputs = tokenizer(
        prompts,
        padding=True,
        add_special_tokens=args.add_special_tokens,
        return_tensors="pt",
    ).to(device)
    prompt_length = inputs["input_ids"].shape[1]

    with torch.inference_mode():
        result = model.generate(
            **inputs,
            generation_config=generation,
            use_model_defaults=False,
            do_sample=False,
            num_beams=args.num_samples,
            num_return_sequences=args.num_samples,
            return_dict_in_generate=True,
            output_scores=False,
        )

    return decode_predictions(
        tokenizer,
        result.sequences[:, prompt_length:],
        generation,
        args.decode_until_eos,
    )


def generate_with_oom_split(
    model,
    tokenizer,
    generation: GenerationConfig,
    device: torch.device,
    args: argparse.Namespace,
    questions: list[str],
    stats: dict,
    process_index: int,
) -> list[str]:
    """Generate in order, recursively halving a batch only after CUDA OOM."""
    batch_size = len(questions)
    try:
        decoded = generate_once(model, tokenizer, generation, device, args, questions)
        increment_batch_count(stats, "successful_batch_sizes", batch_size)
        return decoded
    except torch.OutOfMemoryError:
        increment_batch_count(stats, "oom_batch_sizes", batch_size)
        if not args.oom_split or batch_size == 1:
            raise

    stats["oom_split_events"] += 1
    if device.type == "cuda":
        torch.cuda.empty_cache()
    midpoint = batch_size // 2
    print(
        f"rank {process_index} CUDA OOM: split batch {batch_size} into "
        f"{midpoint} + {batch_size - midpoint}",
        flush=True,
    )
    left = generate_with_oom_split(
        model,
        tokenizer,
        generation,
        device,
        args,
        questions[:midpoint],
        stats,
        process_index,
    )
    right = generate_with_oom_split(
        model,
        tokenizer,
        generation,
        device,
        args,
        questions[midpoint:],
        stats,
        process_index,
    )
    return left + right


def main() -> None:
    args = parse_args()
    if args.num_samples < 1:
        raise ValueError("--num-samples must be at least 1")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    if args.use_model_defaults:
        raise ValueError(
            "--use-model-defaults is incompatible with the historical llama_uspto50k path"
        )

    torch.manual_seed(42)
    torch.set_num_threads(CPU_THREADS)

    accelerator = Accelerator()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        local_files_only=True,
        padding_side="left",
    )

    model_kwargs = {
        "local_files_only": True,
        "dtype": DTYPES[args.dtype],
        "use_safetensors": True,
    }
    if args.attn_implementation != "auto":
        model_kwargs["attn_implementation"] = args.attn_implementation
    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    model.to(accelerator.device).eval()
    generation = build_generation(tokenizer, args)

    dataset = load_dataset("json", data_files=args.dataset, split="train")
    missing = REQUIRED_COLUMNS.difference(dataset.column_names)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    dataset = dataset.add_column("__source_index", list(range(len(dataset))))
    source_total_records = len(dataset)
    if args.task_type != "all":
        dataset = dataset.filter(
            lambda value: value == args.task_type,
            input_columns=["Task type"],
        )
    total_records = len(dataset)
    local_dataset = dataset.shard(
        num_shards=accelerator.num_processes,
        index=accelerator.process_index,
    )

    oom_stats = {
        "outer_batches": 0,
        "oom_split_events": 0,
        "oom_batch_sizes": {},
        "successful_batch_sizes": {},
    }

    rank_path = output_dir / f"predictions_rank{accelerator.process_index:02d}.jsonl"
    with rank_path.open("w", encoding="utf-8") as handle:
        for start in tqdm(
            range(0, len(local_dataset), args.batch_size),
            desc=f"rank {accelerator.process_index} inference",
            disable=not accelerator.is_local_main_process,
        ):
            batch = local_dataset[start : start + args.batch_size]
            questions = list(batch["instruction"])
            oom_stats["outer_batches"] += 1
            decoded = generate_with_oom_split(
                model,
                tokenizer,
                generation,
                accelerator.device,
                args,
                questions,
                oom_stats,
                accelerator.process_index,
            )
            for index, (source_index, question, gold, task_type) in enumerate(
                zip(
                    batch["__source_index"],
                    questions,
                    batch["output"],
                    batch["Task type"],
                )
            ):
                predictions = decoded[
                    index * args.num_samples : (index + 1) * args.num_samples
                ]
                record = {
                    "source_index": source_index,
                    "Task type": task_type,
                    "question": question,
                    "gold_answer": gold,
                    "predicted_answer": predictions,
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    stats_path = output_dir / f"oom_stats_rank{accelerator.process_index:02d}.json"
    with stats_path.open("w", encoding="utf-8") as handle:
        json.dump(oom_stats, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        oom_stats_by_rank = {}
        total_oom_split_events = 0
        aggregate_oom_batch_sizes: dict[str, int] = {}
        aggregate_successful_batch_sizes: dict[str, int] = {}
        for rank in range(accelerator.num_processes):
            rank_stats_path = output_dir / f"oom_stats_rank{rank:02d}.json"
            rank_stats = json.loads(rank_stats_path.read_text(encoding="utf-8"))
            oom_stats_by_rank[str(rank)] = rank_stats
            total_oom_split_events += int(rank_stats["oom_split_events"])
            for key, value in rank_stats["oom_batch_sizes"].items():
                aggregate_oom_batch_sizes[key] = (
                    aggregate_oom_batch_sizes.get(key, 0) + int(value)
                )
            for key, value in rank_stats["successful_batch_sizes"].items():
                aggregate_successful_batch_sizes[key] = (
                    aggregate_successful_batch_sizes.get(key, 0) + int(value)
                )

        run_config = {
            "model": str(Path(args.model).resolve()),
            "dataset": str(Path(args.dataset).resolve()),
            "runtime": collect_runtime_info(accelerator.device),
            "source_total_records": source_total_records,
            "total_records": total_records,
            "task_type": args.task_type,
            "num_processes": accelerator.num_processes,
            "num_samples": args.num_samples,
            "batch_size_per_process": args.batch_size,
            "batch_strategy": "adaptive_oom_split" if args.oom_split else "fixed",
            "oom_split_enabled": args.oom_split,
            "oom_split_events": total_oom_split_events,
            "oom_batch_sizes": aggregate_oom_batch_sizes,
            "successful_batch_sizes": aggregate_successful_batch_sizes,
            "oom_stats_by_rank": oom_stats_by_rank,
            "max_new_tokens": args.max_new_tokens,
            "dtype": args.dtype,
            "add_special_tokens": args.add_special_tokens,
            "attn_implementation": args.attn_implementation,
            "use_model_defaults": False,
            "decode_until_eos": args.decode_until_eos,
            "seed": 42,
            "cpu_threads": CPU_THREADS,
            "generation": generation.to_dict(),
            "generate_kwargs": {
                "use_model_defaults": False,
                "do_sample": False,
                "num_beams": args.num_samples,
                "num_return_sequences": args.num_samples,
                "return_dict_in_generate": True,
                "output_scores": False,
            },
        }
        with (output_dir / "run_config.json").open("w", encoding="utf-8") as handle:
            json.dump(run_config, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        print(f"Inference complete: {output_dir}")


if __name__ == "__main__":
    main()

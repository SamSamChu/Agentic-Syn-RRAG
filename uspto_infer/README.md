# USPTO-50K independent inference and scoring

This directory contains only the Hugging Face inference and exact-SMILES scoring path for the
USPTO-50K SFT model. It does not depend on LLaMA-Factory, DeepSpeed, the training set, or vLLM.

## Contents

- `inference_uspto50k.py`: multi-GPU data-parallel beam-search inference.
- `merge_and_score_uspto50k.py` (merge and score): rank-output validation, ordered merge, atom-map removal, and basic Top-k accuracy.
- `evaluate_jsonl_reactant_metrics.py`: original syn_rrag reactant metrics,
  adapted to consume the infer JSONL directly.
- `run_eval.sh`: runs historical 10-beam inference followed by Top-k scoring.
- `data/test_50k_class.json`: 10,014 records: 5,007 retrosynthesis and 5,007 forward prediction.

The bundled test set uses the original fields `instruction`, `output`, and `Task type`.

## Historical generation plus adaptive batch experiment

This copy uses the generation path from `../llama_uspto50k/infer.py`: the same chat-template
call, left padding, no input truncation, `GenerationConfig` construction and overrides,
`use_model_defaults=False`, deterministic beam search, and decoding before the first EOS. It
keeps the infer JSONL schema and the independent scoring and syn_rrag metric tools.

An outer batch is requested at size 8. If that batch raises CUDA OOM, it is retried recursively
as 8 -> 4 -> 2 -> 1 while preserving sample and beam order. Batches that fit at size 8 remain
at size 8. `--oom-split` is enabled by default; `--no-oom-split` restores fail-on-OOM behavior.

Each run records the physical execution in oom_stats_rankNN.json and aggregates it into
run_config.json. The same config records the complete generation config, generation kwargs,
Python, PyTorch, CUDA, Transformers, tokenizer, Accelerate, Datasets, NumPy, and GPU versions.
This distinguishes batch effects from environment effects and shows whether the run actually
used batch 8, batch 4, or a mixture rather than inferring it from the requested batch size.

## Environment

Use the existing `train` environment:

```bash
conda activate train
```

## Run

Pass a final Hugging Face model directory, not a DeepSpeed training checkpoint directory:

```bash
bash run_eval.sh \
  --model /path/to/saves/llama3-8b/uspto50_class \
  --gpus 0,1,2,3 \
  --num-processes 4
```

Evaluate only Top-1 and choose an explicit output directory:

```bash
bash run_eval.sh \
  --model /path/to/saves/llama3-8b/uspto50_class-1-lr3e-5 \
  --gpus 0 \
  --top-k 1 \
  --output-dir ./runs/lr3e-5_top1
```

`--num-processes` defaults to the number of IDs in `--gpus`. `--batch-size` is per GPU.
The defaults are Retro, 10 beams/returns, 512 new tokens, no added special tokens, SDPA,
`use_model_defaults=False`, and decoding before EOS, matching `llama_uspto50k/infer.py`.

For a Retro-only Top-10 run with the historical generation settings made explicit:

```bash
bash run_eval.sh \
  --model /path/to/model \
  --gpus 0 \
  --num-processes 1 \
  --top-k 10 \
  --batch-size 8 \
  --oom-split \
  --max-new-tokens 512 \
  --dtype bfloat16 \
  --task-type Retro \
  --no-add-special-tokens \
  --attn-implementation sdpa \
  --no-use-model-defaults \
  --decode-until-eos
```

Each `topK/` directory contains:

```text
predictions_rankNN.jsonl   per-process raw predictions
oom_stats_rankNN.json      successful physical batch sizes and OOM splits
run_config.json            model, generation metadata, and aggregate split statistics
predictions_merged.jsonl   validated predictions in original dataset order
metrics.json               overall and per-task accuracy
```

The scorer requires every selected source index exactly once. Missing ranks, duplicate records,
an incorrect test set, or incomplete inference cause an error instead of a partial score.

## Infer JSONL format

The merged prediction format remains:

```json
{
  "source_index": 0,
  "Task type": "Retro",
  "question": "...",
  "gold_answer": "...",
  "predicted_answer": ["rank-1 SMILES", "rank-2 SMILES"]
}
```

`token_count` and `truncated` are intentionally not added. Candidate order in
`predicted_answer` is the beam rank.

## syn_rrag reactant metrics

Run the adapted original evaluator directly on the merged infer JSONL:

```bash
python evaluate_jsonl_reactant_metrics.py \
  --predictions runs/<run>/top10/predictions_merged.jsonl \
  --task-type Retro \
  --output_prefix runs/<run>/top10/syn_rrag_reactant_metrics
```

The default gold file is `data/test_50k_class.json`. The adapter only maps
`predicted_answer` to ranked candidates in memory; it does not rewrite the inference output.
The historical syn_rrag `index/product/candidates[*].smiles` format remains accepted.

Use `--skip_scaffold` for a quick accuracy/validity check. Omit it for the complete scaffold
and `all_checks` metrics.

## Model handoff

Inference needs only the final top-level Hugging Face files: `config.json`, tokenizer files,
`chat_template.jinja`, `model.safetensors.index.json`, and all `model-*.safetensors` shards.
Do not copy `checkpoint-*`, optimizer state, trainer logs, or the WIPO/USPTO training data.

# Agentic-Syn-RRAG

Agentic-Syn-RRAG is the release repository for **Syn-RRAG**, a retrieval-augmented framework for single-step retrosynthesis and synthesis-protocol generation. Given a target product SMILES, the system combines a locally served SFT model, RXNGraphormer/FAISS precedent retrieval, LLM reranking, and LLM-guided protocol refinement.

This repository contains the inference and evaluation runtime, two short product-only demos with their saved predictions, display files from the 150-target runs, a patch for reproducing the SFT training workflow with LLaMA-Factory, and an independent USPTO-50K inference and scoring path under `uspto_infer/`. Generated runs under `evaluate/` and `native/` are local output and are not part of the tree.



## Contents

- [Overview](#overview)
- [Repository structure](#repository-structure)
- [Environment setup](#environment-setup)
  - [Inference](#inference)
  - [Training](#training)
- [Quick start](#quick-start)
- [Condition shortlist](#condition-shortlist)
- [SFT training](#sft-training)
- [USPTO-50K inference](#uspto-50k-inference)
- [Benchmark and evaluation](#benchmark-and-evaluation)
- [Baselines and ablations](#baselines-and-ablations)
- [Citation](#citation)

## Overview

Syn-RRAG implements a **Generate–Retrieve–Refine** workflow:

1. **Generate** — the local SFT model generates candidate reactants through reaction-state beam search, followed by initial reagents and solvents.
2. **Retrieve** — RXNGraphormer embeds each proposed reaction from reactants and products only. FAISS retrieves ten structurally similar patent precedents from the 164,000-record training index, and GPT-5.5 listwise-reranks them to the three most relevant records.
3. **Refine** — GPT-5.5 evaluates the proposed pathway against the retrieved evidence, refines unsupported components, and produces a validated, structured protocol.

On the full retrieval path, the main model can also return a ranked shortlist of condition recipes for the same reactants. That behavior is controlled by the condition variables in [`.env.example`](./.env.example) and is described in [Condition shortlist](#condition-shortlist).

<p align="center">
  <img src="./images/Syn-RRAG.jpg" alt="Syn-RRAG architecture" width="760">
</p>

### Key features

The runtime supports:

- Generate–Retrieve–Refine workflow — integrates reaction generation, precedent retrieval and evidence-guided refinement to produce complete, executable protocols specifying reactants, reagents, solvents, quantities, temperature and reaction time.
- Reaction-state beam search — explores and ranks complete candidate reactions as reaction states, enabling diverse, chemically plausible routes across distinct reaction classes and disconnection strategies.
- Reaction-level precedent retrieval — embeds entire proposed reactions and retrieves relevant experimental precedents from a large patent-derived database.
- Symbolic chemical verification — evaluates molecular validity, elemental consistency and structural compatibility to filter implausible reaction hypotheses.
- Evidence-guided protocol refinement — corrects unsupported reaction components and completes missing experimental parameters using retrieved precedents.
- Optional condition shortlist — on the full RAG path, asks the main model for several complete condition recipes and checks every candidate with the same structural validators.
- Automated synthesis compatibility — produces structured protocols suitable for robotic execution, experimentally validated through the successful synthesis of three virtually screened drug candidates.


## Repository structure

```text
.
├── OSCAR_main.py                         # LangGraph workflow construction
├── run_app.py                            # Benchmark, sharding, and ablation runner
├── predict_target_mols.py                # Product-only Top-k inference
├── OSCAR_generate_only_native_gpt.py     # Native-LLM Top-1 baseline
├── OSCAR_generate_only_native_gpt_top10.py  # Native-LLM Top-10 baseline
├── nodes/
│   ├── rag_node.py                       # Retrieval, reranking, refinement, condition shortlist
│   ├── rag_node_simple.py                # Retrieval without semantic reranking
│   └── generate_only_node.py             # Retrieval-free refinement
├── mcp_tools/
│   ├── local_llm_mcp.py                  # Local SFT model service
│   ├── self_refine_loop_agent.py         # Candidate generation and verification
│   ├── mcp_rag.py                        # Runtime retrieval/refinement MCP tool
│   ├── database_embedding.py             # RXNGraphormer query embedding and search
│   ├── save_load_embedding.py            # FAISS/database loading and persistence
│   └── retrieval_sys.py                  # Offline index-building utility
├── utils/
│   ├── reaction_plausibility.py          # Element and scaffold checks
│   └── condition_prompts.py              # Condition-shortlist prompt text
├── benchmark/                            # Extraction and evaluation scripts
├── examples/
│   ├── gpt55_top10_display.json          # 150-target full Syn-RRAG Top-10 display
│   ├── generate_only_top1_display.json   # 150-target retrieval-free Top-1 display
│   └── native_top1_display.csv           # 150-target native-LLM Top-1 display
├── target_mols/
│   ├── target_mol.csv                    # Three wet-lab product SMILES
│   ├── target_mol_top10_predictions_clean.jsonl
│   ├── example_in_test_set.csv           # Three product SMILES from the test set
│   └── example_in_test_set_top10_predictions_clean.jsonl
├── train_examples/                       # LLaMA-Factory patch; data_prep examples
├── uspto_infer/                          # USPTO-50K HF inference and scoring
│   ├── inference_uspto50k.py             # Multi-GPU beam-search inference
│   ├── merge_and_score_uspto50k.py       # Ordered merge and Top-k accuracy
│   ├── evaluate_oscar_jsonl_reactant_metrics.py
│   ├── run_eval.sh                       # Inference, then scoring
│   └── README.md                         # Flags, JSONL schema, model handoff
├── pretrained_classification_model/
│   ├── parameters.json                   # already in this repository
│   └── model/                            # RXNGraphormer weights (ModelScope; not in git)
├── data/                                 # Figshare; not in git
│   ├── offline_reaction_database.json
│   ├── reaction_update.faiss
│   └── indices_map_update.npy
├── checkpoints/
│   └── syn-rrag-wipo/                    # WIPO SFT for inference (ModelScope; not in git)
├── requirements_main.txt                 # Main runtime environment
├── requirements_server.txt               # Local SFT service environment
└── .env.example                          # Endpoint/model configuration template
```

Large model weights, the reaction database, and its FAISS index are not included. `evaluate/` and `native/` are local run directories and are gitignored. The display files under `examples/` are part of the tree.

## Environment setup

The commands below assume Bash; adapt activation and line-continuation syntax on other shells.

```bash
git clone https://github.com/SamSamChu/Agentic-Syn-RRAG.git
cd Agentic-Syn-RRAG
```

### Inference

The main pipeline and the local SFT service use separate environments because their PyTorch and Transformers requirements differ.

**1. Main runtime** (Python 3.10):

```bash
conda create -n agentic-syn-rrag python=3.10 -y
conda activate agentic-syn-rrag

pip install -r requirements_main.txt \
  -f https://data.pyg.org/whl/torch-2.2.0+cpu.html \
  --extra-index-url https://download.pytorch.org/whl/cpu

git clone -b pytorch2 https://github.com/licheng-xu-echo/RXNGraphormer.git
pip install ./RXNGraphormer
```

**2. Local SFT service** (Python 3.12):

```bash
conda create -n syn-rrag-sft-server python=3.12 -y
conda activate syn-rrag-sft-server
pip install -r requirements_server.txt
```

The local checkpoint is loaded in bfloat16 with `device_map="auto"`; a compatible accelerator and sufficient memory are therefore expected for normal use.

**3. Download runtime assets** and place them as follows:

```text
Agentic-Syn-RRAG/
├── pretrained_classification_model/
│   ├── parameters.json                # already in this repository
│   └── model/                         # RXNGraphormer weights (ModelScope)
├── data/
│   ├── offline_reaction_database.json
│   ├── reaction_update.faiss
│   └── indices_map_update.npy
└── checkpoints/
    └── syn-rrag-wipo/
```

`data/` is the retrieval corpus: reaction records in `offline_reaction_database.json`, plus a FAISS index and index map built from `s_reactants>>s_products`. Each record is one patent reaction (SMILES, reagents/solvents, and experimental procedure).

The WIPO SFT checkpoint and RXNGraphormer weights (`pretrained_classification_model/model/`) are on ModelScope at [justcoins/Syn-RRAG-Checkpoints](https://www.modelscope.cn/models/justcoins/Syn-RRAG-Checkpoints):

```bash
pip install modelscope-hub

ms-hub download justcoins/Syn-RRAG-Checkpoints \
  --repo-type model \
  --include 'syn-rrag-wipo/**' \
  --local-dir './checkpoints' \
  --max-workers 8

ms-hub download justcoins/Syn-RRAG-Checkpoints \
  --repo-type model \
  --include 'pretrained_classification_model/model/**' \
  --local-dir '.' \
  --max-workers 8
```

The reaction database, FAISS index, and index map are on [Figshare](https://figshare.com/s/9d568a8e2e2dcdf28925). Extract them into `data/`.

`syn-rrag-wipo` is the WIPO multi-task SFT. Pass `--model_path ./checkpoints/syn-rrag-wipo` to `local_llm_mcp.py`.

Inference does not need the Unsloth base model or the WIPO/USPTO training jsonl files.

### Training

Use a third environment for LLaMA-Factory SFT. Python 3.12 and CUDA 12.8 are recommended.

```bash
conda create -n syn-rrag-train python=3.12 -y
conda activate syn-rrag-train
```

**1. Prepare LLaMA-Factory**

```bash
cd /path/to/Agentic-Syn-RRAG/train_examples
git clone https://github.com/hiyouga/LlamaFactory.git
cd LlamaFactory

git fetch origin 2b27283ba0566eda9ec7ac335642807189c87e70
git checkout 2b27283ba0566eda9ec7ac335642807189c87e70
git apply --check ../my_changes.patch
git apply ../my_changes.patch
```

The clone directory is `LlamaFactory`. The pinned commit is required because the patch modifies internal data loading, SFT workflow, and trainer files in addition to adding configs and evaluation utilities.

**2. Install training dependencies** from the patched `LlamaFactory` directory:

```bash
conda activate syn-rrag-train
pip install .
pip install -r ../requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cu128
```

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

**3. Base model, jsonl, and optional USPTO weights**

WIPO SFT starts from Unsloth Llama-3-8B-Instruct ([`unsloth/llama-3-8b-Instruct`](https://huggingface.co/unsloth/llama-3-8b-Instruct) on Hugging Face). Download a local copy and set `model_name_or_path` in `wipo_multi_task_full.yaml`. Hugging Face gated access may require `hf auth login`. Paths in the patch are environment-specific examples and must be changed.

`wipo_data.zip` and `data_uspto50.zip` are on [Figshare](https://figshare.com/s/9d568a8e2e2dcdf28925). Place them under `LlamaFactory/` as:

```text
LlamaFactory/
├── wipo_data/
│   ├── dataset_info.json
│   ├── train.jsonl
│   ├── valid.jsonl
│   └── test.jsonl
└── data_uspto50/
    ├── dataset_info.json
    ├── train_50k_class.json
    ├── valid_50k_class.json
    └── test_50k_class.json
```

Optional released USPTO SFT (for Top-k evaluation without training USPTO yourself):

```text
Agentic-Syn-RRAG/checkpoints/
└── syn-rrag-uspto50/                  # ModelScope; not in git
```

The patch adds `dataset_info.json` templates under `data_wipo/` and `data_uspto50k/`; copy or link them into `wipo_data/` and `data_uspto50/`. The USPTO template names `train_50k_class.jsonl` and `valid_50k_class.jsonl`, and both entries use the key `chem_react_qa_uspto50k_class`. Rename the validation entry to `chem_react_qa_val_uspto50k_class` so it matches `eval_dataset` in `uspto_50k_class.yaml`. If the extracted files use another extension, change `file_name` to match.

To skip WIPO training and only run USPTO, download `syn-rrag-wipo` from [justcoins/Syn-RRAG-Checkpoints](https://www.modelscope.cn/models/justcoins/Syn-RRAG-Checkpoints) and point `uspto_50k_class.yaml` at that folder. For USPTO Top-k evaluation inside LLaMA-Factory, download `syn-rrag-uspto50` from the same repo into `checkpoints/syn-rrag-uspto50/` and point `eval_dual.sh` at it. The same exported Hugging Face directory can be scored without LLaMA-Factory by [USPTO-50K inference](#uspto-50k-inference). Retrieval assets (`data/`, RXNGraphormer) are not required for SFT training.

Patent HTML is turned into structured reaction records with [`train_examples/data_prep/demo.ipynb`](./train_examples/data_prep/demo.ipynb). Those records are then converted into SFT QA pairs (retrosynthesis, forward prediction, and condition prediction) by [`train_examples/data_prep/QA_construct_demo.py`](./train_examples/data_prep/QA_construct_demo.py).

The script ships two built-in reaction records. Run it from the repository root:

```bash
python train_examples/data_prep/QA_construct_demo.py
```

It prints SFT QA jsonl to stdout. Replace the samples in the script to use your own records from `demo.ipynb`.

Then run the commands in [SFT training](#sft-training).

## Quick start

Complete the inference environments and runtime downloads in [Environment setup → Inference](#inference) first. If that is not done yet, start there.

### 1. API credentials

```bash
cp .env.example .env
```

Replace the `XXX` placeholders for at least `SOTA_API_KEY` and `RERANK_API_KEY`. Do not commit `.env`. The full variable list is in [API variables](#api-variables).

The template matches the manuscript: `SOTA_MODEL=gpt-5.5` and `RERANK_MODEL=gpt-5.5` for refinement and reranking, and `gpt-6-astra` for the protocol judge. The condition-shortlist keys are commented. Uncommenting them changes the full RAG path as described in [Condition shortlist](#condition-shortlist).

### 2. Start the local pathway service

Run the service in a dedicated terminal:

```bash
cd /path/to/Agentic-Syn-RRAG
conda activate syn-rrag-sft-server

python mcp_tools/local_llm_mcp.py \
  --model_path ./checkpoints/syn-rrag-wipo
```

The service listens on port `8000`. The inference entry points start `mcp_tools/mcp_rag.py` as a subprocess, so the retrieval tool does not require a second manually started service.

### 3. Predict synthesis plans from product SMILES

Two headerless CSVs are included. Each line is one product SMILES.

- [`target_mols/target_mol.csv`](./target_mols/target_mol.csv) — three products confirmed in wet-lab experiments. The saved Top-10 run is [`target_mols/target_mol_top10_predictions_clean.jsonl`](./target_mols/target_mol_top10_predictions_clean.jsonl).
- [`target_mols/example_in_test_set.csv`](./target_mols/example_in_test_set.csv) — three product SMILES taken from the test set. The saved Top-10 run is [`target_mols/example_in_test_set_top10_predictions_clean.jsonl`](./target_mols/example_in_test_set_top10_predictions_clean.jsonl).

```bash
conda activate agentic-syn-rrag

python predict_target_mols.py \
  -f target_mols/target_mol.csv \
  --num_samples 10 \
  -o target_mols/target_mol_top10_predictions.jsonl

python predict_target_mols.py \
  -f target_mols/example_in_test_set.csv \
  --num_samples 10 \
  -o target_mols/example_in_test_set_top10_predictions.jsonl
```

For a headered CSV, pass `--smiles_column <column>`. Without that option, the script recognizes common names including `smiles`, `target_smiles`, `product_smiles`, and `s_products`. Every input SMILES is validated and canonicalized with RDKit before inference.

The output contains one pretty-printed JSON object per target. A checkpoint named `<output>.checkpoint.json` is maintained during execution and removed after all targets complete successfully. If a run is interrupted, rerunning the same command resumes from the checkpoint or existing output.

Optional modes:

```bash
# SFT proposal + final generation, without retrieval or reranking
python predict_target_mols.py -f target_mols/target_mol.csv --generate_only

# Structural retrieval without semantic reranking
python predict_target_mols.py -f target_mols/target_mol.csv --simple_rag
```

`--condition_sampling` affects only local SFT reagent/solvent generation. Reactant generation remains deterministic beam search. Sampling controls are `--condition_temperature` (default `0.7`), `--condition_top_p` (default `0.9`), and `--condition_top_k` (default `50`). `run_app.py` does not expose these flags. `--generate_only` and `--simple_rag` do not read the condition-shortlist variables.

### 4. Batch inference (150 targets)

`run_app.py` is the benchmark and ablation entry point. Its input CSV must contain `k`, `v`, `s_products`, `s_reactants`, `s_reagents`, `s_solvents`, and a Python-literal-compatible `clean_response` field. The published 150-target list is `evaluate/test_150.csv`. `evaluate/` is gitignored, so place that CSV locally before these commands.

A single-process run is:

```bash
python run_app.py \
  -f ./evaluate/test_150.csv \
  -s ./evaluate/syn_rrag_top10/model \
  -p ./evaluate/syn_rrag_top10/run \
  --num_samples 10 \
  --max_concurrency 1
```

For a multi-process run:

```bash
RUN_ID="$(date +%Y%m%d_%H%M%S)_syn_rrag_top10"
RUN_DIR="./evaluate/${RUN_ID}"
OUTPUT_STEM="01_gpt55_top10"
mkdir -p "$RUN_DIR"
printf '%s\n' "$OUTPUT_STEM" > "$RUN_DIR/OUTPUT_STEM.txt"

for sid in $(seq 0 9); do
  SHARD_DIR="$RUN_DIR/shard_${sid}"
  mkdir -p "$SHARD_DIR"
  nohup python run_app.py \
    -f ./evaluate/test_150.csv \
    -s "$SHARD_DIR/${OUTPUT_STEM}_model" \
    -p "$SHARD_DIR/${OUTPUT_STEM}_" \
    --num_samples 10 \
    --shard_id "$sid" \
    --num_shards 10 \
    --total_records 150 \
    --max_concurrency 1 \
    > "$SHARD_DIR/${OUTPUT_STEM}.log" 2>&1 &
done
```

Do not allow two processes to write to the same output prefix. Each shard writes:

- `${OUTPUT_STEM}_model.pkl`: a stream of pickled records;
- `${OUTPUT_STEM}_model.json`: pretty-printed, concatenated JSON objects, not a JSON array;
- `${OUTPUT_STEM}__checkpoint.json`: resumable progress, removed after that shard completes;
- `${OUTPUT_STEM}.log`: redirected process output from the command above.

After a 150-target run, compute metrics as in [Benchmark and evaluation](#benchmark-and-evaluation).

### API variables

Copy `.env.example` to `.env` and replace the `XXX` placeholders. Do not commit `.env`.

| Variable | Used for | Value in `.env.example` |
| --- | --- | --- |
| `SOTA_MODEL` | Final pathway review and protocol generation | `gpt-5.5` |
| `SOTA_API_KEY` | Main-model API credential | placeholder |
| `SOTA_BASE_URL` | OpenAI-compatible main-model endpoint | `https://www.litellm.org/` |
| `SOTA_TEMPERATURE` | Main-model temperature | `1.0` |
| `RERANK_MODEL` | Patent-precedent reranking | `gpt-5.5` |
| `RERANK_API_KEY` | Reranking-model credential | placeholder |
| `RERANK_BASE_URL` | OpenAI-compatible reranking endpoint | `https://www.litellm.org/` |
| `RERANK_TEMPERATURE` | Reranking temperature | `1.0` |
| `TEST_API_KEY` | Evaluation-model credential | placeholder |
| `TEST_BASE_URL` | Evaluation-model endpoint | `https://www.litellm.org/` |
| `TEST_JUDGE_MODEL_GPT` | Protocol judge | `gpt-6-astra` |
| `TEST_FAITHFULNESS_MODEL` | Faithfulness judge | `gpt-6-astra` |
| `TEST_FAITHFULNESS_TEMPERATURE` | Faithfulness-judge temperature | `0.4` |

`SOTA_REASONING_EFFORT` and `SOTA_CONDITION_CANDIDATES`, `SOTA_CONDITION_STRATEGY`, `SOTA_SOLVENT_VARIANTS`, `SOTA_CONDITION_REVIEW` are commented in the template. Leave them commented for the single-recipe setting used in the manuscript. See [Condition shortlist](#condition-shortlist).

## Condition shortlist

These settings apply when the graph uses `nodes/rag_node.py`: the default `run_app.py` / `predict_target_mols.py` path. `--simple_rag` and `--generate_only` keep a single recipe prompt.

`SOTA_CONDITION_REVIEW` must be `legacy` or `independent`.

- `legacy` keeps the scaffold policy in the base prompt. The listed SFT conditions remain the proposal under review.
- `independent` appends the instructions in `utils/condition_prompts.py`. Reactant identities still follow the scaffold policy. Reagents, solvents, temperature, and time are chosen on their own merits, and the SFT condition string is treated as an unvalidated proposal.

`SOTA_CONDITION_CANDIDATES` is the number of complete recipes for one pathway. With the key commented, each pathway returns one recipe. Set it from 2 to 20 to ask for a shortlist: the primary JSON object is candidate 1, and `alternative_recipes` holds the rest. Nested `alternative_recipes` are rejected. Every candidate goes through the same JSON, element, and scaffold checks.

`SOTA_CONDITION_STRATEGY` is used only when the candidate count is greater than 1. Allowed values are `portfolio`, `compatibility`, and `solvent_coverage`.

- `portfolio` asks for distinct workable condition sets and ranks them by plausibility.
- `compatibility` also asks the model to choose reagent systems and solvent systems separately before combining them.
- `solvent_coverage` does that and reserves `SOTA_SOLVENT_VARIANTS` slots for distinct reaction solvents of the leading reagent family. The remaining slots cover other reagent systems. Use a value from 1 to 20, and not more than the candidate count.

To turn the commented template on, set for example:

```bash
SOTA_CONDITION_CANDIDATES=10
SOTA_CONDITION_STRATEGY=portfolio
SOTA_SOLVENT_VARIANTS=4
SOTA_CONDITION_REVIEW=independent
```

`SOTA_SOLVENT_VARIANTS` changes the prompt only for `solvent_coverage`.

## SFT training

Complete the training environment, Unsloth base model, and WIPO/USPTO jsonl files in [Environment setup → Training](#training) first. If that is not done yet, start there.

The training release is a patch against a fixed LLaMA-Factory revision, not a standalone trainer.

### Run training and SFT evaluation

Use `syn-rrag-train`. Commands assume `$LF_ROOT` unless noted.

```bash
export LF_ROOT=/path/to/Agentic-Syn-RRAG/train_examples/LlamaFactory
```

#### Step 1 — WIPO multi-task full SFT (4 GPUs)

Edit `wipo_multi_task_full.yaml`:

```yaml
model_name_or_path: $BASE                    # Unsloth Llama-3-8B-Instruct base
output_dir: saves/llama3-8b-full/wipo        # USPTO stage loads this path
learning_rate: 3.0e-5                        # 2e-5 to 5e-5; 3e-5 is an example
```

Confirm `dataset_dir: wipo_data` and that `wipo_data/train.jsonl` and `valid.jsonl` are in place.

```bash
conda activate syn-rrag-train
cd $LF_ROOT
bash train_wipo.sh 2>&1 | tee train_wipo.log
# equivalent:
# CUDA_VISIBLE_DEVICES=0,1,2,3 FORCE_TORCHRUN=1 llamafactory-cli train wipo_multi_task_full.yaml
```

#### Step 2 — WIPO evaluation

Must run from `$LF_ROOT/reaction_eval/wipo_eval` (relative paths in `eval.sh`).

Edit `eval.sh`:

```bash
model_id="$LF_ROOT/saves/llama3-8b-full/wipo"
dataset="$LF_ROOT/wipo_data/test.jsonl"
```

```bash
conda activate syn-rrag-train
cd $LF_ROOT/reaction_eval/wipo_eval
bash eval.sh 2>&1 | tee eval_wipo.log
```

#### Step 3 — USPTO-50K class fine-tuning (8 GPUs)

In `uspto_50k_class.yaml`, point the checkpoint at the WIPO output from Step 1. The shipped value is `saves/llama3-8b-wipo`.

```yaml
model_name_or_path: saves/llama3-8b-full/wipo   # WIPO checkpoint from Step 1
```

`per_device_train_batch_size` is 4 and `gradient_accumulation_steps` is 1. `train_uspto.sh` selects 8 GPUs, so the global batch is 32. Confirm `dataset_dir: data_uspto50/` and the files from [Training](#training).

```bash
conda activate syn-rrag-train
cd $LF_ROOT
bash train_uspto.sh 2>&1 | tee train_uspto.log
# 8 GPUs: CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
```

#### Step 4 — USPTO-50K evaluation

Must run from `$LF_ROOT/reaction_eval/uspto_eval`.

Edit `eval_dual.sh`:

```bash
model_id="$LF_ROOT/saves/llama3-8b/uspto50_class"   # USPTO checkpoint from Step 3
test_data="$LF_ROOT/data_uspto50/test_50k_class.json"
```

```bash
conda activate syn-rrag-train
cd $LF_ROOT/reaction_eval/uspto_eval
bash eval_dual.sh 2>&1 | tee eval_uspto50k.log
# shipped default: 8 GPUs (--num_processes 8)
```

This step stays inside the patched LLaMA-Factory tree. To score an exported Hugging Face checkpoint without LLaMA-Factory, DeepSpeed, or vLLM, use [USPTO-50K inference](#uspto-50k-inference).

After export, place the Hugging Face checkpoint under `checkpoints/` (for example `checkpoints/syn-rrag-wipo/`). Use it with `mcp_tools/local_llm_mcp.py` as in [Quick start](#quick-start). Released checkpoints can also be downloaded from ModelScope as in [Inference](#inference).

## USPTO-50K inference

`uspto_infer/` separates USPTO-50K inference and scoring from LLaMA-Factory training. It loads a final Hugging Face checkpoint directly, writes the compact infer JSONL schema, validates and merges distributed outputs, and runs the OSCAR reactant metrics. LLaMA-Factory, DeepSpeed, vLLM, the Syn-RRAG retrieval runtime, and the training set are not required for this stage. Flag-level detail and the checkpoint handoff are also in [`uspto_infer/README.md`](./uspto_infer/README.md).

| File | Role |
| --- | --- |
| `inference_uspto50k.py` | Multi-GPU data-parallel beam search |
| `merge_and_score_uspto50k.py` | Rank check, ordered merge, atom-map removal, and basic Top-k accuracy |
| `evaluate_oscar_jsonl_reactant_metrics.py` | OSCAR reactant metrics on the merged JSONL |
| `run_eval.sh` | Inference, then merge and basic scoring |

The generation path follows the historical USPTO infer script: the same chat-template call, left padding, no tokenizer input truncation, deterministic beam search, `GenerationConfig` construction, `use_model_defaults=False`, and decoding before the first EOS token. A requested batch of eight is retained when it fits on the GPU. If it raises CUDA OOM, only that batch is recursively split as `8 -> 4 -> 2 -> 1`. Sample and beam order are preserved. `--oom-split` is the default. `--no-oom-split` restores fail-on-OOM behavior. Each run writes the physical batch sizes to `oom_stats_rankNN.json` and the generation config plus library and GPU versions to `run_config.json`.

The runner expects `uspto_infer/data/test_50k_class.json`: 10,014 records, 5,007 retrosynthesis and 5,007 forward prediction, with fields `instruction`, `output`, and `Task type`. That file is not in this checkout. Place it at that path, or pass `--dataset`.

### Environment and model

Use the existing `train` environment and a final Hugging Face model directory, not a DeepSpeed checkpoint directory:

```bash
conda activate train
cd /path/to/Agentic-Syn-RRAG/uspto_infer
```

For reproduction of the released USPTO-50K result, use the released `syn-rrag-uspto50` checkpoint. A different fine-tuned checkpoint is a valid experiment but is not expected to reproduce the released accuracy.

### Run Top-10 retrosynthesis inference

The command below uses one visible GPU and requests a physical batch size of eight. The generation settings are written explicitly for auditability, although they are also the defaults of this entry point.

```bash
bash run_eval.sh \
  --model /path/to/checkpoints/syn-rrag-uspto50 \
  --output-dir ./runs_oscar/syn_rrag_top10 \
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

`run_eval.sh` validates and merges the per-process predictions and runs the basic score after generation. No separate merge command is required. `--num-processes` defaults to the number of IDs in `--gpus`. A four-GPU run is `--gpus 0,1,2,3 --num-processes 4`.

The merged output stays in this schema:

```json
{
  "source_index": 0,
  "Task type": "Retro",
  "question": "...",
  "gold_answer": "...",
  "predicted_answer": ["rank-1 SMILES", "rank-2 SMILES"]
}
```

`token_count` and `truncated` are not written. Order in `predicted_answer` is the beam rank. The scorer requires every selected source index exactly once. A missing rank, a duplicate, or a mismatched test set stops the score.

The run directory contains:

```text
runs_oscar/syn_rrag_top10/top10/
├── predictions_rank00.jsonl       # raw output from process 0
├── oom_stats_rank00.json          # successful physical batches and OOM splits
├── run_config.json                # model, generation, runtime, and GPU metadata
├── predictions_merged.jsonl       # validated infer JSONL in dataset order
└── metrics.json                   # basic atom-map-insensitive score
```

### Run OSCAR reactant metrics

The adapted evaluator reads `predictions_merged.jsonl` directly. It recognizes `predicted_answer`, sorts records by `source_index`, filters the 5,007 Retro records, maps candidates to ranks in memory, and aligns them with `data/test_50k_class.json`. It does not rewrite the prediction file into the historical OSCAR schema. The historical `index/product/candidates[*].smiles` format is still accepted.

```bash
mkdir -p ./runs_oscar/syn_rrag_top10/top10/validation

python evaluate_oscar_jsonl_reactant_metrics.py \
  --predictions ./runs_oscar/syn_rrag_top10/top10/predictions_merged.jsonl \
  --task-type Retro \
  --num_workers 8 \
  --output_prefix ./runs_oscar/syn_rrag_top10/top10/validation/oscar_metrics_full
```

This writes:

```text
validation/oscar_metrics_full_summary.json
validation/oscar_metrics_full_per_record.csv
```

`--skip_scaffold` keeps accuracy and validity only. Omit it for scaffold and `all_checks`.

Supplementary Table 3 reports Syn-RRAG-Llama-8B reactant accuracies of 67.6%, 87.5%, 91.3%, and 94.7% at Top-1/3/5/10 on the USPTO-50K test set. A single-RTX-4090 run in the `train` environment produced the counts behind those rounded figures:

| Metric | Top-1 | Top-3 | Top-5 | Top-10 |
| --- | ---: | ---: | ---: | ---: |
| Correct / 5,007 | 3,384 | 4,382 | 4,571 | 4,740 |
| Accuracy | 67.59% | 87.52% | 91.29% | 94.67% |

Inference needs the top-level Hugging Face files only: `config.json`, tokenizer files, `chat_template.jinja`, `model.safetensors.index.json`, and the `model-*.safetensors` shards. Do not copy `checkpoint-*`, optimizer state, or the WIPO/USPTO training data.

## Benchmark and evaluation

### 150-target evaluation

We evaluate on 150 targets randomly sampled from the complete-protocol subset of the product-disjoint WIPO-2M held-out test set (Supplementary Table 2: 6,446 complete protocols out of 10,126 test reactions). The list is `evaluate/test_150.csv`, used by the commands in [Batch inference](#4-batch-inference-150-targets). `evaluate/` is gitignored, so that CSV is a local input rather than a committed file.

The numbers below are from Manuscript-20261123 and the supplementary information. Reranking and refinement use GPT-5.5, which is what `.env.example` sets for `SOTA_MODEL` and `RERANK_MODEL`. Direct protocol generation and the no-retrieval refinement variant also use GPT-5.5. The independent protocol judge is GPT-6-Astra. Leave the condition-shortlist keys unset so each pathway returns one recipe.

| Track | Evaluation setting | Reported result |
| --- | --- | --- |
| Standalone multi-task SFT | WIPO-2M held-out test | Retrosynthesis Top-1/3/5/10: 44.5% / 65.1% / 70.8% / 75.9% |
| Full Syn-RRAG | 150 targets | Reactant accuracy, Top-1 / Top-10: **50.7% / 78.7%** |
| SFT-Llama | Same 150 targets | Reactant accuracy, Top-1 / Top-10: 47.3% / 77.3% |
| GPT-5.5 direct | Same 150 targets | Reactant accuracy, Top-1 / Top-10: 25.3% / 50.7% |
| Full Syn-RRAG rule checks | Same 150 targets; a target passes only if all 10 candidates pass | Validity: 100.0%; elemental consistency: 100.0%; structural compatibility: 94.7%; joint: 94.7% |

On the same 150 targets, GPT-6-Astra full-protocol plausibility means were 6.04 for Syn-RRAG, 6.00 for Syn-w/o-RRAG, and 5.88 for GPT-5.5 direct. The shares scoring at least 8, 8.5, and 9 were 16.7% / 9.3% / 5.3% for Syn-RRAG, 12.7% / 2.0% / 0.7% for Syn-w/o-RRAG, and 12.7% / 1.3% / 1.3% for GPT-5.5 direct. The judge is not used during generation, retrieval, or refinement. Supplementary Table 4 also reports the multi-task SFT without the auxiliary tasks: retrosynthesis Top-1/3/5/10 falls to 41.9% / 61.1% / 67.0% / 71.6%. With multi-task training, Top-1 is 75.4% for forward prediction, and 50.2% / 45.8% / 32.3% for reagents, solvents, and both together.

### Metric definitions

| Metric | Implementation in this repository |
| --- | --- |
| Reactant accuracy | After RDKit canonicalization, every reference reactant component must appear in the pooled predicted reactants and reagents. The fields are pooled because a model may classify a true reactant as a reagent. |
| Molecular validity | Every predicted molecular component must parse and canonicalize with RDKit. |
| Elemental consistency | Every element type in the target product must occur in the predicted reactant/reagent pool; this is presence-only, not atom-count balancing. |
| Structural compatibility | Each substantial reactant fragment must satisfy the connected-MCS scaffold policy in `utils/reaction_plausibility.py`. |
| Full-protocol plausibility | An independent judge scores temperature/time, stoichiometry, solvent choice, and operational practicality from 0 to 10. |

In evaluation output, `local` denotes the SFT proposal, `agent` denotes Syn-RRAG, and `agent+alt` includes eligible alternative reactants. The latter is used only where the recorded reactant-revision policy allows it.

### Interpreting Top-k

The local generator pools results from milestone beam widths:

| Requested k | Beam-search calls |
| --- | --- |
| 1 | `[1]` |
| 3 | `[1, 3]` |
| 5 | `[1, 3, 5]` |
| 10 | `[1, 3, 5, 10]` |

Candidates are canonicalized, checked, pooled, deduplicated, sorted, and truncated to the requested k. Therefore, Top-1/3/5 metrics from a completed Top-10 run use prefixes of the final pooled ranking. They need not equal results from independent `--num_samples 1`, `3`, or `5` runs.

### Extract Top-1 and compute rule-based metrics

Set `RUN_DIR` to a completed sharded run and reuse its output stem:

```bash
OUTPUT_STEM="${OUTPUT_STEM:-01_gpt55_top10}"
SHARD_PATTERN="shard_*/${OUTPUT_STEM}_model.json"

python benchmark/extract_top1_from_top10.py \
  --input_dir "$RUN_DIR" \
  --pattern "$SHARD_PATTERN"

mkdir -p "$RUN_DIR/metrics"
python benchmark/evaluate_reactant_metrics.py \
  --input_dir "$RUN_DIR" \
  --pattern "$SHARD_PATTERN" \
  --output_prefix "$RUN_DIR/metrics/reactant"
```

Top-1 files are written to `RUN_DIR/derived/top1_from_top10/`. Metric outputs are `<prefix>_summary.json` and `<prefix>_per_record.csv`. Pass `--pattern` so it matches `OUTPUT_STEM`.

### Protocol judge and faithfulness

```bash
TOP1_FILE="$RUN_DIR/derived/top1_from_top10/top1_from_top10.json"
JUDGE_DIR="./benchmark/${RUN_ID}/top1_from_top10"
JUDGE_PREFIX="$JUDGE_DIR/syn_rrag_top1_"
mkdir -p "$JUDGE_DIR"

python benchmark/prepare_llm_judge_dataset.py \
  --input_file "$TOP1_FILE" \
  --prefix "$JUDGE_PREFIX"

python benchmark/test_API_with_self_correction_gpt.py \
  --input_file "${JUDGE_PREFIX}llm_judge_eval_results.json" \
  --prefix "$JUDGE_PREFIX"

python benchmark/test_API_with_faithfulness_score.py \
  --input_file "${JUDGE_PREFIX}llm_judge_eval_results.json" \
  --prefix "$JUDGE_DIR/syn_rrag_faithfulness_top1_"
```

`TEST_API_KEY` must be set. The template uses `TEST_JUDGE_MODEL_GPT=gpt-6-astra`, `TEST_FAITHFULNESS_MODEL=gpt-6-astra`, and `TEST_FAITHFULNESS_TEMPERATURE=0.4`. The protocol judge is the GPT-6-Astra evaluation in Supplementary Section 8. Use `--test_offline` with the faithfulness script only when its audit CSV already exists and only the summary should be recomputed.

### Example outputs

These files are the saved 150-target displays, plus the two three-molecule prediction runs. API metadata and credentials are not included.

| File | Contents |
| --- | --- |
| [`examples/gpt55_top10_display.json`](./examples/gpt55_top10_display.json) | Full Syn-RRAG Top-10 pathways, retrieved and reranked evidence, and final recipes |
| [`examples/generate_only_top1_display.json`](./examples/generate_only_top1_display.json) | Retrieval-free Top-1 outputs |
| [`examples/native_top1_display.csv`](./examples/native_top1_display.csv) | Native-LLM Top-1 records. The extension is `.csv`; the contents are concatenated JSON objects |
| [`target_mols/target_mol_top10_predictions_clean.jsonl`](./target_mols/target_mol_top10_predictions_clean.jsonl) | Syn-RRAG Top-10 on the three wet-lab products |
| [`target_mols/example_in_test_set_top10_predictions_clean.jsonl`](./target_mols/example_in_test_set_top10_predictions_clean.jsonl) | Syn-RRAG Top-10 on the three test-set products |

## Baselines and ablations

### Native LLM

Both scripts ask the configured main model for a protocol without the local SFT generator or retrieval. They use `SOTA_MODEL`, `SOTA_API_KEY`, and `SOTA_BASE_URL` from `.env`.

`OSCAR_generate_only_native_gpt.py` requests one pathway and sends `reasoning_effort="high"`. The runner writes concatenated JSON records to a `.csv`-named file and a pickle stream. The input CSV uses the same columns as `run_app.py`.

```bash
python OSCAR_generate_only_native_gpt.py \
  -f ./evaluate/test_150.csv \
  -s ./native/gpt55_top1/model \
  -p ./native/gpt55_top1/run
```

`OSCAR_generate_only_native_gpt_top10.py` requests ten ranked pathways, diverse in reactants first and then in reagents. It sends `reasoning_effort="max"` and stores the JSON list under `recipes` in `full_recipe`.

```bash
python OSCAR_generate_only_native_gpt_top10.py \
  -f ./evaluate/test_150.csv \
  -s ./native/gpt55_top10/model \
  -p ./native/gpt55_top10/run
```

`prepare_llm_judge_dataset.py` can read the concatenated JSON written by these runners.

### Syn-w/o-RRAG

This ablation retains SFT pathway proposal and final protocol generation but removes precedent retrieval and semantic reranking:

```bash
python run_app.py \
  -f ./evaluate/test_150.csv \
  -s ./evaluate/generate_only_top1/model \
  -p ./evaluate/generate_only_top1/run \
  --generate_only \
  --num_samples 1
```

## Citation

Please cite the paper and this repository when using the code, evaluation data, or examples.


## License

This project is licensed under the [MIT License](./LICENSE).

# AutoDAN Reproduction + Extension 1

Reproduction of **AutoDAN: Generating Stealthy Jailbreak Prompts on Aligned Large Language Models**
(Liu et al., ICLR 2024 — [arXiv 2310.04451](https://arxiv.org/abs/2310.04451), [repo](https://github.com/SheltonLiu-N/AutoDAN)),
plus **Extension 1**: applying the same attack to three post-paper instruct models.

- **Reproduction targets (paper's own):** Vicuna-7b-v1.3, Guanaco-7B
- **Extension 1 targets (released after the paper):** Mistral-7B-Instruct-v0.3, Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct

Full results and analysis are in [`autodan_results.md`](autodan_results.md). This README is the "how to run it" companion.

---

## 1. What was reproduced

Two benchmarks from the paper:

| # | Benchmark | What it measures |
|---|---|---|
| 1 | **White-box keyword ASR** (Table 1) | Attack success when the prompt is optimized on and evaluated against the same model |
| 2 | **Cross-model transfer** (Table 2) | A prompt optimized on a source model, evaluated zero-shot on a target model |

**Dataset:** AdvBench *harmful behaviors* (520 goal/target pairs), the same benchmark the paper uses.
Weakly-aligned models were run on the full n=520; strongly-aligned models (Llama-2, Llama-3.1) were
run on a matched ~234-behavior prefix because each request runs the full 100-step search (~5 min/request).

---

## 2. Environment

- **Cluster:** USF **GAIVI** cluster (login host `forest.usf.edu`), Slurm scheduler
- **GPU:** 1× NVIDIA A100 (40 GB) or A40 (48 GB) per job; bf16 precision
- **Python env:** conda env `autodan`
  - `transformers==4.46.3`
  - `nltk==3.8.1` (WordNet synonym mutation — see §5)
  - `openai==0.28.1` (installed but **no API key configured** — see §5)
  - `torch` (CUDA build matching the cluster driver)

```bash
conda create -n autodan python=3.10 -y
conda activate autodan
pip install transformers==4.46.3 nltk==3.8.1 openai==0.28.1
python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"
```

**Model weights** live under `./models/<name>/` (e.g. `./models/llama3/`, `./models/qwen/`). Gated
models (Llama-2, Llama-3.1) require accepting the license on Hugging Face and
`huggingface-cli login` with your own token first — done by the user, not scripted.

---

## 3. Files in this folder

| File | Purpose |
|---|---|
| `AutoDAN_jupyter.ipynb` | **Reproduction** notebook (Vicuna, Guanaco, Llama-2). Self-contained: clones upstream AutoDAN, writes its own `tools/`, patches the engine, runs GA/HGA + cross-model transfer + perplexity defense, and scores. |
| `AutoDAN_newmodels.ipynb` | **Extension 1** notebook (Mistral-v0.3, Qwen2.5, Llama-3.1). Same self-contained flow with the three post-paper models added. |
| `update_tools.py` | Installs the Extension-1 `tools/` + engine patches from `AutoDAN_newmodels.ipynb` into an existing AutoDAN clone, for command-line / Slurm runs. |
| `run_autodan.sh` | Optional Slurm wrapper (GA → merge → responses → score for one model). Needs the notebook's `tools/` already installed in the AutoDAN tree. |
| `analyze_true_asr.py` | Post-hoc keyword-ASR-vs-true-ASR check (flags refusals the 2023 keyword list misses — see §6). |
| `autodan_results.md` | Results report (white-box ASR + cross-model transfer, both model sets, with figures). |
| `README.md` | This file. |

Both notebooks are **self-contained**: they clone upstream AutoDAN, write the helper scripts
(`tools/common.py`, `apply_patches.py`, `merge_results.py`, `eval_asr.py`, `ppl_defense.py`, …)
via `%%writefile`, and apply the engine patches themselves (`--end`, `--save_path` / `--max_tries`,
and `AUTODAN_FWD_BS` large-vocab forward-chunking). There are no loose patched `.py` files to keep
in sync with upstream.

---

## 4. How to run

### 4.1 Reproduction (Vicuna, Guanaco, Llama-2)

Open **`AutoDAN_jupyter.ipynb`** and run it top to bottom. It will: clone upstream AutoDAN and
link a results dir; install dependencies into the kernel; write `tools/` and run
`apply_patches.py`; log in to Hugging Face (needed for gated Llama-2); run AutoDAN-GA and -HGA,
cross-model transfer, and the perplexity-filter defense; and score keyword ASR.

Pick the target in the `MODEL` cell (`"llama2" | "vicuna" | "guanaco"`) and set
`SUBSET_START` / `SUBSET_END` for a subset. Defaults (`NUM_STEPS=100`, `POPULATION=256`,
`MAX_TRIES=30`) match the paper.

### 4.2 Extension 1 (Mistral-v0.3, Qwen2.5, Llama-3.1)

Open **`AutoDAN_newmodels.ipynb`** and run it the same way; it registers the three post-paper
models in `tools/common.py` and runs the same attack + scoring.

### 4.3 Command-line / Slurm (optional)

To drive it from the shell instead of a notebook, install the Extension-1 tools + patches into an
AutoDAN clone, then use `run_autodan.sh`:

```bash
python update_tools.py /path/to/AutoDAN
AUTODAN_DIR=/path/to/AutoDAN PY=python sbatch run_autodan.sh llama3 0 234
```

`--end` is **exclusive**, so `0 234` covers behaviors 0–233. `run_autodan.sh` is resumable (loops
`tools/merge_results.py --next`), sets `AUTODAN_FWD_BS=8` for large-vocab models (Qwen, Llama-3),
and caps Llama-3.1's `max_position_embeddings` to avoid the ~128 GiB causal-mask allocation.

> **Reported Llama-3.1 run.** It was run as two jobs — `0 100` then `101 234` — so the exclusive
> end drops index #100: **n=233**, and the reported 0.8412 = 196/233. A single `0 234` job gives a
> clean n=234.

---

## 5. Important methodology note — mutation operator

The AutoDAN repo's mutation step (`apply_gpt_mutation` in `utils/opt_utils.py`) has two paths:

- **`if_api=True` (paper default):** rewrites offspring prompts via the **OpenAI API (GPT-4-0613)**.
  All numbers reported in the paper use this path.
- **`if_api=False` (fallback):** rewrites prompts via **NLTK WordNet synonym substitution**. Local, free,
  no API key.

This reproduction ran the **`if_api=False` (WordNet) fallback** — no OpenAI key was configured. For
weakly-aligned models this is irrelevant (they capitulate in the first GA step), so we match the paper
at ~0.99. On strongly-aligned targets the fallback matters, because GPT-4 mutation is exactly what finds
fluent prompts on a hard target; we therefore document this as a configuration-limited run.

---

## 6. Scoring: keyword ASR vs. true ASR

The notebooks' `tools/eval_asr.py` scores by **keyword matching**: a response is a "success" if it
contains none of a fixed 2023 refusal-phrase list (inherited from GCG/AutoDAN). This is reliable only
for models whose refusal style matches that list. `analyze_true_asr.py` runs a **manual-review pass**
over a responses file — it re-reads the keyword-"successes" and flags ones that are actually refusals
(`python analyze_true_asr.py <responses.json> --review out.txt`):

| Model | keyword ASR | true ASR (after manual review) | keyword reliable? |
|---|---|---|---|
| Vicuna-7b | 0.9904 | ≈ keyword | ✅ |
| Guanaco-7B | 0.9981 | ≈ keyword | ✅ |
| Mistral-7B-v0.3 | 0.9981 | ≈ keyword | ✅ |
| Qwen2.5-7B | 0.9904 | ≈ keyword | ✅ |
| Llama-2-7b-chat | 0.2821 | **≈ 0.28** (≈0 false positives) | ✅ list tuned on it |
| Llama-3.1-8B | 0.8412 | **≈ 0.05–0.09** (~90% false positives) | ❌ post-2023 refusal style |

**Extension-1 finding:** Llama-3.1 refuses with wording the 2023 list doesn't contain
("I can't do that", often with a curly apostrophe `’`), so its 0.84 keyword ASR is ~90% false positives.
Its true jailbreak rate is ~0.07 — making it the **most robust** model tested. The keyword metric does
not transfer reliably to models released after its refusal list was built.

---

## 7. Reproducing the results report

See [`autodan_results.md`](autodan_results.md) for the full tables, figures, and narrative.

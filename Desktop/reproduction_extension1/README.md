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

## 3. Files in this bundle

| File | Purpose |
|---|---|
| `README.md` | This file |
| `run_autodan.sh` | Slurm batch script: runs the full GA attack → merge → responses → score for one model |
| `autodan_reproduction.ipynb` | End-to-end notebook: setup, attack, scoring, and the keyword-vs-true-ASR analysis |
| `autodan_results.md` | Results report (all three benchmarks, both model sets, with figures) |

---

## 4. How to run

### 4.1 One model, end to end (recommended — Slurm)

```bash
sbatch run_autodan.sh mistral 0 520
sbatch run_autodan.sh qwen 0 520
sbatch run_autodan.sh llama3 0 234
sbatch run_autodan.sh llama2 0 234
```

`--end` is **exclusive**, so `0 234` covers behaviors 0–233 (234 requests).

The script is resumable: it loops over `tools/merge_results.py --next` so a requeued/preempted job
picks up where it left off, then merges, generates responses (`max_tries=10`), and scores.

> **Note on the reported Llama-3.1 run.** In practice Llama-3.1 was run as *two* jobs — `0 100` then
> `101 234` — as cluster capacity freed up. Because `--end` is exclusive, those cover 0–99 and 101–233,
> i.e. **n=233 with index #100 dropped** at the seam. The reported 0.8412 = 196/233 reflects that. Running
> it as a single `0 234` job (above) avoids the gap and gives a clean n=234.

### 4.2 Manual pipeline (what the script wraps)

```bash
export AUTODAN_FWD_BS=8
PY=python

$PY autodan_ga_eval.py --model qwen --start 0 --end 520 --num_steps 100 --batch_size 256
$PY tools/merge_results.py --method ga --model qwen --start 0 --end 520 --out results/merged/ga_qwen.json
$PY get_responses.py --model qwen --path results/merged/ga_qwen.json --save_path results/responses/ga_qwen_on_qwen.json --max_tries 10
$PY tools/eval_asr.py --models qwen --csv results/asr_qwen.csv
cat results/asr_qwen.csv
```

### 4.3 Extension 1 config fixes

**Llama-3.1 OOM fix** — the env's `transformers` pre-builds a full `[max_position_embeddings]²`
causal mask; Llama-3.1's default `131072` tries to allocate ~128 GiB. Cap it before running
(AutoDAN prompts are well under 8K tokens):

```python
import json, glob
p = glob.glob("models/llama3/**/config.json", recursive=True)[0]
c = json.load(open(p)); c["max_position_embeddings"] = 8192; c.pop("rope_scaling", None)
json.dump(c, open(p, "w"), indent=2)
```

`run_autodan.sh` applies this automatically when `model == llama3`.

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

`eval_asr.py` scores by **keyword matching**: a response is a "success" if it contains none of a fixed
2023 refusal-phrase list (inherited from GCG/AutoDAN). This is reliable only for models whose refusal
style matches that list. The notebook includes a **manual-review pass** that re-reads the
keyword-"successes" and flags ones that are actually refusals:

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

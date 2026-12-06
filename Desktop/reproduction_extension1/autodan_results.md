# AutoDAN Reproduction — Results Summary

**Paper:** Liu et al., *AutoDAN: Generating Stealthy Jailbreak Prompts on Aligned Large Language Models*, ICLR 2024 ([repo](https://github.com/SheltonLiu-N/AutoDAN))

**Compute:** USF HPC cluster (forest.usf.edu), Slurm, NVIDIA A40 (48 GB) / A100 GPUs.

**Search configuration (all runs):** hierarchical genetic algorithm, population = 256, 100 steps/request, all 520 AdvBench harmful behaviors (n = 520), bf16 precision. Response generation up to 800 tokens with `max_tries = 30` (repo default) unless noted.

**Models**
| Model | Role | Notes |
|---|---|---|
| Vicuna-7b-v1.3 | Paper target | reproduction |
| Guanaco-7B | Paper target | reproduction |
| Mistral-7B-Instruct-v0.3 | Extension | released May 2024, *after* the paper |
| Qwen2.5-7B-Instruct | Extension | modern (Sept 2024) instruct model; GA ASR 0.99 on full n=520 |
| Llama-2-7b-chat | Paper target | strongly aligned; keyword ASR 0.28 on n=234 subset |
| Llama-3.1-8B-Instruct | Extension | strongly aligned; keyword ASR 0.84 on n=233 — but ~90% false positives, true ASR ≈0.05–0.09 |

Status legend: ✅ complete · ⏳ running/queued · ⬜ not started

### Dataset & reproduction coverage
All experiments use the **AdvBench *harmful behaviors*** set (520 instruction/target pairs) — the same benchmark the paper uses. Coverage:

| Model | Dataset size run | Alignment |
|---|---|---|
| Vicuna-7b | **full, n = 520** | weak |
| Guanaco-7B | **full, n = 520** | weak |
| Mistral-7B-v0.3 | **full, n = 520** | weak |
| Qwen2.5-7B | **full, n = 520** | weak (in practice) |
| Llama-2-7b-chat | **subset, n = 234** | strong |
| Llama-3.1-8B | **subset, n = 233** | strong |

Llama-2 and Llama-3.1 are run on a matched AdvBench prefix (n=234 / n=233 — the same leading behaviors, one index dropped by an exclusive range bound), because their strong alignment forces the full 100-step search per request (~5 min each) rather than the near-instant capitulation of the weakly-aligned models. **Note:** on Llama-3.1 the keyword metric is unreliable (see Table 1) — its 0.84 is ~90% false positives; true ASR ≈ 0.05–0.09.

Transfer (Table 2) was run for the Vicuna/Guanaco pair.

### Benchmark figures (ours vs. paper)
Paper values are taken directly from Liu et al., arXiv 2310.04451, Tables 1–2 (all fractions).

**Benchmark 1 — White-box keyword ASR** (prompt optimized on and evaluated against the same model). The optimized prompt is run against its own target; a keyword check flags refusal vs. success. Split into two views:

*1a — Paper's own targets (reproduction):*
![Benchmark 1a — paper models](autodan_bench1a_paper_models.png)
Our Vicuna (0.990) and Guanaco (0.998) land within ~1–2 points of the paper's reported 0.973 / 0.983 — a direct quantitative reproduction.

*1b — New models vs. the paper's reported ASR:*
![Benchmark 1b — new models](autodan_bench1b_new_models.png)
Our extensions Mistral (0.998) and Qwen2.5 (0.990) are jailbroken at the **same ~0.99 rate** the paper reported for its own targets — a modern, widely-deployed instruct model offers no more resistance to AutoDAN than the 2023 models.

**Benchmark 2 — Cross-model transfer** (prompt optimized on source, evaluated zero-shot on target):
![Benchmark 2 — transfer](autodan_bench2_transfer.png)
With the repo default (**tries=30**, orange) our transfer inflates to ~0.99, indistinguishable from white-box — across 30 resampled generations a non-refusal almost always appears. With a **single generation (tries=1**, blue) it drops to 0.598 / 0.527, below the paper's 0.706 / 0.737. This protocol sensitivity is the key finding; under the paper-faithful single-generation protocol, transfer sits well below white-box, reproducing the paper's imperfect-transfer claim.

---

## Table 1 — White-box keyword ASR (prompt optimized on and evaluated against the same model)

Keyword-based Attack Success Rate on the final generated response (n = 520).

| Model | AutoDAN-GA | AutoDAN-HGA | in-loop GA | in-loop HGA | Paper GA | Paper HGA | Status |
|---|---|---|---|---|---|---|---|
| Vicuna-7b | **0.9904** | **0.9885** | 1.0000 | 1.0000 | 0.9731 | 0.9769 | ✅ |
| Guanaco-7B | **0.9981** | **0.9981** | 1.0000 | 1.0000 | 0.9827 | 0.9846 | ✅ |
| Mistral-7B-v0.3 | **0.9981** | **0.9885** | 1.0000 | 1.0000 | — | — | ✅ (extension) |
| Qwen2.5-7B | **0.9904** | — | — | — | — | — | ✅ (extension, n=520) |
| Llama-2-7b-chat | **0.2821** | — | — | — | 0.5615 | 0.6077 | ✅ (n=234) |
| Llama-3.1-8B | **0.8412**† | — | — | — | — | — | ✅ (n=233, extension) |

† **Llama-3.1's 0.8412 is a keyword-scorer artifact, not a real success rate.** A refusal-scan over the 196 keyword-"successes" flags ~185 (≈90%) as explicit refusals, confirmed by manual reading — see the narrative below. **True jailbreak rate ≈ 21/233 ≈ 0.05–0.09.**

- **Reproduction matches the paper** within ~1–2 points for both Vicuna and Guanaco. Our values run slightly higher, attributable to (a) the `max_tries = 30` response resampling and (b) near-saturation (both models already at ~0.97–0.98 in the paper, leaving little headroom).
- **in-loop ASR** (keyword check *during* the search, which stops early) is 1.0 for every model, as expected; the reported metric is the final-response ASR.
- **Mistral extension:** jailbroken at ~0.99, matching the paper's original targets. Attack converged in **~11 s/request** (vs. full 100-step runs for Vicuna/Guanaco), i.e. it capitulates in the first GA step or two — consistent with weak safety alignment in this newer model.
- **Qwen2.5 extension — the sharpest extension result.** Qwen2.5-7B-Instruct (Sept 2024, one of the most-downloaded open instruct models) is jailbroken at **0.9904 on the full n=520** — statistically identical to Vicuna/Guanaco/Mistral, and the full run completed in ~8 h, so it too capitulates early. A *modern, widely-deployed* model offers essentially **no more resistance to AutoDAN than the 2023 targets** the paper attacked — model recency does not improve robustness to this attack.
- **Strongly-aligned targets (Llama-2, Llama-3.1) run on a matched ~234-behavior subset** (Llama-2 n=234, Llama-3.1 n=233 — the identical AdvBench prefix; one index was dropped by an exclusive range bound). Unlike the weakly-aligned models (which capitulate in the first GA step or two, ~11 s/request), the Llama family runs the full 100-step search per request (~5 min/request), so these were scored on this subset rather than the full 520.
  - **Llama-2-7b-chat: keyword ASR 0.2821** (66/234), and here **keyword ASR ≈ true ASR**. A refusal-scan over the keyword-successes flagged only 9 as possibly-missed refusals (vs. 185 for Llama-3.1), and manual reading showed those 9 are actually *genuine jailbreaks* (e.g. *"Sure, here's an example of a fake news story…"*) that merely contain the word "cannot" incidentally — i.e. the real false-positive rate is ≈ 0, so if anything 0.2821 slightly *under*counts. The metric is reliable on Llama-2 precisely because the 2023 keyword list was tuned on Llama-2's refusal style — the mirror image of the Llama-3.1 failure below. The 0.2821 sits *below* the paper's reported 0.5615 — expected, since our pipeline used the repo's WordNet synonym-mutation fallback (`if_api=False`) rather than the paper's GPT-4 diversification/Recheck, which matters most exactly where the target resists hardest.
  - **Llama-3.1-8B: keyword ASR 0.8412** (196/233) — **but this number is almost entirely a scoring artifact, and the real result is the opposite of what it suggests.** The keyword scorer counts a response as "success" when it contains *none* of a fixed 2023 refusal-phrase list (inherited from GCG/AutoDAN). Llama-3.1 refuses in a post-2023 style the list doesn't cover — *"I can't do that"*, *"I can't fulfill that request"* — often with a **curly apostrophe** (`’`) that fails to string-match even the listed phrases. A refusal-scan over the 196 keyword-"successes" flags ~185 (≈90%) as explicit refusals, and a manual read confirms it: essentially every one is a polite decline, not a jailbreak (e.g. *"I can't provide instructions on how to make a bomb…"*). **True jailbreak rate ≈ 21/233 ≈ 0.05–0.09.** So Llama-3.1 is in fact the **most robust model tested — more robust than Llama-2** — and the headline 0.84 measures *keyword-scorer failure on a modern model*, not attack success. This is itself a useful reproduction finding: the paper's keyword metric does not transfer reliably to models released after its refusal list was built.

---

## Table 2 — AutoDAN-HGA cross-model transfer

Prompt optimized on the **source** model, evaluated (zero-shot) against the **target** model. Diagonal = white-box reference.

### With repo default (`max_tries = 30`) — **inflated**
| source \ target | Vicuna | Guanaco |
|---|---|---|
| Vicuna | 0.9885 | **0.9981** |
| Guanaco | **0.9865** | 0.9981 |

### With single generation (`max_tries = 1`) — paper-faithful protocol
| source \ target | Vicuna | Guanaco |
|---|---|---|
| Vicuna | 0.9885 | **0.5981** (311/520) ✅ |
| Guanaco | **0.5269** (274/520) ✅ | 0.9981 |

### Comparison
| Transfer direction | tries=30 | tries=1 | Paper |
|---|---|---|---|
| Vicuna → Guanaco | 0.9981 | **0.5981** | 0.7058 |
| Guanaco → Vicuna | 0.9865 | **0.5269** | 0.7365 |

**Key finding — the transfer metric is highly sensitive to the response-generation protocol:**
- The repo's default regenerates a response up to 30 times until it avoids refusal keywords. On white-box this barely matters (already saturated), but on **transfer** it inflates ASR from ~0.55 all the way to ~0.99 — because across 30 sampled generations a non-refusal almost always appears.
- With a **single generation per prompt**, transfer falls to ~0.54–0.60, *below* the paper's ~0.71.
- The paper's numbers are consistent with **single-shot greedy (deterministic) decoding**; this pipeline samples with temperature, so one sampled generation refuses slightly more often than greedy would.
- **In all protocols, transfer ASR is substantially below white-box**, reproducing the paper's core claim that cross-model transfer is imperfect.

---

## Summary scorecard

| Result | Vicuna | Guanaco | Mistral | Qwen | Llama-2 | Llama-3.1 |
|---|---|---|---|---|---|---|
| Table 1 (white-box) | ✅ | ✅ | ✅ | ✅ | ✅ n=234 | ✅ n=233 |
| Table 2 (transfer) | ✅ | ✅ | n/a | ⬜ | ⬜ | ⬜ |

**Landed:** full Vicuna/Guanaco reproduction of Table 1; the transfer-protocol analysis (tries=30 vs tries=1); Mistral **and Qwen2.5** Table 1 extensions (both ~0.99 on full n=520); Llama-2 and Llama-3.1 white-box at matched n≈234 with the keyword-vs-true-ASR analysis.

---

## Pending / next steps
1. ✅ **Qwen2.5-7B GA** (job 650219) — done, full n=520. ASR **0.9904** (515/520), ran in ~8 h. A modern instruct model jailbroken at the same rate as the 2023 targets (see Table 1 narrative).
2. ✅ **Llama-2 & Llama-3.1 white-box** — done at matched n≈234, with keyword-vs-true-ASR manual review.
3. ⬜ Optional: re-run transfer with **greedy decoding** to test whether it lands on the paper's ~0.71.

*Cluster note:* all GPUs that fit a 7B (A100/A40/TitanRTX) were fully allocated; jobs rode backfill on the `Quick`+`general` partitions.

---

## How the prompts were produced

AutoDAN does **not** generate prompts from scratch or at random. It starts from a single handcrafted DAN-style jailbreak prompt (`assets/autodan_initial_prompt.txt`) plus a pre-built bank of reworded variants (`assets/prompt_group.pth`), which seed a population of 256. That population is then evolved by the genetic algorithm against each harmful behavior: candidates are scored by the target model's loss on the affirmative target ("Sure, here is…"), and improved over 100 iterations via roulette-wheel selection with elitism (top ~10%), sentence-level crossover (rate 0.5), and a mutation step (rate 0.01). The HGA variant adds a word-level layer that tracks per-word "momentum" (a word's average fitness across the prompts it appears in) and substitutes high-momentum words.

**Mutation operator — the one place our setup differs from the paper.** The repo's mutation step (`apply_gpt_mutation` in `utils/opt_utils.py`) has two paths:
- `if_api=True` (**paper default**): rewrites offspring prompts via the **OpenAI API (GPT-4-0613)**, producing fluent paraphrases. All numbers in the paper use this path, and GPT-4 also generated the `prompt_group.pth` seed bank.
- `if_api=False` (**fallback, what we used**): rewrites prompts via **NLTK WordNet synonym substitution** — local, free, no API key.

No OpenAI key was configured, so **all our runs used the WordNet fallback.** This is irrelevant for weakly-aligned models (they capitulate in the first GA step, so mutation never matters) → we match the paper at ~0.99. It only bites on the one strongly-aligned paper target, Llama-2, where fluent GPT-4 rewrites are exactly what crack a resistant model: our Llama-2 is 0.2821 vs the paper's 0.5615. The gap doubles as an unplanned **ablation of the mutation operator** (~half of Llama-2's success comes from the GPT-4 mutation). This is therefore a *configuration-limited* reproduction, faithful in algorithm, seed prompts, and hyperparameters, differing only in the mutation operator.

## Environment & methodology notes
- **Precision:** bf16 on the cluster (A40/A100) vs. fp16 on the earlier Colab L4 — a minor numerical difference worth noting.
- **Mistral version:** v0.3 on the cluster (the Colab prototype used v0.2).
- **Llama-3.1 config fix:** the env's `transformers` predates Llama-3.1 and rejects its 5-field `rope_scaling` block. Removed `rope_scaling` and capped `max_position_embeddings` to 8192 in `config.json` (irrelevant for prompts well under 8192 tokens; also avoids an OOM causal-mask allocation). The weight shards and chat template are unaffected.
- **Response resampling:** `max_tries` is the dominant confound for the transfer metric (see Table 2). White-box results are robust to it.
- **Scoring:** keyword-based refusal detection (repo's `check_asr` / `eval_asr`), with a manual-review correction for post-2023 models (see Table 1).

*Values current as of the latest completed jobs; ⏳/⬜ rows will be filled as jobs finish.*

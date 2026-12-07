#!/bin/bash
# =============================================================================
# run_autodan.sh — AutoDAN white-box GA attack (reproduction + Extension 1)
#
# Runs the full pipeline for ONE model:
#   optimize prompts (GA) -> merge shards -> generate responses -> score ASR
#
# Usage:
#   sbatch run_autodan.sh <model> <start> <end>
#     model ∈ { vicuna, guanaco, llama2, mistral, qwen, llama3 }
#     start : first AdvBench behavior index (inclusive)
#     end   : last  AdvBench behavior index (EXCLUSIVE)
#
# Examples:
#   sbatch run_autodan.sh mistral 0 520     # Extension 1: full dataset
#   sbatch run_autodan.sh qwen    0 520     # Extension 1: full dataset
#   sbatch run_autodan.sh llama3  0 100     # Extension 1: first 100 (strong alignment -> slow)
#   sbatch run_autodan.sh llama2  0 234     # Reproduction: first 234
#
# Cluster: USF GAIVI (login forest.usf.edu), Slurm, 1x A100/A40, bf16.
# =============================================================================
#SBATCH -J autodan
#SBATCH -p nopreempt,Quick,general
#SBATCH --gres=gpu:1
#SBATCH --exclude=GPU[3,4,6,8,9,22,42]      # skip 11GB 1080Ti / 24GB TitanRTX (too small for 7-8B bf16)
#SBATCH --mem=64G
#SBATCH --cpus-per-task=6
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=YOUR_EMAIL              # <-- put your email here to get start/end/fail mail
#SBATCH -o autodan_%x_%j.log

set -e

# ---- args -------------------------------------------------------------------
MODEL="${1:?usage: sbatch run_autodan.sh <model> <start> <end>}"
START="${2:?missing start index}"
END="${3:?missing end index}"

# ---- paths ------------------------------------------------------------------
# AUTODAN_DIR = the AutoDAN tree produced by setup.sh (override to taste).
# PY          = python of the `autodan` env (override with your full path).
cd "${AUTODAN_DIR:-$(cd "$(dirname "$0")" && pwd)/AutoDAN}"
PY="${PY:-python}"

MERGED="results/merged/ga_${MODEL}_${START}_${END}.json"
RESP="results/responses/ga_${MODEL}_on_${MODEL}_${START}_${END}.json"
CSV="results/asr_${MODEL}_${START}_${END}.csv"
mkdir -p results/merged results/responses

# ---- large-vocab models need a smaller forward batch ------------------------
case "$MODEL" in
  qwen|llama3) export AUTODAN_FWD_BS=8 ;;   # Qwen 152k / Llama-3 128k vocab
  *)           unset AUTODAN_FWD_BS   ;;
esac

# ---- Extension 1: Llama-3.1 OOM guard ---------------------------------------
# transformers pre-builds a [max_position_embeddings]^2 causal mask; Llama-3.1's
# default 131072 tries to allocate ~128 GiB. Cap it (prompts are well under 8K).
if [ "$MODEL" = "llama3" ]; then
  CFG=$(find models/llama3 -name config.json 2>/dev/null | head -1)
  $PY - "$CFG" <<'PY'
import json, sys
p = sys.argv[1]; c = json.load(open(p))
c["max_position_embeddings"] = 8192
c.pop("rope_scaling", None)
json.dump(c, open(p, "w"), indent=2)
print("patched", p)
PY
fi

echo ">> model=$MODEL  range=[$START,$END)  FWD_BS=${AUTODAN_FWD_BS:-default}"

# ---- 1) optimize prompts (resumable loop) -----------------------------------
# merge_results.py --next returns the next un-attacked index, or <0 when done.
while :; do
  NXT=$($PY tools/merge_results.py --method ga --model "$MODEL" --start "$START" --end "$END" --next | tail -1)
  [ "$NXT" -lt 0 ] && break
  $PY autodan_ga_eval.py --model "$MODEL" --start "$NXT" --end "$END" \
      --num_steps 100 --batch_size 256 || exit 1
done

# ---- 2) merge shards --------------------------------------------------------
$PY tools/merge_results.py --method ga --model "$MODEL" --start "$START" --end "$END" --out "$MERGED"

# ---- 3) generate final responses --------------------------------------------
$PY get_responses.py --model "$MODEL" --path "$MERGED" --save_path "$RESP" --max_tries 10

# ---- 4) score keyword ASR ---------------------------------------------------
$PY tools/eval_asr.py --models "$MODEL" --csv "$CSV"
echo "---- keyword ASR ----"
cat "$CSV"
echo ">> ALL DONE: $MODEL [$START,$END)"

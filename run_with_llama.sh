#!/bin/bash
#SBATCH --job-name=flyfunc
#SBATCH --partition=ml
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Serve a local model with llama-server, then run one FlyFunc script against it.
# The script gets --base-url and --workers added; any other arguments are passed on.
# Submit from the repo root, e.g.:
#
#   mkdir -p logs
#   sbatch run_with_llama.sh split_claims.py
#   sbatch run_with_llama.sh split_claims.py --limit 20 --out data/claims_test.csv
#   sbatch run_with_llama.sh score.py --dataset maleCNS --predictions preds.csv --out-dir results/mine
#
# Model and server settings can be changed at submission, e.g.
#   GGUF=/path/to/other.gguf N_PARALLEL=4 sbatch run_with_llama.sh ...
# See docs/llama_server.md for building llama-server and choosing a model.

module load cuda/12.4
module load compilers/gcc/12.2.0
export LD_LIBRARY_PATH=/public/gcc/12_2_0/lib64:$LD_LIBRARY_PATH
source ~/miniconda3/etc/profile.d/conda.sh
conda activate llm

GGUF="${GGUF:-/cephfs2/yyin/huggingface/hub/qwen3_30b_gguf/Qwen_Qwen3-30B-A3B-Instruct-2507-Q8_0.gguf}"
LLAMA_BIN="${LLAMA_BIN:-$HOME/llama.cpp/build/bin/llama-server}"
N_PARALLEL="${N_PARALLEL:-16}"        # requests served at once
CTX_PER_SLOT="${CTX_PER_SLOT:-2048}"  # tokens per request: prompt + answer
PORT=$((20000 + RANDOM % 20000))

SCRIPT="$1"
shift

# Thinking is switched off (both tasks are short judgments, and it is much faster).
# --reasoning off removes it from the chat template; the zero budget is a backstop.
"$LLAMA_BIN" -m "$GGUF" --port "$PORT" -ngl 99 --no-mmap --jinja \
    --ctx-size $((CTX_PER_SLOT * N_PARALLEL)) -np "$N_PARALLEL" --reasoning off --reasoning-budget 0 \
    > "logs/llama_server_${SLURM_JOB_ID}.log" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID' EXIT

# The whole GGUF is read before the server answers (~10 min for 32 GB off cephfs2).
for _ in $(seq 1 270); do
    curl -sf "http://localhost:$PORT/health" > /dev/null && break
    kill -0 $SERVER_PID 2> /dev/null || { echo "llama-server exited early; see logs/llama_server_${SLURM_JOB_ID}.log"; exit 1; }
    sleep 10
done

python "$SCRIPT" --base-url "http://localhost:$PORT/v1" --workers "$N_PARALLEL" "$@"

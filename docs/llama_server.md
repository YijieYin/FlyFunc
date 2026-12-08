# Running the judge with llama-server

FlyFunc talks to the judge model through an OpenAI-compatible endpoint. On a GPU
cluster the simplest option is llama.cpp's `llama-server`, which `run_with_llama.sh`
starts for you. These notes cover building it and the settings that matter. They were
tested on a SLURM cluster with A100 GPUs, CUDA 12.4 and GCC 12.2.

## 1. Build llama-server (once)

Build on a GPU node, with the same modules the jobs load:

```bash
module load cuda/12.4              # must not be newer than the GPU driver supports
module load compilers/gcc/12.2.0   # CUDA 12.x needs GCC 12 or older
export LD_LIBRARY_PATH=/public/gcc/12_2_0/lib64:$LD_LIBRARY_PATH

git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp
cd ~/llama.cpp
cmake -B build -DGGML_CUDA=ON \
  -DCUDAToolkit_ROOT=$CUDA_HOME \
  -DCMAKE_C_COMPILER=$(which gcc) -DCMAKE_CXX_COMPILER=$(which g++) \
  -DCMAKE_CUDA_ARCHITECTURES=80    # A100=80, H100=90, RTX 4090=89, RTX 3090=86
cmake --build build --config Release -j$(nproc) --target llama-server
```

Common problems:

| Error | Fix |
|---|---|
| `CUDA Toolkit not found` | pass `-DCUDAToolkit_ROOT` (check `echo $CUDA_HOME`) |
| `unsupported GNU version` | load GCC 12 or older |
| `std::filesystem` link errors, or `GLIBCXX_... not found` when running | set `LD_LIBRARY_PATH` to the GCC library folder, as above |
| `device kernel image is invalid` | `CMAKE_CUDA_ARCHITECTURES` does not match the GPU |

## 2. Get a model

Any chat model in GGUF format works. The reference judge is Qwen3-30B-A3B-Instruct-2507
(`bartowski/Qwen_Qwen3-30B-A3B-Instruct-2507-GGUF`, Q8_0, 32 GB; Q4_K_M, about 19 GB,
fits smaller GPUs). Prefer a model with attention only: llama-server can then reuse the
part of the prompt shared by all claims of a type (instructions and prediction). Hybrid
models such as Qwen3.5/3.6 reprocess the whole prompt for every claim, about 9× slower. Download to a large disk, not
your home folder:

```bash
export HF_HOME=/path/to/large/disk/huggingface
huggingface-cli download <repo> --include "*Q8_0*" --local-dir /path/to/models
```

## 3. Settings used by `run_with_llama.sh`

| Flag | Why |
|---|---|
| `-ngl 99` | put the whole model on the GPU |
| `--jinja` | use the model's own chat template; needed for the reasoning setting to apply |
| `--reasoning off`, `--reasoning-budget 0` | no thinking: the judgments are short, and it is much faster. `--reasoning off` removes thinking from the chat template; with only the zero budget, replies can arrive empty |
| `-np N`, `--ctx-size N × per-slot` | N requests at once; the context is shared among them, so each gets `ctx-size / N` tokens. A request (prediction + one claim + answer, a few hundred tokens) must fit in one share |
| `--no-mmap` | read the model into memory up front. The server answers only once the whole file is read: ~10 min for 32 GB from a network disk |

Override them at submission: `GGUF=... N_PARALLEL=8 CTX_PER_SLOT=4096 sbatch run_with_llama.sh ...`.
The server log is `logs/llama_server_<jobid>.log`; check it first when a job fails.

## 4. Test by hand

On a GPU node:

```bash
~/llama.cpp/build/bin/llama-server -m /path/to/model.gguf -ngl 99 --jinja --port 8080 &
curl http://localhost:8080/health                       # {"status":"ok"} once loaded
curl http://localhost:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Say hello"}],"max_tokens":20}'
```

## Other servers

vLLM, or a hosted API, work too: start the server however you like and pass its
address, e.g. `python score.py --base-url http://host:8000/v1 --model <name> ...`.
For a hosted API, set `OPENAI_API_KEY`.

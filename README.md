# Qwen4-35B-A3B **FP8** on one DGX Spark (GB10)

Serving `Qwen/Qwen4-35B-A3B-FP8` (35B total / **3B active**, hybrid Gated DeltaNet + Qwen
Sparse Attention, MTP head, vision tower) on a **single** DGX Spark (GB10, `sm_121`) with
TensorFold's Zig engine, and measuring it with the same harness as the other playbooks in
this series.

**Companion repos (same hardware, same test shapes):**
- https://github.com/tsarihan/qwen4-35b-a3b-fp8-official-engines-dgx-spark-playbook (same model on the **official** vLLM / SGLang / llama.cpp images: tuned vLLM reaches 786 tok/s at 128 streams and a 370 s cold 1M prefill)
- https://github.com/tsarihan/qwen3.8-27b-dgx-spark-gb10-playbook (the other single-Spark model)
- https://github.com/tsarihan/qwen3.8-flash-next-fp8-2x-dgx-spark-playbook
- https://github.com/tsarihan/glm-5.3-flash-fp4-local-1m-2x-dgx-spark-playbook

© 2026 Tom Sarihan, Desnet AI LLC. Apache-2.0 (see `LICENSE`, `NOTICE`).

*Author accounts: GitHub [@tsarihan](https://github.com/tsarihan), Hugging Face [@tomsarihan](https://huggingface.co/tomsarihan). The Hugging Face account `tsarihan` is a different person and is unrelated to this work.*

> **Status:** serving, throughput, NIAH and the 1M needle are measured and final.
> **SWE-bench Pro (40) is pending**: it will be added once the x86 scoring box is back.
> An attempt to run it on the ARM Spark under QEMU was invalid, see
> [Finding 4](#4-swe-bench-pro-cannot-be-run-on-the-spark-under-qemu-82).

---

## The short version

| | Qwen4-35B-A3B FP8 (this repo) | Qwen3.8-27B NVFP4 ([single Spark](https://github.com/tsarihan/qwen3.8-27b-dgx-spark-gb10-playbook)) |
|---|---|---|
| hardware | 1× DGX Spark | 1× DGX Spark |
| engine | TensorFold `tensorfold-native` v1.2.7 + recipe patches | llama.cpp MTP=3 |
| single-stream decode | **79–84 tok/s** | 38.6 tok/s |
| aggregate @5 streams | **184 tok/s** | — |
| prefill | **~3.4–4.1k tok/s** to 245K | 625 tok/s @128K |
| NIAH 5/5 verified to | 244,788 tok (262K window) | 1,018,647 tok |
| 1M needle, cold TTFT | **545 s** (2/2 needles) | 5,827 s |
| SWE-bench Pro (40) | *pending* | 8/12 subset |

A 3B-active MoE is a very good fit for the Spark's 273 GB/s memory: twice the decode speed of
the dense 27B, and a cold million-token prefill in **9 minutes instead of 97**.

**The single most useful thing in this repo**, if you want long context:

```
# upstream start.sh refuses CONTEXT > 262144. The model's own config declares 1,048,576
# positions (no YaRN), so serve it directly, one stream:
scripts/serve-1m.sh        # = start.sh's own docker command, with --context 1048576 --parallel 1
```

---

## Reproducibility — everything is pinned

| component | pin |
|---|---|
| Model | `Qwen/Qwen4-35B-A3B-FP8` @ `4d35041f` (~57 GiB; FP8 e4m3 block-128 experts, FP8 n-gram table, bf16 elsewhere) |
| Geometry | hidden 2,048, 40 layers (30 Gated DeltaNet, 10 QSA), 256 experts, 8 active |
| Serving recipe | [robbert229/Qwen4-35B-A3B-Single-DGX-Spark-TensorFold](https://github.com/robbert229/Qwen4-35B-A3B-Single-DGX-Spark-TensorFold) @ `76bb567` (patch 0017, dense MXFP8) |
| Engine | [TensorFold](https://github.com/ashhart/TensorFold) `tensorfold-native` v1.2.7, commit `93a2e93e`, recipe patches 0001–0017 |
| Image | `tensorfold-qwen4-a3b:v1.2.7-93a2e93`, built locally by the recipe, id `sha256:10e4ab1dd6a0…` (24.6 GB) |
| Base image | `nvcr.io/nvidia/pytorch:26.07-py3` (CUDA 13.3) |
| KV cache | **fp8** (default; `KV_DTYPE=bf16` is exact) |
| Speculative decoding | MTP head, `TF_FLASHNEXT_DRAFTS=6`, affine4 draft head |
| Host | DGX Spark GB10, driver `580.173.02`, kernel `6.17.0-1032-nvidia` |

**Tags are not pins.** The image is built from the recipe on your machine, so its id will
differ; the recipe commit and the TensorFold commit are what pin the bits.

## Sources and provenance

| component | source | first-party? |
|---|---|---|
| Model weights (FP8) | [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | ✅ Qwen's own FP8 release |
| Engine | [ashhart/TensorFold](https://github.com/ashhart/TensorFold) v1.2.7 | ⚠️ third-party engine |
| Serving recipe + patches | [robbert229/…-TensorFold](https://github.com/robbert229/Qwen4-35B-A3B-Single-DGX-Spark-TensorFold), fork of [MiaAI-Lab's Flash Next recipe](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold) | ⚠️ third-party, MIT |
| Tests | `scripts/qwen4_tests.py` (this repo); 1M needle document from the [GLM 1M playbook](https://github.com/tsarihan/glm-5.3-flash-fp4-local-1m-2x-dgx-spark-playbook) | ✅ this series |

No third-party weights: the checkpoint is Qwen's. The engine re-quantizes the bf16 dense
projections to MXFP8 at load (patch 0017, the recipe default); `TF_FLASHNEXT_DENSE_MXFP8=0`
serves the checkpoint's bf16 bits unchanged.

---

## Quick start

```bash
# 1. default lane: 262,144-token window, 5 streams, fp8 KV, vision, MTP drafts
scripts/serve-262k.sh              # clones the recipe at the pinned commit, runs ./start.sh
curl -s localhost:8888/v1/models   # model id: Qwen4-35B-A3B

# 2. optional: 1M window, one stream (run step 1 once first; it builds the image)
scripts/serve-1m.sh

# 3. tests (same shapes as the other playbooks)
python3 scripts/qwen4_tests.py sweep 1,2,4,5
python3 scripts/qwen4_tests.py niah 4096,32768,131072,245000
git clone https://github.com/tsarihan/glm-5.3-flash-fp4-local-1m-2x-dgx-spark-playbook scripts/glm-5.3-flash-fp4-local-1m-2x-dgx-spark-playbook
python3 scripts/glm-5.3-flash-fp4-local-1m-2x-dgx-spark-playbook/scripts/needle.py gen 16120   # writes needle-1m.txt, 1,043,900 Qwen4 tokens, sha256 7af81140…
TAG=1m python3 scripts/qwen4_tests.py needle1m scripts/glm-5.3-flash-fp4-local-1m-2x-dgx-spark-playbook/scripts/needle-1m.txt   # against serve-1m.sh
```

`API` and `MODEL` env vars point the tests elsewhere (e.g. a LiteLLM proxy, see
`scripts/litellm-route.yaml`).

**Memory.** The 262K lane needs ~66 GiB `MemAvailable` at start (~41 GiB loaded). The
engine keeps 9 GiB free; on this machine exhausting unified memory freezes it, so don't
run anything else large next to it.

---

## Results

All measured 2026-12-04 on one Spark, `./start.sh` defaults unless stated. Raw data in `results/`.

### Concurrency ladder — 512 output tokens, unique prompt per stream, temp 0, streaming

| streams | aggregate tok/s | per-stream tok/s | TTFT p50 | failed |
|---:|---:|---:|---:|---:|
| 1 | 79.1 | 80.6 | 0.12 s | 0 |
| 2 | 122.0 | 64.1 | 0.15 s | 0 |
| 4 | 168.2 | 43.5 | 0.24 s | 0 |
| 5 | **183.7** | 38.0 | 0.28 s | 0 |

5 is the recipe's `PARALLEL` (every stream gets a full 262K window at start). Single-stream
long decode: 2,048 tokens in 24.6 s = **83.3 tok/s** including TTFT (`decode-single-stream.json`).

**These are lower than the recipe's own table** (79 → 307 tok/s at 5 streams). The recipe
sends the *same* prompt to every stream, greedy, 256 tokens; we send a different prompt per
stream and count thinking tokens. MTP drafts land less often on varied text, so per-stream
speed falls faster with concurrency. Both are correct; compare like with like.

### Needle in a haystack — 5 needles at 10/30/50/70/90% depth

| target | prompt tokens | needles | TTFT | prefill tok/s | decode tok/s |
|---:|---:|:---:|---:|---:|---:|
| 4K | 4,172 | **5/5** | 1.0 s | 4,015 | 100.3 |
| 32K | 33,059 | **5/5** | 8.0 s | 4,128 | 103.8 |
| 128K | 131,110 | **5/5** | 34.7 s | 3,775 | 102.1 |
| 245K | 244,788 | **5/5** | 71.7 s | 3,413 | 100.8 |

Decode stays at ~100 tok/s even at 245K: only 10 of 40 layers carry a growing KV cache (the 30
DeltaNet layers keep a fixed-size state). It is higher than the ladder's 80 tok/s because short,
copy-like answers are where MTP drafts are accepted most.

### 1M needle — 1,043,900-token prompt, `scripts/serve-1m.sh`

| pass | TTFT | prefill tok/s | needle A (3%) | needle B (96%) |
|---|---:|---:|:---:|:---:|
| cold | **545.1 s** | 1,915 | ✅ | ✅ |
| cached (same prompt) | **0.8 s** | — | ✅ | ✅ |

Both needles found, cold and from the prompt cache. This is past the recipe's validated
262,144 window (see Finding 1).

### Through a LiteLLM gateway (2026-12-05)

5 concurrent requests, 512 tokens, temp 0.7, non-streaming: 156 tok/s via LiteLLM vs 154 tok/s
direct. The proxy hop costs nothing measurable.

### SWE-bench Pro (40 instances) — *pending*

Will be run with the same 40-instance enterprise set, mini-swe-agent 2.4.6 and the official
`swe_bench_pro_eval.py` as the companion repos, with sandboxes and scoring on x86.

---

## Findings

### 1. 1M context works on one Spark, but the recipe will not start it

`start.sh` dies on `CONTEXT > 262144` ("this recipe has not validated … past 262,144 tokens").
The engine has no YaRN, but Qwen4-35B-A3B needs none: its config declares 1,048,576 positions
and recipe patch 0015 builds the engine with that geometry. `scripts/serve-1m.sh` takes the
exact docker command `start.sh` would run (`DRY_RUN=1`) and changes only `--context 1048576`
and `--parallel 1`. A 1,043,900-token prompt prefills in 9 minutes and both needles come back.
Not run at 1M: the recipe's `tools/context_boundary.py` and a 5-needle sweep between 262K and
1M; treat the 1M lane as single-needle-validated.

### 2. Prefill is ~4k tok/s and roughly halves by 1M

~4.0k tok/s at 4–32K, 3.4k at 245K, 1.9k averaged over a 1.04M prompt. Plan on ~1 minute per
250K tokens of cold context, ~9 minutes for a full million. The prompt cache turns a repeated
1M prompt into a 0.8 s TTFT, so agent loops over one large context are cheap after the first turn.

### 3. Concurrency is cheap in latency, not in per-stream speed

TTFT stays under 0.3 s at 5 streams, but per-stream decode halves from 80 to 38 tok/s. For an
interactive single user, 1–2 streams; for agents, 5 gives the most total throughput this
recipe allows at a full 262K window each.

### 4. SWE-bench Pro cannot be run on the Spark under QEMU 8.2

The SWE-bench Pro images (`jefzda/sweap-images`) are x86-64. On the ARM Spark they run under
`qemu-user-static` binfmt, and two things break:

- The images' `ENTRYPOINT` is `/bin/bash`, so mini-swe-agent's `sleep 2h` keep-alive exits 126
  instantly and every step fails with "No such container". Fix: the companion repos'
  `swe-env-override.yaml` (`--entrypoint ""`) plus `--platform linux/amd64`.
- **QEMU 8.2.2 (Ubuntu 24.04's package) crashes Node 22**: any `worker_threads` start dies with
  `QEMU internal SIGSEGV {code=MAPERR, addr=0x20}`. Every jest run in element-web, NodeBB and
  tutanota crashes, `--jitless` and `jest -i` don't help, and the agent also hit QEMU crashes in
  ansible and flipt. Agents can't run tests, and the grader records 0 tests for every JS
  instance. A run done this way is not comparable and was discarded.

Run sandboxes and scoring on an x86 box (what the companion repos did), or upgrade QEMU to
9.x+ and validate with gold patches before trusting any emulated score.

---

## Hardware / software validated on

| | |
|---|---|
| Node | 1× DGX Spark, GB10 Grace Blackwell, `sm_121`, aarch64 |
| Memory | ~121 GB unified LPDDR5X @ ~273 GB/s |
| Weights loaded | ~41 GiB (engine reports 37.97 GiB model; FP8 n-gram table read through page cache) |
| Serving | TP=1, one container on port 8888 |

## Credits

- **Model:** [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) and its FP8 release by the Qwen team (Alibaba), Apache-2.0.
- **Engine:** [TensorFold](https://github.com/ashhart/TensorFold) by Ash Hart and the TensorFold contributors.
- **Serving recipe and patches:** [robbert229/Qwen4-35B-A3B-Single-DGX-Spark-TensorFold](https://github.com/robbert229/Qwen4-35B-A3B-Single-DGX-Spark-TensorFold),
  forked from [MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold)
  (MIT). This repo does not copy their code; `serve-262k.sh` clones it at a pinned commit.
- **SWE-bench Pro** by ScaleAI; **mini-swe-agent** by the SWE-agent authors.

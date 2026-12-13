# Tuning an oMLX CUDA Prefill Helper on a 12 GB RTX 3060 Laptop

*Field report: how many layers a small GPU helper can actually hold, why context length is **not** limited by it, and where the real ceilings are.*

## TL;DR

- A **ThinkPad X1 (RTX 3060 Laptop, 12 GB VRAM, 16 GB RAM)** running `omlx-cuda-helper` as a **prefill helper** for an **oMLX** host on an **M5 Max MacBook (128 GB)**, serving a hybrid-attention Qwen4-35B MoE model.
- **11 helper layers is the practical maximum.** 12 layers **OOM during kernel warmup** — the helper must hold every layer resident on the GPU at load time.
- **Context length is *not* limited by the helper.** The growing KV cache lives entirely on the host, and only the model's **full-attention** layers' KV grows with context (~21 KB/token, measured). The host's memory fits ~2.1M tokens, so the binding ceiling is the model's own **1M positional limit** — identical for 10 or 11 helper layers.
- **The helper's memory is flat with respect to context** (it streams fixed-size chunks). Verified stable at 200K tokens.
- Net: the helper is a **prefill accelerator for concurrency** (it frees the host GPU and improves TTFT under load), not a single-prompt speedup.

## Setup

| Role | Machine | Specs |
|---|---|---|
| **Host** | MacBook, Apple M5 Max | 128 GB unified memory, oMLX 0.8.6 |
| **Helper** | ThinkPad X1 Carbon Gen 8 (Linux) | RTX 3060 Laptop **12 GB** VRAM, 16 GB RAM, `omlx-cuda-helper` 0.1.9 (Docker) |
| **Link** | Thunderbolt bridge (`10.0.0.0/24`) | reported as `ethernet` by oMLX |

**Model:** a Qwen4-35B-A3B-class **hybrid-attention MoE** (8-bit affine quant, with MTP):

- 40 layers = **30 `linear_attention` + 10 `full_attention`** (`full_attention_interval = 4`)
- 16 attention heads, **2 KV heads** (GQA), `head_dim = 256`, hidden 2048
- 256 experts, 8 active per token
- `max_position_embeddings = 1,048,576` (**1M**)

## The key insight: why the architecture matters

Linear-attention layers keep a **fixed-size recurrent state** — it does **not** grow with context. Only **full-attention** layers keep a KV cache that **grows linearly** with sequence length.

oMLX confirms this directly: every request logs

```
Reserved prefill capacity for N tokens across 10 caches (+X.XXGB)
```

— **10 caches = exactly the 10 full-attention layers.** (An earlier dense-ish model in the same fleet logged `12 caches`, matching *its* full-layer count.)

So the per-token KV cost is governed by **10 layers, not 40**:

```
KV per token = 2 (K,V) × 10 full layers × 2 KV heads × 256 head_dim × 2 bytes (fp16)
             = 20,480 bytes ≈ 20 KB / token
```

This single fact drives everything below.

## Experiment 1 — layer sweep at ~128K context

Prompt: ~132.5K tokens, **distinct random content per run** to defeat prefix-cache reuse (`cached_tokens = 0` confirmed each time). Metrics read from oMLX's `usage` field.

| Helper layers | TTFT | Prefill | Decode | Result |
|---|---|---|---|---|
| 10 | 28.65 s | 4,626 tok/s | 32 tok/s | ✅ stable |
| **11** | **25.16 s** | **5,269 tok/s** | 68 tok/s | ✅ **fastest, stable** |
| 12 | — | — | — | ❌ **OOM crash at load** |

The 12-layer failure, straight from the helper log:

```
RuntimeError: cudaMallocAsync(&data, size, stream) failed: out of memory
  ... omlx_cuda_helper/families/qwen4_exp/attention.py   # QSA attention kernel warmup
session ended: GPU memory is free
```

## Experiment 2 — the VRAM ceiling (why 11, not 12)

| | GPU used | Headroom | Outcome |
|---|---|---|---|
| 11 layers (steady) | ~10.7 GB | ~1.3 GB | stable across repeated runs |
| 12 layers (at load) | peaked **11.93 GB (~97%)** | — | **OOM during warmup** |

The 12th layer's weights (~1 GB) eat the last of the headroom, and the QSA attention **kernel warmup** needs extra temporary tensors on top — pushing past 12 GB. The helper worker crashes and the host marks it `offline`.

This is a **load-time constraint of the current helper** (0.1.9 wants every layer resident during warmup; it does not stream/offload layers *during loading*). It is not a fundamental "12 layers can never run" — but on a dedicated 12 GB card with this tooling, 12 simply won't load.

> Note: the GPU is dedicated to the helper, so there is no other process to evict. 12,288 MiB is the whole budget.

## Experiment 3 — how much context can 11 layers support?

**Answer: the model's full 1M. Memory is not the constraint, and the helper layer count is irrelevant.**

### Measured KV growth

oMLX's own reservation line for a 200K-token calibration request:

```
Reserved prefill capacity for 203661 tokens across 10 caches (+4.06GB)
```

→ `4.06 GB / 203,661 tokens ≈ 20.9 KB/token` — matching the 20 KB/token fp16 formula for 10 full-attention layers almost exactly.

### Host memory budget

```
engine ceiling      103.8 GiB
− model weights      60.68 GiB
= KV headroom       ~43 GiB
```

### Memory-limited max context

```
43 GiB / 20.9 KB  ≈  2.1M tokens
```

Compare against the model's positional limit of **1,048,576 (1M)**:

- Memory ceiling (~2.1M) **>** positional limit (1M) → **the model's 1M limit binds first.**
- For memory to become the bottleneck, per-token KV would have to exceed ~43 KB/token — **2× the measured rate** and inconsistent with the architecture. So 1M is safe with a ~2× margin.

### Why this is independent of the helper

The growing KV **all lives on the host**. The helper computes its layers chunk-by-chunk and ships the cache rows back; it never retains the full cache. So **10 and 11 helper layers both reach 1M** — the layer count changes prefill *speed*, not the context *ceiling*.

**Verified at 200K** (203,661 tokens): TTFT 43 s, prefill 4,715 tok/s, no OOM. The 1M figure is an extrapolation from the measured rate, backed by a 2× memory margin.

## Experiment 4 — the helper's memory is flat with context

| Context | Helper GPU | Helper RAM | Swap |
|---|---|---|---|
| 128K | ~10.6 GB | ~5 GB | 0 |
| 200K | ~10.6 GB | ~5 GB | 0 |

The helper processes **fixed-size chunks** and sends each chunk's cache rows back to the host. It does **not** hold the growing KV. So a longer context means *more chunks* (more time), not *more memory*. This is why 1M context is a host-side concern, not a helper-side one.

## Troubleshooting notes

1. **"Helper does not answer / offline" while the helper is actually reachable.** The host's oMLX server process can lose its control channel to a live helper. Diagnose by curling the helper's identity endpoint from the host:
   ```bash
   curl -s http://<helper>:8850/api/cluster/node_id
   ```
   If that returns the correct `node_id` but oMLX still says `offline`, the problem is the **server process**, not the network. Fix: restart the oMLX server process (the app respawns it; the model reloads in ~12 s).
2. **A 12-layer OOM crashes the helper worker.** Recover with `docker restart omlx-helper`. **Set the layer count back to a safe value (≤11) before the helper reconnects**, or it will try to reload 12 layers and crash again.
3. **Benchmarking the model that serves your interactive session?** Run long-context tests detached (`nohup … &`) so a multi-minute prefill doesn't block you. oMLX's chunked prefill lets small requests interleave with the big one.

## Conclusions

- **11 layers is the sweet spot** on a 12 GB RTX 3060 Laptop: the most layers that load reliably, *and* the fastest prefill measured (5,269 tok/s at 128K).
- **The 11-layer ceiling costs nothing in context** — the model's 1M limit is reached whether the helper holds 10 or 11 layers.
- **The real limits are the GPU's 12 GB (for layers) and the model's 1M positional encoding (for context).**
- The helper's value is **concurrency** (freeing the host GPU, better TTFT under load), not single-prompt speed.

## Room for improvement

- **Smaller per-layer footprint breaks the layer ceiling.** A 4-bit checkpoint (vs. the current 8-bit) roughly halves layer weights → more layers fit in 12 GB. Trade-off: quantization error and possible host↔helper output divergence.
- **Streaming layer load in the helper** (keeping some layers in system RAM during warmup) would rescue the 12-layer OOM — a pure software fix, no hardware change.
- **Qwen4 architecture evolution** helps both sides: a larger `full_attention_interval` (fewer full layers → less growing KV, less helper attention work), better sparse attention (QSA), and MTP improvements for decode.
- ⚠️ **INT8 activation prefill does *not* apply to the Linux/NVIDIA helper** (per oMLX docs), so that host-side optimization won't help this helper.
- The **hardware floor is fixed**: 12 GB VRAM and 3060 compute can't change. Future gains mean "smaller per layer, faster per layer" — not a bigger card.

## Reproduction

Change the helper layer count through oMLX's admin API (hot-applies, no model reload):

```bash
curl -s -X PUT "http://<host>:8000/admin/api/models/<model>/settings" \
  -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{"prefill_helper_layers": 11}'
```

Watch the helper's VRAM during a run:

```bash
watch -n1 nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv
```

A minimal layer-sweep + latency harness is in [`bench_helper_layers.py`](bench_helper_layers.py). Read context/KV numbers from the host log:

```bash
grep "Reserved prefill capacity" ~/.omlx/logs/server.log | tail
```

---

*Measured on oMLX 0.8.6 / omlx-cuda-helper 0.1.9. Numbers are from a single-machine test rig; treat absolute tok/s as indicative, the structural findings (11-layer ceiling, host-bound context, flat helper memory) as the transferable part.*
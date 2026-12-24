# Engineering notes

## Model and layout

52 layers, hidden 6656, FFN 19968 (SwiGLU), 32 query heads and 2 KV heads. Every 4 layers: 3 sliding-window (2048, RoPE) and 1
global without positional encoding. Attention output is gated; norms sit before and after each block.

```
glimmer15-ane-32k/
  chunk_L00-03.aimodel … chunk_L48-51.aimodel   13 chunks of 4 layers (3 sliding + 1 global), ~1 GB each
  head.aimodel                                  final norm + output layer (202,048 tokens)
  final_norm.npy, manifest.json
```

Entries: T = 1 (plain decode), 16 (verification) and 32 (prefill) at 32K context; 16 and 64 at 4K. They share one copy of the weights. Token embeddings are
looked up in the MLX weights, which the drafter needs anyway.

## The rewrite (`glimmer_ane.py`)

- 1×1 convolutions over `(1, C, 1, T)`; RMSNorm divides by the maximum before squaring, so fp16 does not overflow. The largest
  activation measured is 1424. Layers 0–3 with unquantized fp16 weights match MLX with cosine 0.99998.
- KV history is an input and new K/V rows are outputs; the host writes them back into IOSurfaces that are bound once.
  With 2 KV heads the cache is small. Sliding layers use a 2048-row ring.
- The hidden states after layers 1, 13, 25, 37 and 49 are extra outputs: the DFlash-2 drafter needs them.

## 32K context (`KT_ATTN=1`)

- The plain attention does not compile for the ANE at 32K: Core AI falls back to the GPU (235 ms instead of ~11 ms for a T=16 call of one
  chunk) and the output is not finite. Blocked attention works: the global layers' K history is stored as `(nkv, hd, ctx)`, keys are read
  in blocks of 2048, and a running maximum with rescaled sums stands in for one big softmax, so only one block of scores is alive at a time.
- One chunk, random weights: T=16 takes 8.6 ms at 4K and 10.7 ms at 32K; prefill 20.6 ms per 64 tokens at 4K, 13.3 ms per 32 at 32K.
- **The largest entry sets the working memory, even when it is never called.** With T=64 also at 32K each chunk took ~0.1 GB more, free memory
  fell below 4 GB, and decoding dropped to ~8 tok/s because the memory guard kept pausing the run. T=32 at 32K fixed that at the same time per token.
- Only one context size is bound at a time. On the switch the runtime copies the global KV out, drops the 4K functions, then loads the 32K ones.
  The sliding-window KV is shared. The drafter only gets the features of the last 2047 prompt tokens, which is all it attends to.

## Weight format

One MLP with Glimmer's sizes, random weights:

| Format | Fully on the ANE | T=1 | T=64 | Resident |
|---|---|---|---|---|
| 4-bit table per tensor | yes | 1.80 ms | 2.30 ms | 0.43–0.50 GB |
| Same table repeated per 128 channels (used) | yes | 2.07 ms | 4.27 ms | 0.13–0.20 GB |
| Block-wise int4, block 64 or 256 (MLX, Meta) | **no, GPU** | 33 ms | 34 ms | 2.0–3.5 GB |
| QAT codes kept exactly, as grouped convolutions | yes | 3.72 ms | 9.53 ms | 0.40–0.47 GB |

- Repeating the table per 128 channels halves resident memory per chunk (1.9 → 1.0 GB) and slows prefill. 202,048 is not a multiple
  of 128, so the head uses groups of 64.
- Refitting the QAT weights gives about 19.5 dB weight SNR. That was enough (KL 0.067), so GPTQ and distillation were skipped.
- Leaving two chunks ungrouped gave +7.5% prefill and no measurable gain in drafted decoding. Per GB of memory, the GPU-assisted prefill is the better buy.

## Speculative decoding (`ane_spec.py`)

A round is about 27 ms of drafting on the GPU, 121–127 ms of verification on the ANE and a few ms on the host. Drafting the next round
early does not help: all 15 drafts are accepted in only 3% of rounds. Greedy argmax runs directly on the raw fp16 logits, since the
output multiplier and softcap keep the order.

**Tree drafts.** DFlash-2 already scores 16 candidates per position and pairs of neighbours. `make_tree_drafter` adds the most
probable node until 15 are chosen. The T=16 entry takes its within-block mask as an input (`mask_b`), a node's position is its depth
in the tree, and the host commits only the rows on the accepted path. An offline replay (`eval/tree_sim.py`) predicted 3.39 accepted
drafts per round; the measured value is 3.37. It also showed that 32 nodes add only 1–2 points and 64 nodes lose.

## GPU + ANE prefill (`hybrid_prefill.py`)

The prompt is cut into 64-token segments. The GPU computes the first N layers of segment j+1 while the ANE runs the remaining layers of
segment j. KV rows and drafter features from the GPU are written into the ANE buffers, so decoding is unchanged. The ANE stays the
bottleneck (96% busy at 16 layers, GPU 41%). The cost is a second copy of those layers in memory.

**Cap the MLX cache.** By default MLX kept over 4 GB of freed buffers on long prompts, which pushed the machine into memory pressure and
decoding down to about 8 tok/s. `MLX_CACHE_MB=256` (the default here) fixed it and did not slow the GPU baseline.

## Tried and not used

| Idea | Result |
|---|---|
| Two requests in flight (`probes/ane_multi.py`) | +7% total throughput, each request at half speed; the ANE and GPU compete for memory bandwidth |
| Drafting over a smaller vocabulary (`SUBVOCAB`) | drafting 8 ms faster, but fewer accepted drafts: 9% slower overall |
| Adaptive block size (`ADAPT=2`) | +1%, within noise |

## Pitfalls

- `nilError` at load means a stale compile-cache entry, usually after the disk ran low. `fix_cache.py` evicts it and recompiles.
- Dequantizing the whole output head to fp32 needs 5.4 GB; `build_head` fits the table on a sample of rows and quantizes in slabs.
- T = 1 and T = 16 add up in a different order in fp16. When two tokens are nearly tied they can pick differently (1 of 16 prompts).
- Run heavy jobs under `scripts/memguard.sh`: it pauses or stops the job before the machine runs out of memory. A paused run is not a valid timing.

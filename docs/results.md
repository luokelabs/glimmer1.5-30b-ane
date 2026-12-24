# Results

Mac mini M6, 32 GB, macOS 27.0.1. Greedy, `reasoning_effort=low`. Whole-machine power from mactop every 500 ms, integrated
over each request's prefill or decode window; idle is 7.96 W. Decode tok/s = total generated tokens after the first /
total decode time. "Used memory" = wired + anonymous + compressed pages of the whole machine. Prompts are in `eval/prompts/`,
except the long set (below). Chronological notes with every experiment: [lab_notes_zh.md](lab_notes_zh.md).

## Best setup vs GPU only (4K + 32K model, 2026-12-23/24)

GPU = MLX INT4 + DFlash-2 (mlx-vlm 0.8.5, one chain, 256 MB MLX cache, prefill step 512). Best = ANE target, tree drafts, first 12
layers of the prefill on the GPU. No memory-guard pauses. Short: ANE averaged over three runs, GPU over two; 553–1075 and 2160–3365: GPU two
runs, ANE one; 8K–30K: one run each.

| Mac mini M6 32 GB, greedy; GPU → best | ~170 tokens (16 prompts) | 553–1075 (6) | 2160–3365 (6) | 8K–30K (9) |
|---|---|---|---|---|
| Decode, tok/s | 18.2 → **29.0** | 17.5 → **29.0** | 17.0 → **30.5** | 13.2 → **22.8** |
| Decode energy, whole machine, J/token | 2.09 → **1.06** | 2.28 → **1.04** | 2.26 → **0.95** | 3.06 → **1.28** |
| Prefill, tok/s | **261** → 222 | **273** → 267 | **289** → 280 | **284** → 224 |
| Mean time to first token, s | **0.65** → 0.76 | **2.92** → 2.98 | **9.5** → 9.8 | **63** → 80 |
| Peak used memory, whole machine, GB | **24.8** → 28.8 | **26.2** → 28.7 | **25.4** → 29.4 | **29.7** → 30.5 |
| Prefill energy, mJ/token | 146 → 134 | 146 → 129 | 150 → 125 | 164 → 176 |

**Correction (2026-12-24).** The first version of this page used mlx-vlm's default prefill step (2048) and showed the ANE setup reading 2160–3365
token prompts 36% faster than the GPU. The step was the reason. Two runs each, GPU only:

| GPU prefill, tok/s | Step 2048 (default) | Step 512 |
|---|---|---|
| 553–1075 tokens | 240, 241 | 273, 274 |
| 2160–3365 tokens | 203, 203 | 293, 285 |

Decoding does not depend on it (17.4 vs 17.5 and 16.9 vs 17.0 tok/s).

The two sides generate different text, so draft acceptance differs too. The GPU has no tree drafting here; with one chain on
both sides the ANE is about 32% faster and uses about 41% less energy.

The 4K-only first release gave 28.6, 28.8 and 28.9 tok/s on the first three columns: adding 32K did not slow short requests down.

## 8K to 30K prompts (4K + 32K model, 2026-12-23)

9 prompts (English, Chinese and code at 8K, 16K and 30K tokens), 128 generated tokens each, one run per setup, no memory-guard pauses:

| | GPU + DFlash-2 | ANE, 12 GPU prefill layers | ANE-only prefill |
|---|---|---|---|
| Decode, tok/s | 13.2 | 22.8 | 24.5 |
| Prefill, tok/s | 284 | 224 | 188 |
| Time to first token, 8K / 16K / 30K | 27 / 56 / 107 s | 32 / 70 / 138 s | 40 / 85 / 162 s |
| Decode energy, J/token | 3.06 | 1.28 | 1.20 |
| Prefill energy, J/token | 0.164 | 0.176 | 0.156 |
| Peak used memory | 29.7 GB | 30.5 GB | 27.6 GB |
| Planted passcode recalled | 9/9 | 9/9 | 9/9 |

- At 30K tokens the ANE's total time beats the GPU's only when the answer is longer than about 770 tokens.
- The generated texts differ between setups, so draft acceptance differs; do not read anything into 22.8 vs 24.5.
- With mlx-vlm's default prefill step of 2048 the memory guard stopped the GPU run.

Same tokens fed to both sides, compared position by position with the GPU model:

| | KL mean | KL median | Same top token |
|---|---|---|---|
| Short prompts, ANE only | 0.0669 | 0.0042 | 222 / 256 |
| Short prompts, 12 GPU prefill layers | 0.0656 | 0.0041 | 223 / 256 |
| 8K–30K prompts, 12 GPU prefill layers | 0.0355 | 0.0003 | 538 / 576 |

Switching from 4K to 32K in the middle of a request gives the same 16 greedy tokens as using 32K from the start (`eval/tier_check.py`,
4300 random tokens); the worst logits cosine was 0.997, against 0.9998 or better when only the call size changes. We did not track that
one down. `eval/long_ref32.py` builds prompts like these and the GPU reference; the prompts themselves are not in the repo.

## Step by step (short prompts)

| Setup | Decode, tok/s | J/token | Machine power |
|---|---|---|---|
| GPU, no drafter | 9.1 | 3.16 | 28.9 W |
| GPU + DFlash-2 | 18.4 | 2.04 | 37.4 W |
| ANE, no drafter | 9.0 | 2.79 | 25.0 W |
| ANE + DFlash-2, one chain | 24.4 | 1.21 | 29.4 W |
| ANE + DFlash-2, tree | 28.1 | 1.06 | 29.8 W |

Tree vs chain, same model and session: 28.1 vs 23.9 tok/s (+18%), 1.06 vs 1.23 J/token, 3.37 vs 2.70 accepted drafts per
round, all 16 outputs token-identical. Other jobs disturbed most of these runs, but repeats differ by only about 1%.

## GPU + ANE prefill

Prefill alone, 6 prompts of 553–1075 tokens, 3 repeats:

| Layers on the GPU | Prefill, tok/s | mJ/token | KL / top-1 vs GPU model |
|---|---|---|---|
| 0 | 220 | 124 | 0.0671 / 222 of 256 |
| 8 | 248 | 126 | not measured |
| **12** | 269 | 131 | 0.0655 / 223 |
| 16 | 294 | 128 | 0.0634 / 223 |

In the full pipeline 12 layers cut the mean time to first token on these prompts from 3.71 to 2.98 s for about 2 GB more memory.
16 layers gain another 0.2 s but peak at 29.2 GB, too tight for a 32 GB machine.

Past the 2048-token sliding window (6 prompts of 2160–3365 tokens; English, Chinese, code):

| Layers on the GPU | 0 | 12 | 16 |
|---|---|---|---|
| Prefill, tok/s | 222.5 / 224.8 | 277.4 | 301.7 |
| Time to first token, ~3400 tokens | 15.0 s | 12.2 s | 11.0 s |
| KL / top-1 vs GPU model (384 positions) | 0.0286 / 366 | 0.0299 / 367 | 0.0291 / 366 |
| Passcode planted 5% into the text recalled | 6/6 | 6/6 | 6/6 |

The long prompt file is not in the repo. `eval/long_ref.py` builds one like it from the 15K English prompt plus any Chinese text and source file.

## Accuracy

380 items drawn with a fixed seed before any output was seen; same prompts, up to 3072 generated tokens, paired per item:

| | Items | GPU | Best setup | Difference (95% interval) |
|---|---|---|---|---|
| GSM8K | 100 | 93 | 94 | +1.0 (−1.0 to +3.0) |
| CMMLU | 134 | 114 | 113 | −0.7 (−4.6 to +3.1) |
| HumanEval+ | 82 | 78 | 77 | −1.2 (−3.6 to +1.2) |
| IFEval | 64 | 55 | 55 | 0.0 (−4.3 to +4.3) |
| **All** | **380** | **340 (89.5%)** | **339 (89.2%)** | **−0.3 (−2.0 to +1.4)** |

McNemar p = 1.00. ANE-only prefill with one chain also gets 339. A total drop of more than about 2 points is ruled out; smaller ones
are not. The reference is the INT4 GPU model, not the unquantized one, and no item went past 2048 tokens. Measured with the 4K-only first release; not repeated with the 32K model.

To repeat it: `eval/acc_items.py` draws the items (needs GSM8K in the Hugging Face cache and the CMMLU / IFEval files, see
`paths.py`), `scripts/accuracy.sh` answers and grades. Grading needs a separate environment with `lm_eval[ifeval]` and `evalplus`;
HumanEval+ runs model-written code, so use a machine or sandbox where that is acceptable.

## Reproducibility

With one compiled model, repeated runs give identical text, and prefill KV and logits match bit for bit. The 32K model gave the same text
as the first release on all 16 short prompts; the next day, after macOS had dropped the compiled programs and rebuilt them, on 13 of 16,
with KL still 0.0669 / 0.0656 and the same 222 / 223 top tokens. After recompiling the
output head, 5 of 28 outputs changed while KL stayed at 0.0671; probably near-ties between two tokens, but not proven.

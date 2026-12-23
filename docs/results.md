# Results

Mac mini M6, 32 GB, macOS 27.0.1. Greedy, `reasoning_effort=low`. Whole-machine power from mactop every 500 ms, integrated
over each request's prefill or decode window; idle is 7.96 W. Decode tok/s = total generated tokens after the first /
total decode time. "Used memory" = wired + anonymous + compressed pages of the whole machine. Prompts are in `eval/prompts/`,
except the long set (below). Chronological notes with every experiment: [lab_notes_zh.md](lab_notes_zh.md).

## Best setup vs GPU only (2026-12-23)

GPU = MLX INT4 + DFlash-2 (mlx-vlm 0.8.5 defaults, one chain, 256 MB MLX cache). Best = ANE target, tree drafts, first 12
layers of the prefill on the GPU. Alternating runs, no other load, no memory-guard pauses; short prompts averaged over two runs.

| GPU → best | Short, ~170 tokens (16 prompts) | Medium, 553–1075 (6) | Long, 2160–3365 (6) |
|---|---|---|---|
| Decode, tok/s | 18.2 → 28.6 (+57%) | 17.7 → 28.8 (+63%) | 17.2 → 28.9 (+67%) |
| Decode energy, J/token | 2.09 → 1.06 (−49%) | 2.24 → 1.05 (−53%) | 2.24 → 1.01 (−55%) |
| Machine power while decoding | 38.0 → 30.3 W | 39.6 → 30.2 W | 38.7 → 29.1 W |
| Prefill, tok/s | 261 → 223 (−14%) | 247 → 264 (+7%) | 203 → 277 (+36%) |
| Mean time to first token | 0.65 → 0.76 s | 3.22 → 3.02 s | 13.6 → 10.0 s |
| Prefill energy, mJ/token | 146 → 137 | 176 → 131 | 210 → 124 |
| Whole set, time | 122 → 83 s | 183 → 118 s | 126 → 86 s |
| Whole set, energy | 4.6 → 2.5 kJ | 7.3 → 3.6 kJ | 5.2 → 2.8 kJ |
| Peak used memory | 24.8 → 28.0 GB | 26.5 → 28.8 GB | 26.5 → 28.5 GB |

The two sides generate different text, so draft acceptance differs too. The GPU has no tree drafting here; with one chain on
both sides the ANE is about 32% faster and uses about 41% less energy.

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
are not. The reference is the INT4 GPU model, not the unquantized one, and no item went past 2048 tokens.

To repeat it: `eval/acc_items.py` draws the items (needs GSM8K in the Hugging Face cache and the CMMLU / IFEval files, see
`paths.py`), `scripts/accuracy.sh` answers and grades. Grading needs a separate environment with `lm_eval[ifeval]` and `evalplus`;
HumanEval+ runs model-written code, so use a machine or sandbox where that is acceptable.

## Reproducibility

With one compiled model, repeated runs give identical text, and prefill KV and logits match bit for bit. After recompiling the
output head, 5 of 28 outputs changed while KL stayed at 0.0671; probably near-ties between two tokens, but not proven.

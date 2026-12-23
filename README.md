# Muse Glimmer 1.5 30B on the Apple Neural Engine

Run all 52 layers of **Muse Glimmer 1.5 30B** (dense, text only) on the **Apple Neural Engine (ANE)** of a 32 GB Mac
through Core AI. The GPU runs the small DFlash-2 draft model and, optionally, the first layers of the prefill. On a
Mac mini (M6, 32 GB) this decodes 57–67% faster than the GPU alone and uses about half the energy per token.

> Research release from Luoke Labs: an experiment in running a 30B model on the ANE, not a model used in our products.
> The methods come from [gemma4-31b-ane](https://github.com/luokelabs/gemma4-31b-ane); this repo adds tree drafts and a
> GPU + ANE prefill pipeline.

[中文说明](README_zh.md) · Model weights: [Hugging Face](https://huggingface.co/luokelabs/Muse-Glimmer-1.5-30B-CoreAI-ANE) · [Results](docs/results.md) · [Engineering notes](docs/engineering_notes.md) · [Full lab notes (Chinese)](docs/lab_notes_zh.md)

| Mac mini M6 32 GB, greedy; GPU → this repo | Short prompts (~170 tokens) | Medium (553–1075) | Long (2160–3365) |
|---|---|---|---|
| Decode, tok/s | 18.2 → **28.6** | 17.7 → **28.8** | 17.2 → **28.9** |
| Decode energy, whole machine, J/token | 2.09 → **1.06** | 2.24 → **1.05** | 2.24 → **1.01** |
| Prefill, tok/s | **261** → 223 | 247 → **264** | 203 → **277** |
| Mean time to first token, s | **0.65** → 0.76 | 3.22 → **3.02** | 13.6 → **10.0** |
| Peak used memory, whole machine, GB | **24.8** → 28.0 | **26.5** → 28.8 | **26.5** → 28.5 |

GPU = MLX INT4 with the same DFlash-2 drafter at mlx-vlm's defaults, which drafts one chain; we did not write a tree
drafter for it. With one chain on both sides the ANE is about 32% faster and uses about 41% less energy.
Accuracy on 380 items: 339 right vs 340 on the GPU ([details](docs/results.md#accuracy)).

## What is in here

- `glimmer_ane.py`: the model rewritten for the ANE (1×1 convs, fp16-safe norms, KV history as inputs), 4-bit LUT fitting,
  export to Core AI `.aimodel` packages. `glimq.py`: exact LUT packing.
- `glimmer_rt.py`: runtime over the [ANEMLL Forge](https://github.com/Anemll/anemll-forge) Swift bridge (IOSurface buffers
  bound once, KV management, chain and tree verification).
- `ane_spec.py`: speculative decoding, DFlash-2 on the GPU and verification on the ANE; tree drafts with `TREE=1`.
- `hybrid_prefill.py`: GPU + ANE pipelined prefill, `GPU_LAYERS=12`.
- `scripts/`: setup, download, build, measured benchmark run, accuracy run, memory guard.
- `eval/`: GPU baseline, KL and per-chunk checks, accuracy items / answers / grading, power integration, draft-tree replay.
- `probes/`: weight-format and timing probes, two requests in flight. Kept to reproduce the notes; not needed to run the model.

## Requirements

- Apple silicon Mac with **32 GB** of memory (peak use is 28–29 GB for the whole machine; close other heavy apps).
- macOS 27 with Core AI, Xcode command line tools, Python 3.12 (plus 3.13 to convert the model yourself), or [uv](https://docs.astral.sh/uv/).
- Disk: ~19 GB for the source weights and drafter, ~13 GB for the ANE model, plus the Core AI compile cache. Keep 20+ GB
  free after that: when the disk runs low macOS evicts compiled programs and loading fails with `nilError`
  (run `fix_cache.py <model_dir>`).
- Optional: `mactop` for the power numbers.

## Quick start

```bash
git clone https://github.com/luokelabs/glimmer1.5-30b-ane && cd glimmer1.5-30b-ane
scripts/setup.sh        # venv, ANEMLL Forge at the tested commit, Swift bridge
scripts/download.sh     # ANE model (~13 GB), MLX INT4 weights (~17.4 GB), DFlash-2 drafter (~1.9 GB) into ./models
```

The MLX weights are needed too: the runtime takes the tokenizer, token embeddings and GPU layers from them. The first load compiles the
model for your Mac (several minutes).

Run your own prompts (a JSON list of `[category, prompt]` or `[category, prompt, max_tokens]`), best setup:

```bash
GPU_LAYERS=12 TREE=1 .venv/bin/python ane_spec.py models/glimmer15-ane-4k eval/prompts/spec_prompts.json --max 128 --out out.json
```

Both options are off by default. `GPU_LAYERS=0` saves about 2 GB of memory and costs about 20% more time to first token on long prompts.

To convert the model yourself instead of downloading it (~75 min on an M6):

```bash
EXPORT=1 scripts/setup.sh && SKIP_ANE=1 scripts/download.sh && scripts/build.sh
```

Measure like the table above (speed, power, peak memory):

```bash
scripts/bench.sh ane_short 12  eval/prompts/spec_prompts.json 128
scripts/bench.sh gpu_short gpu eval/prompts/spec_prompts.json 128
```

## How it works

- **Whole model on the ANE.** 13 chunks of 4 layers plus the output head, entries for 1, 8, 16 and 64 tokens per call.
- **4-bit tables fitted from QAT weights.** The ANE cannot run Meta's block-wise int4 (it falls back to the GPU, 17× slower),
  so each tensor gets a 16-entry table plus a scale per output channel. No GPTQ or distillation: KL to the GPU model is 0.067.
- **Verifying 16 tokens costs about as much as 1**, because reading the weights dominates. That is what makes drafting pay off.
- **Tree drafts.** The same 16 slots hold the most probable tree of candidates instead of one chain: 3.37 instead of 2.70
  accepted drafts per round, +18% speed, identical output.
- **Pipelined prefill.** While the ANE finishes prompt segment *j*, the GPU computes the first 12 layers of segment *j+1*: +25% on long prompts.

## Limitations

- 4096-token context build. Accuracy on long contexts is not measured beyond a simple passcode check at ~3400 tokens.
- Greedy decoding only. No chat UI or server; the vision encoder is not converted.
- With `GPU_LAYERS` > 0 the text can differ from the ANE-only run (near-ties resolve differently); KL and accuracy do not get worse.
- Measured on one machine (Mac mini M6 32 GB, macOS 27.0.1).

## License and credits

Code: Apache-2.0. Muse Glimmer 1.5 is by Meta (Apache-2.0 plus its usage policy); check that its terms allow your use.
MLX conversion of the weights by [Avifenesh](https://huggingface.co/Avifenesh/Muse-Glimmer-1.5-30B-INT4-MLX).
Built on [ANEMLL Forge](https://github.com/Anemll/anemll-forge) (MIT) and [mlx-vlm](https://github.com/Blaizzy/mlx-vlm) (MIT). See [NOTICE](NOTICE).

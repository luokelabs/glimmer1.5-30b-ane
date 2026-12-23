---
license: apache-2.0
license_link: LICENSE
base_model: meta-models/Muse-Glimmer-1.5-30B-INT4
base_model_relation: quantized
pipeline_tag: text-generation
language:
- en
- zh
tags:
- coreai
- muse_glimmer
- apple-neural-engine
- ane
- core-ai
- macos
- quantized
- speculative-decoding
- dflash
- research
---

# Muse Glimmer 1.5 30B for the Apple Neural Engine (4K context), research release

> Research release from Luoke Labs: an experiment in running a 30B model on the ANE, not a model used in our products.
> No support or update guarantees. Not affiliated with or endorsed by Meta.

The text part of Muse Glimmer 1.5 30B (52 dense layers and the output head) converted to **Core AI** (macOS 27), with every
layer on the **Apple Neural Engine** in 4-bit tables. It runs on a 32 GB Apple silicon Mac with the code at
**[github.com/luokelabs/glimmer1.5-30b-ane](https://github.com/luokelabs/glimmer1.5-30b-ane)**, which pairs it with Meta's DFlash-2 drafter on the GPU.

**This repo alone is not enough to run the model.** The runtime also needs the MLX INT4 weights (17.4 GB: tokenizer, token
embeddings, the drafter's output layer, the GPU part of the prefill) and the DFlash-2 drafter (1.9 GB). `scripts/download.sh` fetches all three.

Mac mini (M6, 32 GB), greedy, GPU only (MLX INT4 + DFlash-2) → this model with tree drafts and 12 prefill layers on the GPU:

| | Short prompts (~170 tokens) | 553–1075 tokens | 2160–3365 tokens |
|---|---|---|---|
| Decode, tok/s | 18.2 → **28.6** | 17.7 → **28.8** | 17.2 → **28.9** |
| Decode energy, whole machine, J/token | 2.09 → **1.06** | 2.24 → **1.05** | 2.24 → **1.01** |
| Prefill, tok/s | **261** → 223 | 247 → **264** | 203 → **277** |
| Mean time to first token, s | **0.65** → 0.76 | 3.22 → **3.02** | 13.6 → **10.0** |
| Peak used memory, whole machine, GB | **24.8** → 28.0 | **26.5** → 28.8 | **26.5** → 28.5 |

The GPU side drafts one chain (mlx-vlm's default); we did not write a tree drafter for it. With one chain on both sides the ANE is
about 32% faster and uses about 41% less energy. Methods and caveats: [results](https://github.com/luokelabs/glimmer1.5-30b-ane/blob/main/docs/results.md).

## Use

```bash
git clone https://github.com/luokelabs/glimmer1.5-30b-ane && cd glimmer1.5-30b-ane
scripts/setup.sh && scripts/download.sh
GPU_LAYERS=12 TREE=1 .venv/bin/python ane_spec.py models/glimmer15-ane-4k eval/prompts/spec_prompts.json --max 128 --out out.json
```

Requires a 32 GB Apple silicon Mac, macOS 27 with Core AI, Xcode command line tools, Python 3.12 (or [uv](https://docs.astral.sh/uv/)),
~32 GB of disk for the three downloads and 20+ GB free for the compile cache. The first load compiles the model for your
Mac (several minutes); later loads take seconds. Only an M6 has been tested. These are Core AI `.aimodel` packages; they do not load
in transformers, MLX or llama.cpp.

## Files

| File | |
|---|---|
| `chunk_L00-03.aimodel` … `chunk_L48-51.aimodel` | 13 chunks of 4 layers, 0.97 GB each; entries for 1, 8, 16 and 64 tokens per call. The 16-token entry takes its within-block mask as an input, for tree drafts |
| `head.aimodel` | final norm + output head, 0.67 GB |
| `final_norm.npy`, `manifest.json` | final norm weight; chunk list, entries, drafter feature layers |
| `LICENSE`, `USAGE_POLICY.md`, `NOTICE` | Meta's license and usage policy, unchanged; attribution |

## Changes from the original

- Source: Meta's INT4 quantization-aware-trained codes, taken from the byte-identical MLX conversion
  [Avifenesh/Muse-Glimmer-1.5-30B-INT4-MLX](https://huggingface.co/Avifenesh/Muse-Glimmer-1.5-30B-INT4-MLX).
- The ANE cannot run block-wise int4, so each weight matrix was refitted to one 16-entry table (repeated per 128 output channels,
  64 in the head) plus an fp16 scale per channel. No GPTQ, distillation or further training.
- The vision encoder is not included.

Against the INT4 GPU model: KL 0.067, same top token at 222 of 256 positions. On 380 paired items (GSM8K, CMMLU, HumanEval+, IFEval)
339 right vs 340 (difference −0.3 points, 95% interval −2.0 to +1.4). It was not compared with the unquantized model.

## Limitations

32 GB Macs only, with little memory to spare; 4096-token context; accuracy on long contexts not measured; text only; greedy decoding
only; no chat UI or server. Speed and energy measured on a single machine.

## License

Apache-2.0, derived from Meta's Muse Glimmer 1.5 30B. Use is also subject to Meta's [usage policy](USAGE_POLICY.md); the model is not
intended for people under 18. The runtime builds on [ANEMLL Forge](https://github.com/Anemll/anemll-forge) (MIT) and
[mlx-vlm](https://github.com/Blaizzy/mlx-vlm) (MIT).

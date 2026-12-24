# Muse Glimmer 1.5 30B 跑在苹果神经引擎上

把 **Muse Glimmer 1.5 30B**（稠密，只做文字部分）的 52 层全部放到 32 GB Mac 的**神经引擎（ANE）**上跑，GPU 只跑小的 DFlash-2 草稿模型，
也可以分担预填的前几层。在 Mac mini（M6，32 GB）上，解码比只用 GPU 快 59–79%，每 token 用电约一半或更少。上下文最长 **32K**。

> 螺壳实验室的研究发布：试验在 ANE 上跑 30B 模型，不是我们产品里用的模型。方法来自
> [gemma4-31b-ane](https://github.com/luokelabs/gemma4-31b-ane)，这里新增了树形草稿和 GPU + ANE 配合预填。

完整文章和数据：[在 Apple ANE 上运行 Muse Glimmer 1.5 30B](https://luoke.ai/zh/blog/muse-glimmer-1p5-30b-ane?utm_source=github&utm_medium=referral)

[English](README.md) · 模型权重：[Hugging Face](https://huggingface.co/luokelabs/Muse-Glimmer-1.5-30B-CoreAI-ANE) · [结果](docs/results.md) · [工程笔记](docs/engineering_notes.md) · [完整实验记录（中文）](docs/lab_notes_zh.md)

| Mac mini M6 32 GB，贪心；GPU → 本仓库 | 约 170 token（16 条） | 553–1075（6 条） | 2160–3365（6 条） | 8K–30K（9 条） |
|---|---|---|---|---|
| 解码 tok/s | 18.2 → **29.0** | 17.5 → **29.0** | 17.0 → **30.5** | 13.2 → **22.8** |
| 解码能耗（整机）J/token | 2.09 → **1.06** | 2.28 → **1.04** | 2.26 → **0.95** | 3.06 → **1.28** |
| 预填 tok/s | **261** → 222 | **273** → 267 | **289** → 280 | **284** → 224 |
| 平均首 token，秒 | **0.65** → 0.76 | **2.92** → 2.98 | **9.5** → 9.8 | **63** → 80 |
| 整机已用内存峰值，GB | **24.8** → 28.8 | **26.2** → 28.7 | **25.4** → 29.4 | **29.7** → 30.5 |

**ANE 的优势在解码，不在读提示**：约 3K token 以内和 GPU 差不多，8K–30K 慢约 20%。30K 提示下，回答超过约 770 个 token，ANE 的总时间才更短。
（本页第一版写过 2K–3K 提示的预填比 GPU 快，那是因为 mlx-vlm 默认每批 2048；改成这里用的 512 后，GPU 读这些提示快 40%，这个优势就没有了。）

GPU = MLX INT4 + 同一个 DFlash-2 草稿，用 mlx-vlm（一条链，预填每批 512），没有给它做树形。两边都用一条链时，ANE 快约 32%，省电约 41%。
准确率：380 题答对 339，GPU 答对 340，分不出差别。

## 快速开始

需要 32 GB 内存的苹果芯片 Mac、macOS 27、Xcode 命令行工具、Python 3.12（或装 uv；自己转换模型还要 3.13）。源权重和草稿约 19 GB，ANE 模型约 13 GB，
另外至少留 20 GB 空闲磁盘：磁盘太满时系统会清掉编译缓存，加载报 `nilError`，用 `fix_cache.py <模型目录>` 修。

```bash
git clone https://github.com/luokelabs/glimmer1.5-30b-ane && cd glimmer1.5-30b-ane
scripts/setup.sh        # Python 环境、ANEMLL Forge、Swift 桥接
scripts/download.sh     # ANE 模型（约 13 GB）、MLX INT4 权重（17.4 GB）、草稿（1.9 GB），放到 ./models
```

MLX 权重也必须下载：分词器、词嵌入和 GPU 分担的那几层都从里面读。第一次加载要为你的 Mac 编译，需要几分钟。

不下载、自己转换 ANE 模型（M6 上约 85 分钟）：

```bash
EXPORT=1 scripts/setup.sh && SKIP_ANE=1 scripts/download.sh && scripts/build.sh
```

用最优方案跑自己的提示（JSON 列表，每项 `[类别, 提示]` 或 `[类别, 提示, 最多 token 数]`）：

```bash
GPU_LAYERS=12 TREE=1 .venv/bin/python ane_spec.py models/glimmer15-ane-32k eval/prompts/spec_prompts.json --max 128 --out out.json
```

两个选项默认都是关的。`GPU_LAYERS=0` 少占 2–3 GB 内存，长提示首 token 慢约 20%。

模型里有 4K 和 32K 两档：先用 4K 档，请求超过 4K 时自动换档，不到一秒。只有 4K 的首版保留在标签 `4k-only`（本仓库和 Hugging Face 都有）；代码和模型是一起改的，要用配套的版本。

测速、测功耗和内存（功耗要装 `mactop`）：

```bash
scripts/bench.sh ane_short 12  eval/prompts/spec_prompts.json 128
PFSTEP=512 scripts/bench.sh gpu_short gpu eval/prompts/spec_prompts.json 128
```

## 文件

- `glimmer_ane.py`、`glimq.py`：ANE 版模型、4 位查表拟合、导出。
- `glimmer_rt.py`：运行时。`ane_spec.py`：GPU 起草 + ANE 校验，`TREE=1` 打开树形。`hybrid_prefill.py`：GPU + ANE 配合预填。
- `scripts/`：安装、下载、构建、测速、准确率、内存保护。
- `eval/`：GPU 基线、数值核对、准确率的抽题 / 答题 / 判分、功耗积分、草稿树重放。
- `probes/`：权重格式和计时探针、两个请求交替；只为复现实验记录，跑模型用不到。

## 限制

- 上下文最长 32K（原模型支持更长）。8K–30K 提示上，下一个 token 和 GPU 版 93% 一致，埋的口令 9/9 找对；没有跑长上下文的任务评测。
- 只支持贪心解码；没有聊天界面和服务；没有转换视觉部分。
- `GPU_LAYERS` 大于 0 时，生成的文字可能和只用 ANE 时不同，KL 和准确率没有变差。
- 只在一台机器上测过（Mac mini M6 32 GB，macOS 27.0.1）。

代码 Apache-2.0。模型来自 Meta（Apache-2.0，另有使用政策），使用前请确认条款允许。其他来源见 [NOTICE](NOTICE)。

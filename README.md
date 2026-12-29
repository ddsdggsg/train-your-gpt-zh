# 🧠 从零训练你的 GPT（How to Train Your GPT 中文版）

<p align="center">
  <img src="https://img.shields.io/badge/章节-12-blue" alt="12 章">
  <img src="https://img.shields.io/badge/专题讲解-31%20篇全中文-teal" alt="31 篇专题讲解，全部中文">
  <img src="https://img.shields.io/badge/中文训练-新增-red" alt="新增中文训练">
  <img src="https://img.shields.io/badge/前置要求-Python%20基础-orange" alt="只需 Python 基础">
  <img src="https://img.shields.io/badge/架构-LLaMA%203%20风格-purple" alt="LLaMA 3 风格">
  <img src="https://img.shields.io/badge/协议-MIT-lightgrey" alt="MIT 协议">
</p>

<p align="center">
  <a href="#chapters">章节</a> · <a href="#quickstart">快速开始</a> · <a href="chinese/README.md">用中文训练</a> · <a href="#notebooks">笔记本</a> · <a href="#topics">专题讲解</a> · <a href="fine-tuning/README.md">微调</a>
</p>

> *一本从零开始、亲手做出世界级语言模型的指南。讲解按 5 岁小孩能听懂的标准来，代码按工程师的标准来写。*
>
> *我做这个项目，是想学会一样自己没完全弄懂的东西，尤其是注意力机制那部分。过程中我大量借助 AI 来理解关键概念，并反复核对。*（原作者）

## 🀄 关于中文版

本仓库基于 [raiyanyahya/how-to-train-your-gpt](https://github.com/raiyanyahya/how-to-train-your-gpt)（原作者 Raiyan Yahya，MIT 协议，基于 2026-10-26 的版本 `f3db85c`）改编：正文译成中文，补了国内能跑起来的配置和说明（用「中文版注」标出），并新增了下面这些原教程没有的内容。原教程的代码保持原样。

| 新增内容 | 说明 |
|---|---|
| 🀄 [用中文训练你的 GPT](chinese/README.md) | 原教程只能训英文。新增一章，换成中文维基语料和自己训练的中文分词器（每个汉字的 token 数从 GPT-2 的 1.89 降到 0.76），模型代码一行不改，训完能用中文续写 |
| 🇨🇳 [国内免费 GPU 一键运行](notebooks/modelscope_train_zh.ipynb) | Colab 在国内打不开，这个 notebook 用魔搭社区（ModelScope）的免费 GPU 跑中文训练，不用翻墙；还新增了交互式采样对比工具 [`chinese/chat.py`](chinese/chat.py) |
| 🎯 [中文 LoRA 与纯 PyTorch DPO 实战](fine-tuning/README.md) | 原 LoRA 笔记本全中文汉化，新增魔搭中文 LoRA 指令微调与多轮对话（[`modelscope_lora_zh.ipynb`](fine-tuning/notebooks/modelscope_lora_zh.ipynb)）及零重型依赖的 DPO 实战（[`dpo_finetune.ipynb`](fine-tuning/notebooks/dpo_finetune.ipynb)） |
| 🔭 新增 3 篇中文进阶专题 | 补充了 [MLA 多头潜在注意力](explanations%20and%20examples%20WIP/mla.md)、[GRPO 组相对策略优化](explanations%20and%20examples%20WIP/grpo.md) 与 [中文分词器实测对比](explanations%20and%20examples%20WIP/chinese_tokenizers.md)，均附可运行验证代码 |
| 📌 中文版注 | 正文、笔记本和 31 篇专题里，标出并更正了原文的计算错误和过时说法，补上国内镜像、Qwen、DeepSeek 等本土内容 |

改编：[@l0K1ngg](https://github.com/l0K1ngg) · B 站：[space.bilibili.com/20607571](https://space.bilibili.com/20607571)。欢迎提 issue。

---

## 📖 这是什么？

这是一本 **12 章、7500 多行的交互式教程**，教你从零开始搭建、训练并运行一个现代语言模型。ChatGPT、Claude、LLaMA、Mistral 用的都是这一类架构。

除了正文，还有 **31 篇独立的专题讲解**，把每项技术都讲透：RoPE、注意力、RMSNorm、SwiGLU、KV cache、AdamW、混合精度等等。另有两篇故事式的长文，带着一句话从头到尾走完整个模型。每篇都是同一个风格：用小孩能听懂的话，不堆术语，配一段能直接运行的代码。

你不会只是「读」一遍 Transformer，而是**每一行都自己写**：分词器、嵌入、注意力、训练循环、推理引擎。每一行代码都有注释，说清楚它**做了什么**、**为什么要这样做**。

---

<a id="chapters"></a>

## 🗺️ 章节

| 章节 | 你会学到 |
|---|---|
| **[0：总览](chapters/00_overview.md)** | GPT 是什么？先看全景 |
| **[1：环境搭建](chapters/01_setup.md)** | 安装工具，GPU 和 CPU 的区别，venv，PyTorch 入门 |
| **[2：分词](chapters/02_tokenization.md)** | 一步步走一遍 BPE：「unbelievably」是怎么切成 token 的 |
| **[3：嵌入](chapters/03_embeddings.md)** | 数字怎么变成意思：国王 − 男人 + 女人 = 女王 |
| **[4：位置编码](chapters/04_positional_encoding.md)** | RoPE：LLaMA 为什么旋转向量，而不是加一个数 |
| **[5：注意力](chapters/05_attention.md)** | ⭐ 全书核心。Q、K、V，缩放，因果掩码，8 步完整演算 |
| **[6：Transformer 块](chapters/06_transformer_block.md)** | RMSNorm、SwiGLU、残差连接，pre-norm 对比 post-norm |
| **[7：完整的 GPT 模型](chapters/07_gpt_model.md)** | 1.51 亿参数的模型（带 SwiGLU），权重共享，讲清楚 logits |
| **[8：训练流程](chapters/08_training.md)** | 交叉熵、反向传播、AdamW、余弦预热、混合精度 |
| **[9：推理](chapters/09_inference.md)** | KV cache、temperature、top-k/p、束搜索、重复惩罚 |
| **[10：完整脚本](chapters/10_full_script.md)** | 能直接运行的 `main.py`：所有内容放在一个文件里 |
| **[11：术语表](chapters/11_glossary.md)** | 每项技术出自哪个模型，参数量怎么算 |

> ⭐ **从[第 0 章](chapters/00_overview.md)开始按顺序读**。每一章都建立在前一章之上。

---

<a id="quickstart"></a>

## 🚀 快速开始

```bash
# 1. 克隆仓库
git clone https://github.com/l0K1ngg/how-to-train-your-gpt-zh.git
cd how-to-train-your-gpt-zh

# 2. 创建虚拟环境
python -m venv gpt_env
source gpt_env/bin/activate          # Mac/Linux
# gpt_env\Scripts\activate           # Windows

# 3. 安装依赖（CPU 版。GPU 版见下文）
pip install torch tiktoken datasets numpy matplotlib --index-url https://download.pytorch.org/whl/cpu

# 或者直接用 requirements 文件
pip install -r requirements.txt

# 4. 检查 GPU（可选，但建议做）
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"

# 5. 开始阅读：用编辑器或直接在 GitHub 上打开 chapters/00_overview.md
```

> 📌 **中文版注：国内网络怎么装、怎么下数据**
>
> - pip 下载慢，可以加清华镜像：`pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple`。CPU 版 PyTorch 也可以改用 `pip install torch -i https://pypi.tuna.tsinghua.edu.cn/simple`。
> - 训练数据从 Hugging Face 下载，国内经常连不上。运行前先设置镜像：Mac/Linux 用 `export HF_ENDPOINT=https://hf-mirror.com`，Windows PowerShell 用 `$env:HF_ENDPOINT="https://hf-mirror.com"`。

运行训练脚本：

```bash
python main.py
```

> 💻 默认配置是一个迷你模型（d_model=256，4 层，1700 万参数），CPU 上几分钟就能跑完。完整的 GPT-2 规模（1.51 亿参数，768 维，12 层）需要编辑 `main.py` 里的配置，取消大配置的注释，而且要有 GPU。

---

<a id="notebooks"></a>

## 📓 Jupyter 笔记本

除了正文，每一章都配了一个可以直接运行的笔记本。笔记本去掉了讲解，只留下干净的代码，从上到下依次执行。正文告诉你「为什么」，笔记本让你亲眼看到它发生。

整个项目用一个很小的数据集来跑，几分钟就能看到训练过程，不用等好几周。每个笔记本都是独立的：打开，运行全部单元格，就能实时看到模型在学习。

```bash
# 安装所需的全部依赖
pip install jupyter tiktoken torch numpy datasets matplotlib --index-url https://download.pytorch.org/whl/cpu

# 从第 2 章（分词）开始
jupyter notebook notebooks/02_tokenization.ipynb
```

笔记本放在 `notebooks/` 目录下，每章一个。打开任意一个，点 **Cell → Run All**。

> 📌 **中文版注**：笔记本已全部译成中文，原有代码保持原样（02 号笔记本末尾新增了一段中文分词演示）；中文版注里标出了几处原笔记本和代码对不上的地方（比如检查点路径、LoRA 参数量）。

---

<a id="topics"></a>

## 📚 专题讲解（31 篇）

除了正文，`explanations and examples WIP/` 目录里还有 31 篇独立的专题，每篇讲透一项技术：先打比方，再上公式，最后给一段能运行的代码。

> 📌 **中文版注**：原仓库 28 篇已全部译完（逐篇核对公式、代码和数字，共加入 184 条中文版注），并额外新增了 **MLA**、**GRPO** 与 **中文分词器实测对比** 3 篇本土进阶专题，合计 31 篇。

**📖 读完正文，再看这两篇长文**，能把所有内容串起来：

- [一个 token 的旅程](explanations%20and%20examples%20WIP/a_tokens_journey.md)：跟着一句话，走过模型的每一层
- [GPT 到底是怎么工作的：完整的故事](explanations%20and%20examples%20WIP/the_complete_story.md)：22 个部分讲完每个组件，约 1 万字

**🧱 模型零件**

| 专题 | 讲什么 |
|---|---|
| [BPE 分词](explanations%20and%20examples%20WIP/bpe_tokenization.md) | 文字怎么变成 token，中文为什么吃亏 |
| [中文分词器实测对比](explanations%20and%20examples%20WIP/chinese_tokenizers.md) | 【新增】字级、GPT-2、cl100k、o200k、自训中文 BPE 与大词表取舍 |
| [词嵌入](explanations%20and%20examples%20WIP/embeddings.md) | 数字怎么变成意思 |
| [RoPE 旋转位置编码](explanations%20and%20examples%20WIP/rope.md) | 怎样用旋转来编码词序 |
| [注意力](explanations%20and%20examples%20WIP/attention.md) | 用 3 个 token 的例子一步步手算 |
| [因果掩码](explanations%20and%20examples%20WIP/causal_masking.md) | 不许偷看后面的词 |
| [RMSNorm](explanations%20and%20examples%20WIP/rmsnorm.md) | 更简单、更快的归一化 |
| [Pre-Norm 和 Post-Norm](explanations%20and%20examples%20WIP/pre_norm.md) | 归一化放在哪 |
| [SwiGLU](explanations%20and%20examples%20WIP/swiglu.md) | 打败 ReLU 的门控激活函数 |
| [残差连接](explanations%20and%20examples%20WIP/residual_connections.md) | 梯度的高速公路 |
| [权重共享](explanations%20and%20examples%20WIP/weight_tying.md) | 一个矩阵干两份活 |

**🏋️ 训练**

| 专题 | 讲什么 |
|---|---|
| [AdamW](explanations%20and%20examples%20WIP/adamw.md) | 训练大模型的优化器 |
| [余弦预热](explanations%20and%20examples%20WIP/cosine_warmup.md) | 学习率怎么安排 |
| [梯度裁剪](explanations%20and%20examples%20WIP/gradient_clipping.md) | 防止训练「爆炸」 |
| [混合精度](explanations%20and%20examples%20WIP/mixed_precision.md) | 提速但不损失效果 |
| [怎么看 loss 曲线](explanations%20and%20examples%20WIP/how_to_read_loss.md) | 看曲线诊断训练问题 |
| [困惑度](explanations%20and%20examples%20WIP/perplexity.md) | 衡量模型好坏的那一个数 |

**⚡ 生成与加速**

| 专题 | 讲什么 |
|---|---|
| [采样参数](explanations%20and%20examples%20WIP/sampling.md) | temperature、top-k、top-p |
| [束搜索](explanations%20and%20examples%20WIP/beam_search.md) | 同时保留多个候选 |
| [KV Cache](explanations%20and%20examples%20WIP/kv_cache.md) | 让生成变快 |
| [Flash Attention](explanations%20and%20examples%20WIP/flash_attention.md) | 不改结果，只改算法，让注意力快几倍 |
| [投机解码](explanations%20and%20examples%20WIP/speculative_decoding.md) | 用小模型打草稿，生成快 2～3 倍 |

**🔭 进阶架构**

| 专题 | 讲什么 |
|---|---|
| [分组查询注意力](explanations%20and%20examples%20WIP/grouped_query_attention.md) | MHA、GQA、MQA，以及 DeepSeek 的 MLA |
| [多头潜在注意力（MLA）](explanations%20and%20examples%20WIP/mla.md) | 【新增】DeepSeek 核心省显存架构：低秩压缩与推理时矩阵吸收 |
| [组相对策略优化（GRPO）](explanations%20and%20examples%20WIP/grpo.md) | 【新增】DeepSeek-R1 推理后训练核心：砍掉 Critic、组内相对优势 |
| [混合专家（MoE）](explanations%20and%20examples%20WIP/mixture_of_experts.md) | DeepSeek-V3、Qwen3 怎样用稀疏路由把模型做大 |
| [编码器与解码器](explanations%20and%20examples%20WIP/encoder_decoder_architectures.md) | GPT、BERT、T5 三大家族的区别 |

**🧰 工具页**

| 专题 | 讲什么 |
|---|---|
| [速查表](explanations%20and%20examples%20WIP/cheatsheet.md) | 所有公式和超参数放在一页 |
| [常见问题](explanations%20and%20examples%20WIP/faq.md) | 报错、显存不够、loss 不降怎么办 |

---

## 🤔 为什么要写这个

大多数机器学习教程会掉进两个坑里的一个：

| ❌ 太浅 | ❌ 太学术 | ✅ 本书 |
|---|---|---|
| `model = GPT().fit(data)` | 40 页的论文，满纸符号 | 先打 5 岁小孩都懂的比方，再给完整可运行的代码 |
| 学会的只是调 API | 默认你有机器学习博士学位 | 不需要任何机器学习经验 |
| 不懂内部原理 | 没有算例 | 每一行都注明「做什么」和「为什么」 |

**目标**：学完以后，你不只是知道注意力「管用」，还会明白 `1/√d_k` 背后的方差推导、RoPE 怎样用旋转表示相对位置、深层网络里 pre-norm 为什么比 post-norm 好，以及反向传播时每一个梯度具体流向哪里。

---

## 👥 适合谁读？

| 🧑‍💻 你是…… | 📚 你需要…… |
|---|---|
| 好奇 ChatGPT 到底怎么工作的 Python 开发者 | Python 基础（函数、类、列表），不需要机器学习经验 |
| 想真正吃透 Transformer 的学生 | 愿意读大约 3500 行带注释的代码 |
| 正在评估大模型架构的工程师 | 理解各种取舍（RoPE 对比可学习位置编码，RMSNorm 对比 LayerNorm） |
| 在别的教程里一讲到「注意力」就迷路的人 | 派对比方 + 用真实数字一步步算的例子 |

**🔧 前置要求**：Python 基础（变量、函数、类、`pip install`），就这些。不需要微积分、线性代数，也不需要用过 PyTorch，用到的时候书里会讲。

---

## 🏗️ 你会亲手做出什么

| 🧩 组件 | 📝 行数 | 💡 你会弄懂 |
|---|---|---|
| **BPE 分词器** | ~60 | GPT-4 怎样把「unbelievably」切成「un」+「believ」+「ably」 |
| **嵌入** | ~30 | 为什么「猫」和「狗」在 768 维空间里会挨得很近 |
| **RoPE** | ~70 | LLaMA 为什么旋转向量，而不是加上位置编号 |
| **多头注意力** | ~120 | 每个现代大模型背后那 8 步计算 |
| **Transformer 块** | ~50 | 为什么残差连接是「梯度高速公路」 |
| **完整 GPT 模型** | ~200 | 带 SwiGLU、权重共享、pre-norm 的 1.51 亿参数模型 |
| **训练流程** | ~250 | AdamW、余弦预热、混合精度、梯度累积 |
| **推理引擎** | ~80 | KV cache、temperature、top-k/p、束搜索 |

> 💎 **核心模型代码约 860 行，讲解和图示约 2600 行**

---

## 🏛️ 架构

本书实现的是**有公开资料可查的最新**纯解码器 Transformer：

| 🧬 技术 | 📦 出自哪个模型 | ⚡ 为什么重要 |
|---|---|---|
| **RoPE** | LLaMA、Mistral、Qwen | 不用额外学习参数就能表示相对位置 |
| **RMSNorm** | LLaMA、Mistral、Gemma | 比 LayerNorm 快 15%，效果一样好 |
| **SwiGLU** | PaLM、LLaMA、Gemini | 学会哪些信息该放行、哪些该拦住 |
| **Pre-Norm** | GPT-3 及所有现代模型 | 一百多层也能稳定训练 |
| **AdamW** | GPT-3 及之后 | 比普通 Adam 泛化得更好 |
| **BPE** | GPT-2/3/4 | 什么文本都能处理，没见过的词和 emoji 也行 |
| **权重共享（Weight Tying）** | GPT-2/3 | 省下 30% 参数，训练信号更好 |
| **混合精度** | 所有投入生产的大模型 | 速度翻倍，显存减半，质量不变 |

> ℹ️ GPT-4 和 Claude 的架构是保密的，没有公开。本书教的是能公开确认的最好架构，也就是 LLaMA 3、Mistral 和 Qwen 2.5 用的那一套。

---

## 📖 怎么读

每一章都按同样的 **4 步结构**来写：

| 步骤 | 形式 | 目的 |
|---|---|---|
| 1️⃣ **打比方** | 大白话，5 岁小孩能懂 | 上数学之前先建立直觉 |
| 2️⃣ **算例** | 用真实数字一路算下去 | 看清楚每一步到底发生了什么 |
| 3️⃣ **带注释的代码** | 每一行：「做什么」+「为什么」 | 理解每一个设计决定 |
| 4️⃣ **图** | Mermaid 流程图或 ASCII 图 | 看清数据怎么流动 |

> 💡 **小提示**：代码看晕了？回去看比方。数学看不懂？直接跳到算例。

---

## ✨ 和别的教程有什么不同

| 方面 | 😴 一般教程 | 🔥 本书 |
|---|---|---|
| **讲解深度** | 「注意力帮助模型聚焦」 | 用真实数字的 8 步算例 + 方差推导 + 因果掩码可视化 |
| **代码注释** | 很少或没有 | 每一行都有：做什么 + 为什么 |
| **技术新旧** | GPT-2 风格（2019） | LLaMA 3 风格（2024）：RoPE、RMSNorm、SwiGLU |
| **训练** | 用 HuggingFace Trainer | 完整的自写训练循环：AdamW、余弦预热、混合精度、梯度累积 |
| **推理** | `model.generate()` | 讲清楚 temperature、top-k、top-p、束搜索、KV cache |
| **目标读者** | 机器学习工程师 | 没有机器学习经验的 Python 开发者 |
| **图示** | 没有 | Mermaid 流程图 + ASCII 矩阵 + 算例 |

---

## 🎯 学完你会掌握

- ✅ 讲清楚 GPT-4 怎样用 BPE 给文本分词
- ✅ 明白 RoPE、RMSNorm、SwiGLU 为什么取代了老技术
- ✅ 给一个 3 个 token 的句子手算注意力分数
- ✅ 调试 Transformer 的训练循环（损失突然飙升、曲线不动、过拟合）
- ✅ 针对不同场景选采样参数（temperature、top_k、top_p）
- ✅ 理解为什么 KV cache 对线上推理至关重要
- ✅ 有底气地读现代机器学习论文（里面每个组件你都认识）

---

## 🔮 学完之后可以做的实验

| 实验 | 改什么 | 你会学到 |
|---|---|---|
| **更大的模型** | `num_layers` 从 12 改成 24 | 层数加深怎样提升推理能力 |
| **更多数据** | 加入 BookCorpus、C4、The Pile | 数据质量和多样性的影响 |
| **Flash Attention** | 安装 `flash-attn`，换掉注意力实现 | 训练快 2 到 5 倍，上下文更长 |
| **分组查询注意力** | 把 `num_kv_heads` 设得比 `num_heads` 小 | Mistral 怎样做到高效推理 |
| **LoRA 微调** | 加上低秩适配层 | 不用完整重训就能定制模型 |
| **RLHF / DPO** | 加上奖励模型训练 | ChatGPT 怎样学会听指令 |
| **KV Cache** | 实现持久化的键值缓存 | 文本生成快 500 倍 |
| **混合专家** | 把 token 分给不同的 FFN 专家 | GPT-4 怎样扩展到上万亿参数 |

> 📌 **中文版注**：GPT-4 的架构没有公开，「GPT-4 用了 MoE」是业内流传的说法，原文如此，仅供参考。

---

## 📁 文件结构

```
📦 how-to-train-your-gpt-zh/
├── 📄 README.md              ← 你在这里
├── 🐍 main.py                ← 能直接运行的训练脚本（克隆就能跑）
├── 📋 requirements.txt       ← 一条命令装好依赖
├── 📂 chapters/
│   ├── 🏠 00_overview.md     ← GPT 是什么？为什么要自己做一个？
│   ├── 🔧 01_setup.md        ← 安装工具，GPU 和 CPU，venv 入门
│   ├── 🔪 02_tokenization.md ← 走一遍 BPE，EOS token，怎么处理 emoji
│   ├── 🧊 03_embeddings.md   ← 数字怎么变成意思，国王 − 男人 + 女人
│   ├── 📍 04_positional_encoding.md ← RoPE 的数学、数值例子、theta
│   ├── 🧠 05_attention.md    ← ⭐ 全书核心（713 行）。Q、K、V，缩放，因果掩码
│   ├── 🧱 06_transformer_block.md ← RMSNorm、SwiGLU、残差，pre-norm 对比 post-norm
│   ├── 🏗️ 07_gpt_model.md    ← 完整的 1.51 亿参数模型，权重共享，讲清楚 logits
│   ├── 🏋️ 08_training.md     ← 交叉熵、反向传播、AdamW、余弦预热
│   ├── 🎤 09_inference.md    ← KV cache、temperature、top-k/p、束搜索
│   ├── 📜 10_full_script.md  ← 关于 main.py
│   └── 📊 11_glossary.md     ← 技术出处、参数量拆解
├── 📓 notebooks/             ← Jupyter 笔记本（每章一个）
│   ├── 🎨 attention_visualized.ipynb ← 看注意力权重怎么工作
│   ├── ☁️ colab_train.ipynb  ← 在 Colab 上一键云端训练
│   └── 🇨🇳 modelscope_train_zh.ipynb ← 【新增】国内免费 GPU 一键训练中文模型
├── 🀄 chinese/              ← 【新增】用中文训练你的 GPT
│   ├── 📄 README.md
│   ├── 🐍 train_chinese.py
│   └── 💬 chat.py           ← 交互式续写与采样参数对比工具
├── 🎯 fine-tuning/           ← 微调指南：LoRA、QLoRA、数据准备
│   ├── 📄 README.md
│   ├── 01_what_is_finetuning.md
│   ├── 02_lora_explained.md
│   ├── 03_qlora_explained.md
│   ├── 04_data_preparation.md
│   ├── 05_full_finetune.md
│   ├── 06_dpo_explained.md
│   ├── 07_prompt_vs_finetune.md
│   └── 📓 notebooks/
│       ├── lora_finetune.ipynb        ← LoRA 微调实战（全中文注释）
│       ├── modelscope_lora_zh.ipynb   ← 【新增】魔搭/CPU 中文 LoRA 指令微调与对话
│       └── dpo_finetune.ipynb         ← 【新增】纯 PyTorch 极简 DPO 偏好对齐实战
├── 📚 explanations and examples WIP/ ← 独立专题讲解（31 篇）
└── 📄 CONTRIBUTING.md
```

---

## 🤝 路线图与欢迎认领（Good First Issues）

这个仓库靠大家一起维护会越变越好。如果你刚读完教程想动手提第一个 PR，可以直接从下面这些低门槛任务里挑一个认领：

- ⏱️ **不同设备训练耗时实测表**：用你的 Mac（MPS）、NVIDIA 显卡或纯 CPU 跑一遍中文训练，把耗时和 loss 补到实测表里
- 📐 **核心章节张量形状 Mermaid 流程图**：把每一步 `(B, T, d_model)` 的形状变化画成直观流程图，帮新手不再晕维度
- 📚 **更多中文小语料训练案例**：用古诗、武侠小说、中文代码注释等小语料跑通训练并分享生成样例
- 📝 **每章 3 道自测思考题与参考答案**：给前 10 章补上小练习，学完立刻检验掌握程度

👉 查看所有待认领的新手任务：[Good First Issues 列表](https://github.com/l0K1ngg/how-to-train-your-gpt-zh/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)（提交前可以参考 [CONTRIBUTING.md](CONTRIBUTING.md)）。

---

<p align="center">
  <i>「任何讲得足够透彻的技术，都和魔法没有区别。直到你自己亲手把它做出来。」</i>
</p>

<p align="center">
  <sub>⭐ 觉得有用就点个 Star | 🐛 欢迎提 Issue 和 PR | 📖 学习愉快！</sub>
</p>

<p align="center">
  <sub>原作：<a href="https://github.com/raiyanyahya/how-to-train-your-gpt">raiyanyahya/how-to-train-your-gpt</a>（MIT 协议） · 中文改编：<a href="https://github.com/l0K1ngg">@l0K1ngg</a>（<a href="https://space.bilibili.com/20607571">B 站</a>）</sub>
</p>

# 微调：让模型真正有用

这个文件夹讲的是怎么把一个预训练好的语言模型改造成能做特定任务的模型。预训练教会模型语言，微调教会它帮上忙。

## 内容

| 文件 | 主题 |
|---|---|
| [01_what_is_finetuning.md](01_what_is_finetuning.md) | 基本概念。为什么要微调。三种方式：全量、LoRA、QLoRA。 |
| [02_lora_explained.md](02_lora_explained.md) | 深入 LoRA。低秩分解。用简单的话讲清数学。 |
| [03_qlora_explained.md](03_qlora_explained.md) | QLoRA。量化加 LoRA，笔记本上也能跑。 |
| [04_data_preparation.md](04_data_preparation.md) | 指令微调的数据怎么整理。对话模板。 |
| [05_full_finetune.md](05_full_finetune.md) | 全量微调。什么时候用，什么时候别用。 |
| [06_dpo_explained.md](06_dpo_explained.md) | DPO。不用强化学习的偏好优化。 |
| [07_prompt_vs_finetune.md](07_prompt_vs_finetune.md) | 什么时候写提示词就够，什么时候该微调。 |

## 实战 Notebook

| Notebook | 说明 |
|---|---|
| [`notebooks/lora_finetune.ipynb`](notebooks/lora_finetune.ipynb) | 原教程 LoRA 微调实战（已全中文汉化代码注释与输出），用低秩适配器微调小模型 |
| [`notebooks/modelscope_lora_zh.ipynb`](notebooks/modelscope_lora_zh.ipynb) | 【新增】魔搭社区免费 GPU / 本地 CPU 通用的中文 LoRA 指令微调与多轮对话实战，接在 `chinese/train_chinese.py` 之后打通「中文预训练 → 指令微调 → 对话」闭环 |
| [`notebooks/dpo_finetune.ipynb`](notebooks/dpo_finetune.ipynb) | 【新增】极简纯 PyTorch DPO 偏好对齐实战，零重型依赖，CPU 几秒跑完中文偏好数据集，直观看到策略模型 vs 参考模型的 DPO loss 下降与回复偏好变化 |

## 阅读顺序

先看 01 了解全貌。再看 02 弄懂 LoRA，现在几乎所有人都在用它，顺手跑一遍 `lora_finetune.ipynb` 或 `modelscope_lora_zh.ipynb`。03 加上量化，显存更小的卡也能跑。04 讲怎么准备数据。05 讲全量微调。06 讲 DPO，它是 RLHF 的简化替代方案，可以搭配 `dpo_finetune.ipynb` 亲手跑通。07 帮你判断自己的场景该写提示词还是该微调。

---

**上一章：**[第 11 章：术语表](../chapters/11_glossary.md)　**返回：**[首页](../README.md)

---

<sub>本文译自 [How to Train Your GPT](https://github.com/raiyanyahya/how-to-train-your-gpt)（作者 Raiyan Yahya，MIT 协议）；中文 LoRA 与 DPO 实战笔记本为中文版新增内容。</sub>

# 中文分词器实测对比

> 本篇为中文版新增专题，接在 [BPE 分词专题](bpe_tokenization.md) 和 [用中文训练你的 GPT](../chinese/README.md) 之后，把各种中文分词方案放在同一把尺子上量一遍。

## 简单说

模型看不懂汉字，只看得懂整数编号（token ID）。**同一个句子切成多少个 token，直接决定三件大事**：

1. **上下文能装多少字**：同样 128 个 token 的窗口，每字 1.89 token 只能装约 68 字，每字 0.76 token 能装约 168 字，差出 2.5 倍。
2. **推理速度和费用**：自回归生成是一个 token 一个 token 吐的，token 数多一倍，生成慢一倍、API 贵一倍。
3. **嵌入层参数量**：词表不是越大越好——词表 15 万的嵌入矩阵在小模型里会比 Transformer 主体还重。

## 四代中文分词思路对比

### 1. 字级分词（Character-level）
- **做法**：每个汉字、标点单独占一个 ID（常见中文词表约 4,000～8,000）。
- **优点**：实现最简单（10 行 Python 搞定），永远不会把一个汉字劈成「半个乱码字节」，每字严格等于 `1.00` token。
- **缺点**：无法把「人工智能」「中华人民共和国」这种高频词合并成 1 个 token；碰到词表外的生僻字或 emoji 会变成 `<UNK>`。

### 2. 纯 UTF-8 字节级（Byte-level，无合并）
- **做法**：直接把文本转成 UTF-8 字节流（词表固定 256）。
- **优点**：任何语言、任何生僻字、任何 emoji 都零未知词。
- **缺点**：一个常用汉字在 UTF-8 里占 **3 个字节**，序列暴涨 2.5～3 倍，注意力计算量（$O(N^2)$）直接翻 6～9 倍。

### 3. 英文为主的字节级 BPE（如 GPT-2 的 50k 词表）
- **做法**：从 256 个字节起步，在英文语料上学合并规则。
- **问题**：中文在英文语料里太少见，绝大多数汉字没被合并完整，一个字被迫拆成 2～3 个不完整字节 token。在 [chinese/README.md](../chinese/README.md) 的 2000 篇中文维基百科实测中，GPT-2 的平均每字 token 数高达 **1.89**。

### 4. 中文优化 / 大词表字节级 BPE（自训中文 BPE、o200k、Qwen、DeepSeek）
- **做法**：算法和 GPT-2 完全一样（字节级 BPE），只是把训练语料换成大量中文，或把词表扩到 10 万～20 万（例如 Qwen2.5 的 151,665 词表、DeepSeek-V3 的 128,000 词表、OpenAI `o200k_base` 的 200,019 词表）。
- **效果**：常见单字都是 1 个 token，高频双字词、成语、常用短语合并成 1 个 token，每字平均 token 数压到 **0.65～0.76** 左右，同时保留了字节级回退能力（生僻字绝不报错）。

## 亲手跑一遍实测脚本（只需项目已有依赖 `tiktoken`）

下面这段脚本用同一组 149 个字符的中文样本（涵盖古诗、百科、中英混排、日常对话），直接对比 5 种分词方式：

```python
import tiktoken

# 涵盖现代白话、古诗、技术术语、中英混排的中文测试集
SAMPLES = [
    ("古诗", "床前明月光，疑是地上霜。举头望明月，低头思故乡。"),
    ("百科", "人工智能是研究、开发用于模拟、延伸和扩展人的智能的理论、方法、技术及应用系统的一门新的技术科学。"),
    ("中英混排", "使用 PyTorch 从零手写一个支持 RoPE、RMSNorm 和 SwiGLU 的 GPT 模型。"),
    ("日常对话", "今天天气不错，我们下午一起去公园散步顺便喝杯咖啡吧！"),
]

# 1. 字级分词（每个字符 = 1 个 token）
def char_tokenize(text):
    return list(text)

# 2. UTF-8 字节级分词（不合并，每个字节 = 1 个 token）
def byte_tokenize(text):
    return list(text.encode("utf-8"))

# 3. GPT-2 BPE（cl100k 之前的英文主力词表，50,257 词）
gpt2_enc = tiktoken.get_encoding("gpt2")

# 4. GPT-4 / cl100k_base（100,277 词）与 GPT-4o / o200k_base（200,019 词）
cl100k_enc = tiktoken.get_encoding("cl100k_base")
o200k_enc = tiktoken.get_encoding("o200k_base")

tokenizers = [
    ("字级分词 (Char)", lambda s: char_tokenize(s)),
    ("纯字节 (UTF-8)", lambda s: byte_tokenize(s)),
    ("GPT-2 (50k)", lambda s: gpt2_enc.encode(s)),
    ("cl100k (100k)", lambda s: cl100k_enc.encode(s)),
    ("o200k (200k)", lambda s: o200k_enc.encode(s)),
]

all_text = "".join(t for _, t in SAMPLES)
total_chars = len(all_text)

print(f"测试集总字符数：{total_chars}\n")
print(f"{'分词方式':<18} {'总 token 数':>10} {'每字平均 token':>14} {'128 token 能装多少字':>20}")
print("-" * 68)
for name, fn in tokenizers:
    n_tok = len(fn(all_text))
    ratio = n_tok / total_chars
    cap_128 = int(128 / ratio)
    print(f"{name:<18} {n_tok:>10d} {ratio:>14.2f} {cap_128:>18d} 字")

print("\n按句子类型细看（token 数）：")
header = f"{'类型':<10} {'字符数':>6} {'GPT-2':>8} {'cl100k':>8} {'o200k':>8}"
print(header)
print("-" * len(header))
for label, text in SAMPLES:
    print(
        f"{label:<10} {len(text):>6d} "
        f"{len(gpt2_enc.encode(text)):>8d} "
        f"{len(cl100k_enc.encode(text)):>8d} "
        f"{len(o200k_enc.encode(text)):>8d}"
    )
```

在本仓库环境实测结果：

```
测试集总字符数：149

分词方式                总 token 数     每字平均 token      128 token 能装多少字
--------------------------------------------------------------------
字级分词 (Char)               149           1.00                128 字
纯字节 (UTF-8)               377           2.53                 50 字
GPT-2 (50k)               250           1.68                 76 字
cl100k (100k)             158           1.06                120 字
o200k (200k)              101           0.68                188 字

按句子类型细看（token 数）：
类型            字符数    GPT-2   cl100k    o200k
--------------------------------------------
古诗             24       47       34       25
百科             48       97       57       31
中英混排           51       49       31       24
日常对话           26       57       36       21
```

## 结合大语料实测，看清「词表大小」的取舍

再对照 [chinese/README.md](../chinese/README.md) 在 2,000 篇未见过的中文维基百科文章上的大样本统计：

| 分词器 | 词表大小 | 每字平均 token 数 | 嵌入矩阵参数量（按 `d_model=256` 算） |
|---|---:|---:|---:|
| GPT-2（英文词表） | 50,257 | **1.89** | 1,286 万（比 4 层小模型主体还大 3 倍！） |
| 本教程自训中文 BPE | 8,000 | **0.76** | **205 万**（效率接近大模型，体积只有 1/19） |
| Qwen2.5 | 151,665 | **0.73** | 3,883 万（配 7B/72B 大模型很划算，配小模型太重） |

**怎么选？三条经验法则：**
1. **自己从零训几百万～几千万参数的中文小模型**（比如本教程）：在自己的中文语料上训一个 **4,000～16,000 词表的字节级 BPE**（见 `chinese/train_chinese.py`），性价比最高。
2. **中英混排 / 代码居多的场景**：字节级 BPE 天然统一中英文和符号，比纯字级分词强得多（看上面「中英混排」那一行，`o200k` 用 24 个 token 就装下了 51 个字符）。
3. **微调现成开源中文大模型（Qwen / DeepSeek 等）**：**绝对不要随便换分词器**，必须沿用原模型自带的分词器，否则嵌入层的每个 ID 都会错位。

---

**相关阅读：**[BPE 分词原理](bpe_tokenization.md) · [用中文训练你的 GPT](../chinese/README.md) · [权重共享](weight_tying.md)　**返回：**[首页](../README.md)

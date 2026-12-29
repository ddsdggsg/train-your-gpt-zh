# 用中文训练你的 GPT

> 这一章是中文版新增的，原教程里没有。

原教程的模型在英文维基百科上训练，用的是 GPT-2 的分词器，训完只会说英文。你给它一句中文，它只会吐出一堆乱码。这一章做三件事：

1. 在中文维基百科上训练一个**中文分词器**
2. 用它训练和 [main.py](../main.py) **一模一样**的 GPT，模型代码一行不改
3. 让模型用中文续写

全部代码在 [train_chinese.py](train_chinese.py)，大约 200 行，模型、数据集和训练循环都直接从 main.py 导入。

## 先看问题：GPT-2 分词器切中文有多浪费

[第 2 章](../chapters/02_tokenization.md)讲过，GPT-2 的分词器是字节级 BPE：先把文字拆成字节，再按在语料里学到的规则把常见的字节组合合并成一个 token。问题是这些规则是在英文语料上学的。一个汉字用 UTF-8 编码是 3 个字节，GPT-2 很少见到中文，大部分汉字的字节都没被合并过，一个字就要拆成 2 到 3 个 token。

拿「床前明月光，疑是地上霜。」这 12 个字符试一下：

| 分词器 | 词表大小 | 切成几个 token | 切出来的样子 |
|---|---|---|---|
| GPT-2（原教程用的） | 50,257 | 23 | `� � � � � � � � 光 � � …`（大部分是半个字） |
| Qwen2.5 | 151,665 | 11 | `床 前 明 月 光 ， 疑 是 地上 霜 。` |
| 本章训练的中文分词器 | 8,000 | 12 | `床 前 明 月 光 ， 疑 是 地上 �� 。` |

「霜」在我们的语料里出现得少，没被合并，所以还是拆成了字节。这没关系，字节级 BPE 保证任何字都能编码，只是生僻字多占一两个 token。

换成一大段文字统计更准。我用中文维基的 2 万篇文章（约 1500 万字）训练分词器，在另外 2000 篇没见过的文章上统计：

| 分词器 | 词表大小 | 每个字平均几个 token |
|---|---|---|
| GPT-2 | 50,257 | **1.89** |
| Qwen2.5 | 151,665 | 0.73 |
| 本章训练的中文分词器 | 8,000 | 0.76 |

这张表说明两件事：

- 用 GPT-2 分词器训中文，同样 128 个 token 的上下文只能装下约 68 个字；换成中文分词器能装下约 168 个字，是原来的 2.5 倍。
- 我们的分词器词表只有 Qwen 的十九分之一，效率却差不多。词表小，嵌入矩阵就小（本教程的嵌入层和输出层共用一个矩阵，见第 7 章的权重共享）。按默认小模型 d_model=256 算，GPT-2 词表的嵌入矩阵有 50,257 × 256 ≈ 1290 万参数，比 4 层 Transformer 加起来（约 420 万）还大三倍；换成 8000 词表只要约 205 万，整个模型从约 1700 万参数降到约 620 万。

> 为什么不直接用 Qwen 的分词器？可以用，效率最高。但它有 15 万个词，嵌入层和输出层会比模型其他部分加起来还大，小模型训不动，生成速度也慢。自己训一个 8000 词的，正好配本教程这种规模的模型。

## 分词器怎么训

用 Hugging Face 的 `tokenizers` 库，二十几行：

```python
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)  # 先拆成字节，保证什么字都能编码
tok.decoder = decoders.ByteLevel()
trainer = trainers.BpeTrainer(
    vocab_size=8000,                                     # 词表大小
    special_tokens=["<|endoftext|>"],                    # 文章结束符，和原教程一致
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
)
tok.train_from_iterator(texts, trainer)                  # texts 是一个字符串列表
tok.save("tokenizer_zh_8000.json")
```

和第 2 章手写的 BPE 是同一个算法：统计哪两个相邻 token 一起出现得最多，就把它们合并成一个新 token，重复到词表满为止。区别只是语料换成了中文，学到的合并规则就是「中」+「国」、「北」+「京」这种。1500 万字的语料，普通笔记本 CPU 训练不到一分钟。

然后包一层，让它和 main.py 里 `SimpleTokenizer` 的接口一样（`encode`、`decode`、`eos_token_id`、`vocab_size`），原来的 `TextDataset` 就能直接用：

```python
class ChineseTokenizer:
    def __init__(self, tok):
        self.tok = tok
        self.eos_token_id = tok.token_to_id("<|endoftext|>")
    def encode(self, text):
        return self.tok.encode(text).ids
    def decode(self, ids):
        return self.tok.decode(ids)
    @property
    def vocab_size(self):
        return self.tok.get_vocab_size()
```

模型这边只改一个参数：`GPTConfig(vocab_size=8000, ...)`。其余的 RoPE、注意力、SwiGLU、训练循环全都不用动。这也说明了一点：**Transformer 本身不分语言，语言相关的东西全在分词器和数据里。**

## 跑起来

```bash
pip install tokenizers          # 其余依赖和原教程一样

# 没有显卡：约 620 万参数的小模型，CPU 上几分钟到十几分钟
python chinese/train_chinese.py

# 有 NVIDIA 显卡（8GB 显存以上）：约 3800 万参数，训练 5000 步
python chinese/train_chinese.py --size gpu

# 用你自己的语料（txt，一行一段），比如小说、歌词、聊天记录
python chinese/train_chinese.py --text 我的语料.txt --docs 100000
```

脚本默认通过 `hf-mirror.com` 下载中文维基（`pleisto/wikipedia-cn-20230720-filtered`），国内不用额外配置。它会依次打印：语料大小、分词器训练用时、三个分词器的效率对比、训练过程的 loss，最后用「中国的首都」「人工智能是」「长江发源于」「北京大学」四个开头让模型续写。

## 没有显卡？用国内免费 GPU

原教程给的是 Colab 链接，国内打不开。可以用魔搭社区（ModelScope）的免费 Notebook：登录 [modelscope.cn](https://modelscope.cn)，在「我的 Notebook」里启动 GPU 环境（新用户有免费 GPU 时长，额度以官网为准），然后打开 [notebooks/modelscope_train_zh.ipynb](../notebooks/modelscope_train_zh.ipynb) 从上往下运行。下载代码、装依赖、训练、续写都写好了，换成国内源和镜像。

## 训练结果

下面是没有显卡、只用 CPU 的实测（4 核 Intel Xeon 2.3GHz 云服务器，速度和普通笔记本差不多）。默认的 tiny 配置：2 万篇中文维基、8000 词表、624 万参数，分词器训练 35 秒。

| 训练步数 | 用时 | loss |
|---|---|---|
| 1000 步（默认） | 约 7 分钟 | 9.04 → 6.82 |
| 4000 步（`--steps 4000`） | 约 27 分钟 | 9.04 → 后半段在 5.2～6.1 之间 |

![CPU 训练 4000 步的 loss 曲线](loss_cpu_4000.png)

同样的开头，两次的续写（温度 0.8，每次结果会不一样）：

**1000 步**

```
中国的首都。
* 新山
* 王：阿田拉
* 山兰州：圣子州、大田

长江发源于，是中有小和，从三国的五中，该名是白氏的“王西”中。
```

**4000 步**

```
中国的首都大，为中国新国家。
历史
原址
* 广州北县
* 香港文化学院

长江发源于南南东，至西至新县西北，东为南安县、北边省，与上县、上南地区及广宁县等省。
政治
永治十二年（月28日），清平郡为南河，西南临西州，东至
```

怎么看这个结果：

- **学会了中文维基「长什么样」**：列表、「历史」「政治」这样的小标题、年号日期、「××县」「××大学」这种地名和机构名，1000 步时多是碎字，4000 步时已经是成形的词。
- **loss 2000 步后就降不太动了**：小模型容量到头，在 CPU 上继续加步数收益很小。想要通顺的句子，应该换大一点的模型（`--size gpu`，3800 万参数），用下面的魔搭免费 GPU 跑。

所以 CPU 版的意义是：在自己电脑上半小时内，从零看着一个模型从乱码学到「像中文」，把整条训练流程走通。想自己复现，在仓库根目录运行 `python chinese/train_chinese.py --steps 4000` 即可。

## 交互式续写与采样参数对比（`chinese/chat.py`）

训完模型后，不用反复改脚本里的提示词，直接运行交互式采样小工具就能上手玩：

```bash
# 进入命令行交互模式（自动查找 chinese/checkpoints/model_zh_gpu.pt 或 model_zh_tiny.pt）
python chinese/chat.py

# 指定检查点和采样参数，对单句提示词续写
python chinese/chat.py --prompt "中国的首都" --temperature 0.7 --top-k 40 --top-p 0.9 --max-new-tokens 80

# 对比模式：对同一句提示词，并排展示 4 组不同 temperature / top-k / top-p 的续写结果
python chinese/chat.py --prompt "人工智能是" --compare
```

进入交互模式后，还可以随时输入 `/temp 0.6`、`/topk 40`、`/topp 0.9`、`/len 100`、`/compare` 实时切换采样参数，直观感受温度与核采样对生成风格的影响。

如果想进一步把预训练模型变成能多轮问答的中文助手，可以接着跑 [`fine-tuning/notebooks/modelscope_lora_zh.ipynb`](../fine-tuning/notebooks/modelscope_lora_zh.ipynb)。

## 可以接着玩的

- **换语料**：用一本小说训练，看模型能不能学会作者的口吻。古诗词语料训出来的模型会自动押韵吗？
- **改词表大小**：试试 `--vocab 2000` 和 `--vocab 32000`，看每字 token 数和最终 loss 怎么变。
- **加长上下文**：中文分词器让同样的 token 数装下更多字，可以把 `max_seq_len` 调大，看生成的段落是不是更连贯。
- **和英文模型比**：同样大小的模型、同样的步数，中文 loss 和英文 loss 能直接比吗？（提示：不能，因为两边每个 token 代表的信息量不一样，想想为什么。）

---

**返回：**[首页](../README.md)

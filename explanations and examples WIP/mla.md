# 多头潜在注意力（MLA，Multi-Head Latent Attention）

> 本篇为中文版新增专题，聚焦 DeepSeek-V2 / V3 / R1 的核心省显存架构。

## 简单说

标准多头注意力（MHA）在推理时要把每个 token、每个头的 K 和 V 全部存进 KV Cache，上下文一长显存就爆。分组查询注意力（GQA）靠「几个头共用一份 K/V」把缓存砍掉 4～8 倍，但头共享太多会伤表达能力。

DeepSeek 提出的 **MLA（多头潜在注意力）** 换了个思路：**不要直接存又宽又多的 K 和 V，而是先把每个 token 压成一个很短的「压缩包」（低维潜在向量 $c_{KV}$）存进缓存；等到算注意力时，再靠矩阵乘法的结合律，把解压矩阵直接「吸收」到 Q 那边**。结果是：缓存比 GQA 还要小得多，效果却能追平甚至超过标准 MHA。

## 先看痛点：KV Cache 为什么会爆显存

如果你还没看过 [KV 缓存专题](kv_cache.md) 和 [分组查询注意力专题](grouped_query_attention.md)，先记住一件事：推理生成第 4096 个 token 时，模型需要用到前面 4095 个 token 的全部 K 和 V。

以一个 64 层、`d_model = 4096`、`head_dim = 128`（32 个头）、BF16 精度的模型为例，仅**单条** 4096 长度的对话，KV Cache 就要吃掉：

```
标准 MHA（32 个 KV 头）：
  每个 token 存 2 × 4096 = 8192 个数
  64 层 × 4096 token × 8192 × 2 字节 = 4096.0 MB（4 GB！）

GQA-8（8 个 KV 头，4 个 Q 共用 1 组 KV）：
  每个 token 存 2 × 8 × 128 = 2048 个数
  显存 = 1024.0 MB（缩小 4.0 倍）

MLA（DeepSeek-V2/V3 典型配置：d_latent = 512，外加 64 维解耦 RoPE）：
  每个 token 只存 512 + 64 = 576 个数
  显存 = 288.0 MB（缩小 14.2 倍！）
```

线上服务同时要处理几十上百个并发请求（batch size），KV Cache 从 4 GB 降到 288 MB，意味着同一张显卡能撑住十倍以上的并发，或者把上下文窗口拉长十倍。

## 打个比方：快递压缩包 + 直接在目录上查

- **MHA** 像是给每个部门（每个头）单独印一整套厚厚的档案袋（各自的 K 和 V），档案室很快塞满。
- **GQA** 像是让 4 个部门合用同一套档案袋——省了地方，但不同部门只能看一模一样的摘要。
- **MLA** 像是把整份资料压成一张极小的**芯片（潜在向量 $c_{KV}$）**存进档案室；每个部门（每个头）手里握着自己专属的「解码眼镜」（上投影矩阵 $W_{UK}, W_{UV}$）。

到这里你可能会问：「每次查资料都要把芯片解压成完整的 K 和 V，那算力不就白花了，临时显存不也爆了吗？」

这就是 MLA 最漂亮的一步：**矩阵吸收（Matrix Absorption）**。

## 核心数学直觉：矩阵吸收怎么省掉解压

先看标准路径（不吸收）：

1. 压缩：$c_{KV} = x W_{DKV}$（把 `d_model` 压成极小的 `d_latent`，**只缓存 $c_{KV}$**）
2. 解压出 K 和 V：$K = c_{KV} W_{UK}$，$V = c_{KV} W_{UV}$
3. 算注意力分数：$Q K^T = Q (c_{KV} W_{UK})^T = Q W_{UK}^T c_{KV}^T$

盯着最后这个式子看 3 秒钟——矩阵乘法满足**结合律**：

$$Q (c_{KV} W_{UK})^T = (Q W_{UK}^T) c_{KV}^T$$

- 原来：先算 $c_{KV} W_{UK}$，把历史上所有 4096 个 token 的 $c_{KV}$ 全部解压成大矩阵 $K$；
- 吸收后：把 $W_{UK}^T$ **提前乘到当前这 1 个新 token 的 $Q$ 上**，得到 $Q_{\text{absorbed}} = Q W_{UK}^T$，然后直接拿它和缓存里的 $c_{KV}$ 做点积！

**历史上那几千个 token 的缓存，全程不用解压！** 同理，注意力加权求和 $\text{Attn} \cdot (c_{KV} W_{UV}) = (\text{Attn} \cdot c_{KV}) W_{UV}$，也可以先在低维潜在空间里把 $c_{KV}$ 加权合完，最后只乘一次 $W_{UV}$（工程里甚至直接把 $W_{UV}$ 和输出投影 $W_O$ 合并成一个矩阵）。

## 还有一个坑：RoPE 怎么办？

如果你读过 [RoPE 专题](rope.md)，立刻会发现一个冲突：RoPE 是在 $Q$ 和 $K$ 之间插了一个和位置有关的旋转矩阵 $R_{m-n}$。如果直接对 $K = c_{KV} W_{UK}$ 做旋转，位置矩阵夹在 $W_{UK}$ 和 $c_{KV}$ 中间，$W_{UK}$ 就没法越过它被 $Q$ 吸收了！

DeepSeek 的解法非常干脆——**解耦 RoPE（Decoupled RoPE）**：
- 把注意力维度拆成两段：主体是**不加 RoPE 的内容部分（NoPE）**，走上面的低秩压缩 + 矩阵吸收；
- 另外单独留一小段很窄的维度（比如 64 维）专门加 RoPE，所有头共用这份带位置的 Key，一起存进缓存。
- 所以每个 token 最终只需要缓存 `d_latent + d_rope = 512 + 64 = 576` 个数。

## 对比一览：MHA vs GQA vs MLA

| 维度 | MHA | GQA | MLA |
|---|---|---|---|
| KV Cache 存什么 | 每个头独立的 K 和 V | 每组共享的 K 和 V | 一个共享的低维潜在向量 $c_{KV}$ + 小段 RoPE Key |
| 压缩比（相对 MHA） | 1× | 4× ～ 8× | 10× ～ 20×+ |
| 各头表达多样性 | 最高（各头独立） | 中等（组内共享） | 高（每个头有独立上投影 $W_{UK}, W_{UV}$） |
| 工程实现难度 | 简单 | 简单 | 中等（需要解耦 RoPE 与推理吸收算子） |
| 代表模型 | GPT-2 / GPT-3 | LLaMA 3 / Qwen 2.5 | DeepSeek-V2 / V3 / R1 |

## 可运行代码：验证「标准路径」与「矩阵吸收」数学完全等价

下面这段纯 PyTorch 代码实现了极简版 MLA（聚焦核心的无 RoPE 内容部分），并验证两种算出来的结果误差在 float32 机器精度（`1e-7`）以内：

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)

class MinimalMLA(nn.Module):
    """
    极简多头潜在注意力（Multi-Head Latent Attention，DeepSeek-V2/V3 核心思想）：
    1. 训练/标准路径：把输入 x 压缩到极低维潜在向量 c_kv，再通过上投影还原出多头 K、V。
    2. 推理吸收路径（Matrix Absorption）：利用线性代数的结合律，
       把 W_uk 提前乘进 Q，直接用 Q_absorbed 和压缩后的 c_kv 算点积，
       推理时 KV Cache 只需要存 c_kv，不用存展开后的 K 和 V！
    （注：为了突出矩阵吸收原理，这里展示的是无 RoPE 的纯内容部分 NoPE；
     DeepSeek 原论文另外给一小段维度做「解耦 RoPE」来兼容位置编码。）
    """
    def __init__(self, d_model=128, num_heads=8, d_latent=32):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.d_latent = d_latent

        self.w_q = nn.Linear(d_model, d_model, bias=False)
        # 联合低秩压缩：d_model -> d_latent（只存这一份压缩向量进 KV Cache！）
        self.w_dkv = nn.Linear(d_model, d_latent, bias=False)
        # 两个上投影矩阵：从潜在空间还原出多头 K 和 V
        self.w_uk = nn.Linear(d_latent, d_model, bias=False)
        self.w_uv = nn.Linear(d_latent, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

    def forward_standard(self, x):
        """标准路径：先解压出 K、V，再按普通多头注意力计算。"""
        B, T, _ = x.shape
        q = self.w_q(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        c_kv = self.w_dkv(x)  # (B, T, d_latent) —— 这就是 KV Cache 唯一需要存的东西
        k = self.w_uk(c_kv).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.w_uv(c_kv).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = torch.tril(torch.ones(T, T, device=x.device))
        scores = scores.masked_fill(mask == 0, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(B, T, self.d_model)
        return self.w_o(out)

    def forward_absorbed(self, x):
        """推理矩阵吸收路径：不把 c_kv 解压成大 K/V，直接把 W_uk 吸收到 Q，W_uv 吸收到输出。"""
        B, T, _ = x.shape
        q = self.w_q(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        c_kv = self.w_dkv(x)  # (B, T, d_latent)

        # W_uk 形状是 (d_model, d_latent) -> 拆成每个头的 (num_heads, head_dim, d_latent)
        w_uk_heads = self.w_uk.weight.view(self.num_heads, self.head_dim, self.d_latent)
        # 吸收进 Q：(B, H, T, head_dim) @ (H, head_dim, d_latent) -> (B, H, T, d_latent)
        q_absorbed = torch.einsum("bhtd,hdc->bhtc", q, w_uk_heads)

        # 直接拿 q_absorbed 和缓存的 c_kv 点积，完全不构造多头 K！
        scores = torch.einsum("bhtc,bsc->bhts", q_absorbed, c_kv) / math.sqrt(self.head_dim)
        mask = torch.tril(torch.ones(T, T, device=x.device))
        scores = scores.masked_fill(mask == 0, float("-inf"))
        attn = F.softmax(scores, dim=-1)

        # 先在低维潜在空间里加权求和：(B, H, T, S) @ (B, S, d_latent) -> (B, H, T, d_latent)
        latent_out = torch.einsum("bhts,bsc->bhtc", attn, c_kv)
        # 最后再乘 W_uv 还原到各头并过 W_o（实际部署中 W_uv 和 W_o 也能合并）
        w_uv_heads = self.w_uv.weight.view(self.num_heads, self.head_dim, self.d_latent)
        out = torch.einsum("bhtc,hdc->bhtd", latent_out, w_uv_heads)
        out = out.transpose(1, 2).contiguous().view(B, T, self.d_model)
        return self.w_o(out)

# 1. 验证标准路径与矩阵吸收路径在数学上完全等价
mla = MinimalMLA(d_model=128, num_heads=8, d_latent=32)
x = torch.randn(2, 16, 128)
out_std = mla.forward_standard(x)
out_abs = mla.forward_absorbed(x)
max_diff = (out_std - out_abs).abs().max().item()
print(f"标准路径 vs 矩阵吸收路径 最大数值误差：{max_diff:.2e}")

# 2. 对比 MHA / GQA / MLA 在 4096 上下文、64 层、BF16 下的单条样本 KV Cache 显存占用
def kv_cache_mb(layers, seq_len, floats_per_token, bytes_per_elem=2):
    return layers * seq_len * floats_per_token * bytes_per_elem / (1024 ** 2)

layers, seq_len, d_model, head_dim = 64, 4096, 4096, 128
mha_mb = kv_cache_mb(layers, seq_len, 2 * d_model)                      # 32 个 KV 头
gqa8_mb = kv_cache_mb(layers, seq_len, 2 * 8 * head_dim)                # 8 个 KV 头 (GQA-4x)
mla_mb = kv_cache_mb(layers, seq_len, 512 + 64)                         # d_latent=512 + RoPE=64 (DeepSeek-V2/V3 典型值)
print(f"MHA   KV Cache: {mha_mb:7.1f} MB (1.0x)")
print(f"GQA-8 KV Cache: {gqa8_mb:7.1f} MB ({mha_mb / gqa8_mb:.1f}x 压缩)")
print(f"MLA   KV Cache: {mla_mb:7.1f} MB ({mha_mb / mla_mb:.1f}x 压缩)")
```

在本仓库 CPU 环境实测输出：

```
标准路径 vs 矩阵吸收路径 最大数值误差：1.34e-07
MHA   KV Cache:  4096.0 MB (1.0x)
GQA-8 KV Cache:  1024.0 MB (4.0x 压缩)
MLA   KV Cache:   288.0 MB (14.2x 压缩)
```

> 📌 **中文版注**：训练阶段（预填充 Prefill）通常直接走标准路径，因为序列很长时矩阵乘法更规整、更吃 GPU 算力；到了逐 token 生成阶段（Decode），显存带宽才是瓶颈，这时切到「矩阵吸收路径」，就能把 KV Cache 读写量直接压到原来的十几分之一。

---

**相关阅读：**[KV 缓存](kv_cache.md) · [分组查询注意力](grouped_query_attention.md) · [RoPE 旋转位置编码](rope.md)　**返回：**[首页](../README.md)

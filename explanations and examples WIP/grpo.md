# GRPO（组相对策略优化，Group Relative Policy Optimization）

> 本篇为中文版新增专题，拆解 DeepSeekMath / DeepSeek-R1 推理模型后训练的核心算法。

## 简单说

以前用强化学习（PPO）训练大模型，显存里要同时塞下 **4 个模型**：正在训练的策略模型（Policy）、冻结的参考模型（Reference）、打分用的奖励模型（Reward Model），以及一个和策略模型一样大的「裁判预估模型」（Critic / Value Model）。训一个 70B 模型光装这四个模型就快把集群压垮。

**GRPO（组相对策略优化）** 砍掉了最沉重的 Critic 模型：
1. 对同一个问题，让当前模型一口气采样出一**组**回答（比如 $G = 8$ 个或 $16$ 个）；
2. 给这组回答分别打分（数学题、代码题甚至不需要 Reward Model，直接用规则/编译器判对错就行）；
3. **组内自己比高低**：分数高于组平均的回答就是「好榜样」，提高它们的概率；低于组平均的就是「反面教材」，压低它们的概率。

不用 Critic、不用价值网络，显存直接省下一大截，却把 DeepSeek-R1 的长链推理能力训了出来。

## 打个比方：班里不用请专业考官，小组内按平均分排座次

- **PPO** 像是每次小测验，除了老师批卷子（Reward），还得额外雇一位「心理预测专家」（Critic）提前猜每个同学大概能考几分，再用「实际得分 − 专家预测分」作为进步幅度（Advantage）。这位专家本身要花一样多的学费去培养。
- **GRPO** 说：何必请专家？同一道题让同学做 8 遍（采样一组 $G$ 个回答），算出这 8 次的平均分 $\mu$ 和标准差 $\sigma$：

$$A_i = \frac{r_i - \text{mean}(r_1, \dots, r_G)}{\text{std}(r_1, \dots, r_G) + \epsilon}$$

考得比自己这组平均水平好的答案（$A_i > 0$），就多学；比平均水平差的答案（$A_i < 0$），就少学。**组平均分本身就是最便宜、最稳的基线（Baseline）。**

## GRPO 的目标函数拆解

有了组内相对优势 $A_i$，GRPO 的更新公式和 PPO 非常像，只有三块零件：

```
目标 = min( ratio * A_i,  clip(ratio, 1 - eps, 1 + eps) * A_i )  -  beta * KL(pi || pi_ref)
       └──────────────────── 防步子迈太大 ────────────────────┘     └─── 防偏离原模型太远 ───┘
```

1. **重要性采样比值 `ratio = exp(log_pi_new - log_pi_old)`**：衡量新策略相对采样时的旧策略，把某个回答的概率拉高了多少倍。
2. **裁剪 `clip(ratio, 1 - eps, 1 + eps)`**：和 PPO 一样，限制单步更新幅度（常见 `eps = 0.2`），防止一次好成绩让参数飙飞。
3. **KL 惩罚 `beta * KL(pi || pi_ref)`**：DeepSeek 论文里采用无偏非负的 Schulman 近似：
   $$\mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}}) \approx \frac{\pi_{\text{ref}}}{\pi_\theta} - \log \frac{\pi_{\text{ref}}}{\pi_\theta} - 1$$
   注意它直接加在损失函数里，而不是像传统 PPO 那样扣在每一步的 reward 上，实现更干净。

## PPO vs DPO vs GRPO 对比

| 维度 | PPO | DPO | GRPO |
|---|---|---|---|
| 是否需要在线采样（On-policy） | 是 | 否（离线偏好对） | 是（每题采样一组 $G$ 个回答） |
| 需要 Critic（价值模型）吗 | **需要**（显存大户） | 不需要 | **不需要**（组内均值当基线） |
| 需要独立 Reward Model 吗 | 通常需要 | 不需要 | 数学/代码等可验证任务**不需要**（规则判分即可） |
| 最擅长什么 | 通用人类偏好对齐 | 低成本离线风格/安全对齐 | **可验证推理任务**（数学、代码、逻辑、自我反思） |
| 本仓库关联阅读 | — | [06_dpo_explained.md](../fine-tuning/06_dpo_explained.md) / [dpo_finetune.ipynb](../fine-tuning/notebooks/dpo_finetune.ipynb) | 本篇 |

## 可运行代码：纯 PyTorch 极简 GRPO 演示

下面用一个极简「可验证加法任务」（给定 $0\sim 4$ 的两个整数 $a, b$，输出 $a + b$）完整走一遍 GRPO：**组内采样 → 规则判分 → 组内归一化算优势 → Clipped Surrogate + KL 惩罚更新策略**。不需要 Critic，也不需要 Reward Model，CPU 上不到 1 秒跑完：

```python
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(7)

# 极简可验证任务：给定两个 0~4 的整数 (a, b)，预测答案 y = a + b（共 9 个候选动作 0..8）
# 为什么选这个任务：不需要训练 Reward Model，用规则 verifier(a, b, y) 就能 100% 精确打分，
# 这正是 DeepSeek-R1 用 GRPO 训练数学/代码推理模型的核心前提。
class ToyPolicy(nn.Module):
    def __init__(self, num_inputs=25, num_actions=9, hidden=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Embedding(num_inputs, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_actions),
        )

    def forward(self, state_ids):
        return self.net(state_ids)

def verify_reward(a, b, pred):
    return 1.0 if pred == (a + b) else 0.0

policy = ToyPolicy()
ref_policy = copy.deepcopy(policy)
ref_policy.eval()
for p in ref_policy.parameters():
    p.requires_grad = False

optimizer = torch.optim.Adam(policy.parameters(), lr=5e-2)
group_size = 8      # 每个问题组内采样 G=8 个回答
clip_eps = 0.2      # PPO/GRPO 裁剪阈值
beta_kl = 0.04      # KL 惩罚系数

all_states = [(a, b, a * 5 + b) for a in range(5) for b in range(5)]

def evaluate_acc():
    with torch.no_grad():
        s = torch.tensor([sid for _, _, sid in all_states])
        preds = policy(s).argmax(dim=-1).tolist()
        correct = sum(int(p == a + b) for (a, b, _), p in zip(all_states, preds))
        return correct / len(all_states)

print(f"训练前贪心准确率：{evaluate_acc():.1%}")

for step in range(1, 61):
    # 1. 从旧策略（当前策略的 detach 快照）为每个问题采样一组 G 个答案
    states = torch.tensor([sid for _, _, sid in all_states])  # (N,)
    with torch.no_grad():
        old_logits = policy(states)                           # (N, A)
        old_probs = F.softmax(old_logits, dim=-1)
        # 为每个问题采样 G 个动作，形状 (N, G)
        actions = torch.multinomial(old_probs, num_samples=group_size, replacement=True)
        old_log_probs = F.log_softmax(old_logits, dim=-1).gather(1, actions)
        ref_log_probs = F.log_softmax(ref_policy(states), dim=-1).gather(1, actions)

    # 2. 用可验证规则打分（不需要 Reward Model，也不需要 Critic Value Model！）
    rewards = torch.zeros_like(actions, dtype=torch.float32)
    for i, (a, b, _) in enumerate(all_states):
        for g in range(group_size):
            rewards[i, g] = verify_reward(a, b, actions[i, g].item())

    # 3. 组内相对优势（GRPO 的灵魂）：A_i = (r_i - mean(r)) / (std(r) + 1e-8)
    mean_r = rewards.mean(dim=1, keepdim=True)
    std_r = rewards.std(dim=1, keepdim=True)
    advantages = (rewards - mean_r) / (std_r + 1e-8)

    # 4. 计算新策略的对数概率、重要性采样比值、Clipped Surrogate 和 KL 惩罚
    logits = policy(states)
    new_log_probs = F.log_softmax(logits, dim=-1).gather(1, actions)
    ratio = torch.exp(new_log_probs - old_log_probs)
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    surrogate = torch.min(ratio * advantages, clipped_ratio * advantages)

    # DeepSeek-R1 论文里的无偏非负 KL 近似：exp(log_ref - log_pi) - (log_ref - log_pi) - 1
    log_ratio_ref = ref_log_probs - new_log_probs
    kl_penalty = torch.exp(log_ratio_ref) - log_ratio_ref - 1.0

    loss = -(surrogate - beta_kl * kl_penalty).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step in (1, 15, 30, 45, 60):
        print(
            f"  Step {step:>2d}/60 | 平均奖励 = {rewards.mean().item():.3f} "
            f"| KL = {kl_penalty.mean().item():.4f} | 贪心准确率 = {evaluate_acc():.1%}"
        )
```

在本仓库 CPU 环境实测输出：

```
训练前贪心准确率：20.0%
  Step  1/60 | 平均奖励 = 0.125 | KL = 0.0000 | 贪心准确率 = 28.0%
  Step 15/60 | 平均奖励 = 0.880 | KL = 1.2893 | 贪心准确率 = 92.0%
  Step 30/60 | 平均奖励 = 0.950 | KL = 1.2531 | 贪心准确率 = 100.0%
  Step 45/60 | 平均奖励 = 0.995 | KL = 1.2881 | 贪心准确率 = 100.0%
  Step 60/60 | 平均奖励 = 0.990 | KL = 3.7107 | 贪心准确率 = 100.0%
```

> 📌 **中文版注**：真实的大模型推理训练里，每个样本是一整段思维链 + 最终答案（长度几百到几千 token），`new_log_probs` 会对回答里的每个 token 分别算 ratio 和 clip，再把整组 token 取平均。如果某道题太简单（$G$ 个回答全对）或太难（全错），组内所有奖励都一样，`rewards - mean_r = 0`，这道题自然不产生梯度——这也提醒我们在实际配数据时要控制题目难度分布，或者采用后续改进（如 DAPO 的动态采样）过滤掉全对/全错的组。

---

**相关阅读：**[DPO 原理](../fine-tuning/06_dpo_explained.md) · [DPO 纯 PyTorch 实战](../fine-tuning/notebooks/dpo_finetune.ipynb)　**返回：**[首页](../README.md)

"""
中文 GPT 交互式续写与采样对比工具（中文版新增内容）

做什么：加载 chinese/train_chinese.py 训练保存的中文模型检查点，支持在命令行里
        交互式续写，也支持用 --compare 一键对比不同 temperature / top-k / top-p 的生成效果。
为什么：训练完模型后，直接改采样参数对比输出，是理解温度、top-k、top-p 影响最直观的方式。

用法（在仓库根目录运行）：
    python chinese/chat.py                                        # 交互模式（自动找可用检查点）
    python chinese/chat.py --ckpt chinese/checkpoints/model_zh_gpu.pt
    python chinese/chat.py --prompt "中国的首都" --temperature 0.7 --top-k 40 --top-p 0.9
    python chinese/chat.py --prompt "人工智能是" --compare        # 并排对比多种采样参数
"""

import argparse
import os
import sys


# 为什么：复用根目录 main.py 的 GPT 模型架构，以及 chinese/train_chinese.py 的分词器包装
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if HERE not in sys.path:
    sys.path.insert(0, HERE)



DEFAULT_CKPTS = [
    os.path.join(HERE, "checkpoints", "model_zh_gpu.pt"),
    os.path.join(HERE, "checkpoints", "model_zh_tiny.pt"),
]


class SimpleChineseTokenizer:
    """轻量包装 Hugging Face tokenizers 的 JSON 分词器，与 train_chinese.py 接口一致。"""

    def __init__(self, tok_path):
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise SystemExit(
                "缺少依赖 tokenizers，请先安装：\n"
                "    pip install tokenizers"
            ) from exc

        if not os.path.exists(tok_path):
            raise FileNotFoundError(f"找不到分词器文件：{tok_path}")

        self.tok = Tokenizer.from_file(tok_path)
        self.eos_token = "<|endoftext|>"
        self.eos_token_id = self.tok.token_to_id(self.eos_token)

    def encode(self, text):
        return self.tok.encode(text).ids

    def decode(self, ids):
        return self.tok.decode(ids)

    @property
    def vocab_size(self):
        return self.tok.get_vocab_size()


def resolve_checkpoint(ckpt_arg):
    """确定要加载的检查点路径；如果还没训练过，给出清晰友好的提示。"""
    if ckpt_arg:
        if os.path.exists(ckpt_arg):
            return ckpt_arg
        print(f"找不到指定的模型检查点：{ckpt_arg}")
    else:
        for candidate in DEFAULT_CKPTS:
            if os.path.exists(candidate):
                return candidate
        print("还没有找到已训练好的中文模型检查点。")

    print(
        "\n请先运行中文训练脚本生成模型权重：\n"
        "  - 纯 CPU 快速体验（约 7 分钟）：\n"
        "      python chinese/train_chinese.py\n"
        "  - 有 NVIDIA 显卡（8GB+ 显存，效果更好）：\n"
        "      python chinese/train_chinese.py --size gpu\n"
        "  - 或者在魔搭社区免费 GPU 上跑 notebooks/modelscope_train_zh.ipynb\n"
        "\n训练完成后，检查点会保存在 chinese/checkpoints/model_zh_*.pt，"
        "再重新运行本工具即可。"
    )
    sys.exit(1)


def load_model_and_tokenizer(ckpt_path, tokenizer_arg=None, device=None):
    """加载模型权重、配置和对应的中文分词器。"""
    import torch
    from main import GPT, GPTConfig, find_device
    device = device or find_device()
    # 为什么：检查点里保存了自定义的 GPTConfig dataclass，PyTorch 2.6+ 默认 weights_only=True，
    #         这里明确加载本地自训文件，设 weights_only=False 以兼容不同版本。
    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location=device)

    config = ckpt["config"]
    if isinstance(config, dict):
        config = GPTConfig(**config)

    # 优先用命令行指定的分词器；否则读取检查点里记录的路径；若文件被移动过，回退到 chinese/ 目录同名文件
    tok_path = tokenizer_arg or ckpt.get("tokenizer")
    if tok_path and not os.path.exists(tok_path):
        fallback = os.path.join(HERE, os.path.basename(tok_path))
        if os.path.exists(fallback):
            tok_path = fallback
    if not tok_path:
        tok_path = os.path.join(HERE, f"tokenizer_zh_{config.vocab_size}.json")

    tokenizer = SimpleChineseTokenizer(tok_path)
    model = GPT(config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, tokenizer, config, device


def generate_text(model, tokenizer, prompt, device, max_new_tokens=80, temperature=0.8, top_k=50, top_p=None, seed=None):
    """按指定采样参数续写中文文本。"""
    import torch
    if seed is not None:
        torch.manual_seed(seed)

    prompt_ids = tokenizer.encode(prompt)
    if not prompt_ids:
        return ""

    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    # 为什么：temperature 必须大于 0；如果用户传 0，视为接近贪心解码的极小温度
    effective_temp = max(float(temperature), 1e-5)
    effective_top_k = top_k if (top_k is not None and top_k > 0) else None
    effective_top_p = top_p if (top_p is not None and 0.0 < top_p < 1.0) else None

    out = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=effective_temp,
        top_k=effective_top_k,
        top_p=effective_top_p,
    )
    return tokenizer.decode(out[0].tolist())


COMPARE_PRESETS = [
    ("保守 / 接近贪心", dict(temperature=0.3, top_k=20, top_p=None)),
    ("均衡默认",       dict(temperature=0.8, top_k=50, top_p=None)),
    ("核采样（Top-p）", dict(temperature=0.9, top_k=None, top_p=0.9)),
    ("高温度 / 放飞",   dict(temperature=1.3, top_k=50, top_p=0.95)),
]


def run_compare(model, tokenizer, prompt, device, max_new_tokens, seed):
    """对同一句提示词，并排展示多组采样参数的续写效果。"""
    print(f"\n提示词：{prompt}")
    print("=" * 68)
    for idx, (label, params) in enumerate(COMPARE_PRESETS, start=1):
        desc = (
            f"temperature={params['temperature']}, "
            f"top_k={params['top_k']}, top_p={params['top_p']}"
        )
        run_seed = (seed + idx) if seed is not None else None
        text = generate_text(
            model,
            tokenizer,
            prompt,
            device,
            max_new_tokens=max_new_tokens,
            temperature=params["temperature"],
            top_k=params["top_k"],
            top_p=params["top_p"],
            seed=run_seed,
        )
        print(f"[{idx}] {label}（{desc}）")
        print(f"    {text.replace(chr(10), chr(10) + '    ')}")
        print("-" * 68)


def interactive_loop(model, tokenizer, device, args):
    """命令行交互循环，支持随时调整采样参数或切到对比模式。"""
    temp = args.temperature
    top_k = args.top_k
    top_p = args.top_p
    max_new = args.max_new_tokens
    compare_mode = args.compare

    print("\n进入中文交互续写模式（输入 /help 查看命令，输入 /quit 退出）")
    print(f"当前参数：temperature={temp}, top_k={top_k}, top_p={top_p}, max_new_tokens={max_new}, compare={compare_mode}\n")

    while True:
        try:
            prompt = input("你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not prompt:
            continue
        if prompt in ("/quit", "/exit", "exit", "quit"):
            print("再见！")
            break
        if prompt == "/help":
            print(
                "可用命令：\n"
                "  /temp <数值>   调整温度，如 /temp 0.6（越低越保守，越高越有创意）\n"
                "  /topk <整数>   调整 top-k，如 /topk 40（传 0 表示关闭）\n"
                "  /topp <小数>   调整 top-p，如 /topp 0.9（传 1 表示关闭）\n"
                "  /len <整数>    调整最大生成 token 数，如 /len 100\n"
                "  /compare       开关多组采样参数对比模式\n"
                "  /quit          退出\n"
            )
            continue
        if prompt.startswith("/temp "):
            try:
                temp = float(prompt.split(maxsplit=1)[1])
                print(f"已更新 temperature={temp}")
            except ValueError:
                print("格式错误，请输入数字，例如：/temp 0.8")
            continue
        if prompt.startswith("/topk "):
            try:
                val = int(prompt.split(maxsplit=1)[1])
                top_k = val if val > 0 else None
                print(f"已更新 top_k={top_k}")
            except ValueError:
                print("格式错误，请输入整数，例如：/topk 50")
            continue
        if prompt.startswith("/topp "):
            try:
                val = float(prompt.split(maxsplit=1)[1])
                top_p = val if 0.0 < val < 1.0 else None
                print(f"已更新 top_p={top_p}")
            except ValueError:
                print("格式错误，请输入 0~1 之间的小数，例如：/topp 0.9")
            continue
        if prompt.startswith("/len "):
            try:
                max_new = max(1, int(prompt.split(maxsplit=1)[1]))
                print(f"已更新 max_new_tokens={max_new}")
            except ValueError:
                print("格式错误，请输入正整数，例如：/len 80")
            continue
        if prompt == "/compare":
            compare_mode = not compare_mode
            print(f"对比模式已{'开启' if compare_mode else '关闭'}")
            continue

        if compare_mode:
            run_compare(model, tokenizer, prompt, device, max_new, args.seed)
        else:
            text = generate_text(
                model,
                tokenizer,
                prompt,
                device,
                max_new_tokens=max_new,
                temperature=temp,
                top_k=top_k,
                top_p=top_p,
                seed=args.seed,
            )
            print(f"模型> {text}\n")


def build_parser():
    parser = argparse.ArgumentParser(
        description="中文 GPT 交互式续写与采样参数对比工具"
    )
    parser.add_argument(
        "--ckpt",
        default=None,
        help="模型检查点路径（默认自动查找 chinese/checkpoints/model_zh_gpu.pt 或 model_zh_tiny.pt）",
    )
    parser.add_argument(
        "--tokenizer",
        default=None,
        help="分词器 JSON 路径（默认使用检查点内记录的路径）",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="直接传入一句中文提示词并输出续写（不传则进入交互模式）",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="采样温度，越低越保守，越高越发散（默认 0.8）",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=50,
        help="Top-k 采样，只从概率最高的 k 个 token 里抽（传 0 关闭，默认 50）",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=None,
        help="Top-p 核采样，从累计概率达到 p 的最小集合里抽（如 0.9，默认关闭）",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=80,
        help="最多续写多少个新 token（默认 80）",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="对比模式：对同一句提示词，并排展示 4 组不同采样参数的续写结果",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="可选随机种子，方便复现同一次采样结果",
    )
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    ckpt_path = resolve_checkpoint(args.ckpt)
    model, tokenizer, config, device = load_model_and_tokenizer(
        ckpt_path, tokenizer_arg=args.tokenizer
    )
    print(
        f"已加载模型：{ckpt_path}\n"
        f"设备：{device} | 参数量：{model.get_num_params():,} | "
        f"词表大小：{tokenizer.vocab_size:,} | 上下文长度：{config.max_seq_len}"
    )

    if args.prompt:
        if args.compare:
            run_compare(model, tokenizer, args.prompt, device, args.max_new_tokens, args.seed)
        else:
            text = generate_text(
                model,
                tokenizer,
                args.prompt,
                device,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                seed=args.seed,
            )
            print(f"\n提示词：{args.prompt}\n续写结果：{text}")
    else:
        interactive_loop(model, tokenizer, device, args)


if __name__ == "__main__":
    main()

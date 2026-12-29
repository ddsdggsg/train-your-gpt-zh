"""
检查仓库内所有 Markdown 文件中的相对路径链接是否有效。

做什么：遍历仓库里的所有 .md 文件，忽略代码块和外部 http/https/mailto 链接，
        解析相对路径（支持空格、%20 URL 编码、#锚点），验证目标文件或目录存在。
用法：python .github/scripts/check_links.py
"""

import os
import re
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[2]
IGNORE_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__"}

# 匹配 Markdown 链接 [text](target) 和 HTML href="target" / src="target"
MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
HTML_LINK_RE = re.compile(r"""(?:href|src)=["']([^"']+)["']""")
FENCE_RE = re.compile(r"^\s*(```|~~~)")
INLINE_CODE_RE = re.compile(r"`[^`]*`")


def iter_markdown_files(root: Path):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in IGNORE_DIRS]
        for fname in sorted(filenames):
            if fname.lower().endswith(".md"):
                yield Path(dirpath) / fname


def extract_links(md_path: Path):
    """按行提取链接，跳过围栏代码块和行内代码，返回 (行号, 原始链接) 列表。"""
    links = []
    in_fence = False
    text = md_path.read_text(encoding="utf-8")
    for lineno, line in enumerate(text.splitlines(), start=1):
        if FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        cleaned = INLINE_CODE_RE.sub("", line)
        for m in MD_LINK_RE.finditer(cleaned):
            links.append((lineno, m.group(1).strip()))
        for m in HTML_LINK_RE.finditer(cleaned):
            links.append((lineno, m.group(1).strip()))
    return links


def is_external_or_anchor(target: str) -> bool:
    lower = target.lower()
    return (
        not target
        or target.startswith("#")
        or lower.startswith("http://")
        or lower.startswith("https://")
        or lower.startswith("mailto:")
        or lower.startswith("tel:")
        or lower.startswith("data:")
    )


def normalize_target(raw_target: str) -> str:
    target = raw_target.strip()
    if target.startswith("<") and ">" in target:
        target = target[1 : target.index(">")]
    else:
        target = target.split()[0]
    target = target.split("#", 1)[0].split("?", 1)[0]
    return unquote(target)


def main() -> int:
    broken = []
    checked = 0
    md_files = list(iter_markdown_files(ROOT))

    for md_path in md_files:
        for lineno, raw in extract_links(md_path):
            if is_external_or_anchor(raw):
                continue
            rel = normalize_target(raw)
            if not rel:
                continue
            checked += 1
            resolved = (ROOT / rel.lstrip("/")) if rel.startswith("/") else (md_path.parent / rel)
            if not resolved.exists():
                broken.append((md_path.relative_to(ROOT), lineno, raw, rel))

    print(f"已扫描 {len(md_files)} 个 Markdown 文件，检查了 {checked} 条相对路径链接。")
    if broken:
        print(f"\n发现 {len(broken)} 条失效链接：")
        for file_rel, lineno, raw, norm in broken:
            print(f"  - {file_rel}:{lineno} -> {raw}（解析路径：{norm}）")
        return 1

    print("所有相对路径链接均有效！")
    return 0


if __name__ == "__main__":
    sys.exit(main())

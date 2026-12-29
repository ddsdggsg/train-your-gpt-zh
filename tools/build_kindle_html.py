from __future__ import annotations

import base64
import html
import mimetypes
import os
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

import markdown


ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_NAME = os.environ.get("GITHUB_REPOSITORY", "").rsplit("/", 1)[-1] or ROOT.name
OUTPUT = ROOT / "dist" / f"{REPOSITORY_NAME}-kindle.html"

SKIP_NAMES = {
    "contributing.md",
    "license.md",
}

CSS = """
:root { color-scheme: light; }
body {
  font-family: serif;
  font-size: 1em;
  line-height: 1.65;
  max-width: 44em;
  margin: 0 auto;
  padding: 1em;
  color: #111;
  background: #fff;
}
h1, h2, h3, h4 { line-height: 1.3; page-break-after: avoid; }
h1 { font-size: 1.65em; margin-top: 1.6em; }
h2 { font-size: 1.35em; margin-top: 1.5em; }
h3 { font-size: 1.15em; margin-top: 1.3em; }
p, li { orphans: 2; widows: 2; }
pre {
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  border: 1px solid #bbb;
  padding: 0.7em;
  font-size: 0.85em;
  page-break-inside: avoid;
}
code { font-family: monospace; }
blockquote { border-left: 0.2em solid #999; margin-left: 0; padding-left: 1em; }
table { border-collapse: collapse; width: 100%; }
th, td { border: 1px solid #888; padding: 0.3em; }
img { max-width: 100%; height: auto; }
a { color: #111; text-decoration: underline; }
nav { border-bottom: 1px solid #888; padding-bottom: 1em; }
nav li { margin: 0.25em 0; }
hr { border: 0; border-top: 1px solid #aaa; margin: 2em 0; }
"""


def natural_key(path: Path):
    """让 2.md 排在 10.md 前面。"""
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.as_posix())
    ]


def group_key(path: Path):
    rel = path.relative_to(ROOT).as_posix()
    if rel == "README.md":
        return (0, natural_key(path))
    if rel.startswith("chapters/"):
        return (1, natural_key(path))
    if rel.startswith("chinese/"):
        return (2, natural_key(path))
    if rel.startswith("explanations and examples WIP/"):
        return (3, natural_key(path))
    if rel.startswith("fine-tuning/"):
        return (4, natural_key(path))
    return (5, natural_key(path))


def collect_markdown() -> list[Path]:
    files = []
    for path in ROOT.rglob("*.md"):
        rel_parts = path.relative_to(ROOT).parts
        if any(part.startswith(".") for part in rel_parts):
            continue
        if path.name.lower() in SKIP_NAMES:
            continue
        files.append(path)
    return sorted(files, key=group_key)


def slug_for(path: Path) -> str:
    rel = path.relative_to(ROOT).with_suffix("").as_posix()
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", rel).strip("-").lower()
    return "doc-" + (slug or "document")


def title_for(text: str, path: Path) -> str:
    for line in text.splitlines():
        match = re.match(r"^\s*#\s+(.+?)\s*#*\s*$", line)
        if match:
            return match.group(1).strip()
    return path.stem.replace("_", " ").replace("-", " ")


def local_path(source: Path, url: str) -> Path | None:
    parsed = urlsplit(html.unescape(url))
    if parsed.scheme or parsed.netloc or not parsed.path:
        return None

    raw_path = unquote(parsed.path)
    if raw_path.startswith("/"):
        candidate = (ROOT / raw_path.lstrip("/")).resolve()
    else:
        candidate = (source.parent / raw_path).resolve()

    try:
        candidate.relative_to(ROOT)
    except ValueError:
        return None

    return candidate


def update_html_links(fragment: str, source: Path, doc_ids: dict[Path, str]) -> str:
    # 把指向仓库内 Markdown 的链接改成文档内部跳转。
    anchor_pattern = re.compile(
        r'<a\b[^>]*\bhref="([^"]+)"[^>]*>', re.IGNORECASE
    )

    def fix_anchor(match: re.Match) -> str:
        tag = match.group(0)
        target = local_path(source, match.group(1))
        if target and target.suffix.lower() == ".md" and target in doc_ids:
            new_href = "#" + doc_ids[target]
            return re.sub(
                r'\bhref="[^"]+"',
                'href="' + html.escape(new_href, quote=True) + '"',
                tag,
                count=1,
                flags=re.IGNORECASE,
            )
        return tag

    fragment = anchor_pattern.sub(fix_anchor, fragment)

    # 把本地图片编码进 HTML，避免单独依赖图片文件。
    image_pattern = re.compile(
        r'<img\b[^>]*\bsrc="([^"]+)"[^>]*>', re.IGNORECASE
    )

    def fix_image(match: re.Match) -> str:
        tag = match.group(0)
        image_path = local_path(source, match.group(1))
        if not image_path or not image_path.is_file():
            return tag

        mime = mimetypes.guess_type(image_path.name)[0] or "application/octet-stream"
        encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
        data_uri = f"data:{mime};base64,{encoded}"
        return re.sub(
            r'\bsrc="[^"]+"',
            'src="' + data_uri + '"',
            tag,
            count=1,
            flags=re.IGNORECASE,
        )

    return image_pattern.sub(fix_image, fragment)


def main() -> None:
    files = collect_markdown()
    if not files:
        raise SystemExit("没有找到 Markdown 文件。")

    doc_ids = {path.resolve(): slug_for(path) for path in files}

    md = markdown.Markdown(
        extensions=["tables", "fenced_code", "sane_lists"],
        output_format="html5",
    )

    toc_items = []
    sections = []

    for path in files:
        source_text = path.read_text(encoding="utf-8")
        title = title_for(source_text, path)
        doc_id = doc_ids[path.resolve()]

        # 用首个一级标题作为该篇标题，避免正文重复显示。
        body_text = re.sub(
            r"^\s*#\s+.+?\s*#*\s*(?:\n|$)",
            "",
            source_text,
            count=1,
        )

        md.reset()
        fragment = md.convert(body_text)
        fragment = update_html_links(fragment, path.resolve(), doc_ids)

        toc_items.append(
            f'<li><a href="#{html.escape(doc_id, quote=True)}">'
            f"{html.escape(title)}</a></li>"
        )
        sections.append(
            f'<section id="{html.escape(doc_id, quote=True)}">'
            f'<h1>{html.escape(title)}</h1>\n{fragment}\n</section>'
        )

    book_title = html.escape(REPOSITORY_NAME)
    document = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{book_title}</title>
<style>{CSS}</style>
</head>
<body>
<header>
<h1>{book_title}</h1>
<p>Kindle 简化阅读版；目录与正文合并为单个 HTML 文件。</p>
</header>
<nav>
<h2>目录</h2>
<ol>
{''.join(toc_items)}
</ol>
</nav>
<main>
{''.join(sections)}
</main>
</body>
</html>
"""

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(document, encoding="utf-8")
    print(f"已生成：{OUTPUT}")
    print(f"收录 Markdown 文件：{len(files)}")


if __name__ == "__main__":
    main()

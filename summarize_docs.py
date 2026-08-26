#!/usr/bin/env python3
"""Summarize documentation into clean, easy-to-read Markdown bullet points.

Pipeline:
  1. Parse the input document. HTML is cleaned and converted to Markdown with
     BeautifulSoup (scripts, nav, styles stripped). Markdown/text pass through.
  2. A local GGUF model loaded via llama-cpp-python (models live in ~/models/)
     produces a concise bullet-point Markdown summary.

Examples:
  venv/bin/python summarize_docs.py docs/page.html
  venv/bin/python summarize_docs.py README.md --model ~/models/qwen3-4b-instruct-2507-heretic-q6_k.gguf
  venv/bin/python summarize_docs.py docs/api.html --clean-only   # just HTML->MD
  venv/bin/python summarize_docs.py --list-models
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString, Tag

MODELS_DIR = Path(os.path.expanduser("~/models"))
SUMMARY_DIR = Path(os.path.expanduser("~/talkie/summaries"))

# Default model preference (first existing file wins). Instruct-tuned models
# only -- base models (e.g. tinyllama/rwkv) lack a chat template and summarize
# poorly.
DEFAULT_MODEL_PREFERENCE = [
    "gemma-4-e2b-it.Q5_K_M.gguf",
    "qwen3-4b-instruct-2507-heretic-q6_k.gguf",
    "Qwen3.8-4B-Q4_K_M.gguf",
    "amoral-cogito-v1-preview-llama-8B.Q4_K_M.gguf",
]

SKIP_TAGS = {
    "script", "style", "noscript", "head", "nav", "footer", "header",
    "aside", "form", "svg", "iframe", "meta", "link", "noscript",
}
BLOCK_TAGS = {
    "h1", "h2", "h3", "h4", "h5", "h6", "p", "ul", "ol", "pre", "blockquote",
    "table", "div", "section", "article", "main", "body", "html", "hr", "li",
}


# --------------------------------------------------------------------------- #
# HTML -> Markdown
# --------------------------------------------------------------------------- #

def html_to_markdown(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in SKIP_TAGS:
        for el in soup.find_all(tag):
            el.decompose()

    root = soup.body or soup
    raw = _render_block(root).strip()

    # Collapse runs of blank lines and trailing whitespace per line.
    lines: list[str] = []
    prev_blank = False
    for line in raw.splitlines():
        line = line.rstrip()
        blank = line == ""
        if blank and prev_blank:
            continue
        lines.append(line)
        prev_blank = blank
    return "\n".join(lines).strip() + "\n"


def _render_inline(el) -> str:
    if isinstance(el, NavigableString):
        return str(el)
    tag = el.name
    if tag == "br":
        return "\n"
    inner = "".join(_render_inline(c) for c in el.children)
    if tag == "a" and el.get("href"):
        return f"[{inner}]({el.get('href')})"
    if tag in ("b", "strong"):
        return f"**{inner}**"
    if tag in ("i", "em"):
        return f"*{inner}*"
    if tag == "code":
        return f"`{inner}`"
    return inner


def _render_block(el) -> str:
    if isinstance(el, NavigableString):
        return str(el)

    tag = el.name

    if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
        level = int(tag[1])
        text = _render_inline(el).strip()
        return f"{'#' * level} {text}\n\n"

    if tag == "hr":
        return "\n---\n\n"

    if tag in ("p", "blockquote", "li"):
        text = _render_inline(el).strip()
        text = " ".join(text.split())
        if tag == "blockquote":
            return "\n".join(f"> {ln}" for ln in text.splitlines()) + "\n\n"
        if tag == "li":
            return text  # list wrapper adds the marker
        return text + "\n\n"

    if tag == "ul":
        items = []
        for li in el.find_all("li", recursive=False):
            items.append("- " + _render_block(li).strip())
        return "\n".join(items) + "\n\n"

    if tag == "ol":
        items = []
        for i, li in enumerate(el.find_all("li", recursive=False), 1):
            items.append(f"{i}. " + _render_block(li).strip())
        return "\n".join(items) + "\n\n"

    if tag in ("pre", "code"):
        code = el.get_text().strip()
        return f"```\n{code}\n```\n\n"

    if tag == "table":
        return _render_table(el) + "\n\n"

    # Generic container: walk children, separating block vs inline content.
    out: list[str] = []
    buf: list[str] = []
    for child in el.children:
        if isinstance(child, NavigableString):
            buf.append(str(child))
        elif isinstance(child, Tag) and child.name in BLOCK_TAGS:
            if "".join(buf).strip():
                out.append(" ".join("".join(buf).split()) + "\n\n")
                buf = []
            out.append(_render_block(child))
        elif isinstance(child, Tag):
            buf.append(_render_inline(child))
    if "".join(buf).strip():
        out.append(" ".join("".join(buf).split()) + "\n\n")
    return "".join(out)


def _render_table(el) -> str:
    rows = el.find_all("tr")
    if not rows:
        return ""
    cells = [
        [_.get_text().strip() for _ in r.find_all(["th", "td"])] for r in rows
    ]
    width = max((len(r) for r in cells), default=0)
    lines = []
    for i, row in enumerate(cells):
        row = row + [""] * (width - len(row))
        lines.append("| " + " | ".join(row) + " |")
        if i == 0:
            lines.append("| " + " | ".join("---" for _ in range(width)) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Document loading
# --------------------------------------------------------------------------- #

def load_document(path: Path) -> str:
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix.lower() in (".html", ".htm"):
        return html_to_markdown(text)
    return text


# --------------------------------------------------------------------------- #
# Model + summarization
# --------------------------------------------------------------------------- #

def list_models() -> list[Path]:
    if not MODELS_DIR.exists():
        return []
    return sorted(MODELS_DIR.glob("*.gguf"))


def resolve_model(explicit: str | None) -> Path:
    if explicit:
        p = Path(os.path.expanduser(explicit))
        if not p.exists():
            sys.exit(f"Model not found: {p}")
        return p
    for name in DEFAULT_MODEL_PREFERENCE:
        p = MODELS_DIR / name
        if p.exists():
            return p
    found = list_models()
    if not found:
        sys.exit(f"No GGUF models in {MODELS_DIR}; pass --model explicitly.")
    print(f"Using first available model: {found[0].name}", file=sys.stderr)
    return found[0]


def default_summary_path() -> Path:
    date = datetime.now().strftime("%d-%m-%Y")
    base = SUMMARY_DIR / f"{date}-summary.md"
    if not base.exists():
        return base
    i = 2
    while True:
        cand = SUMMARY_DIR / f"{date}-summary-{i}.md"
        if not cand.exists():
            return cand
        i += 1


def summarize(text: str, model_path: Path, n_ctx: int, gpu_layers: int,
              max_tokens: int, temperature: float) -> str:
    from llama_cpp import Llama

    llm = Llama(
        model_path=str(model_path),
        n_ctx=n_ctx,
        n_gpu_layers=gpu_layers,
        verbose=False,
    )

    # Rough token estimate (chars/4) so we don't overflow the context window.
    budget = max(0, n_ctx - max_tokens - 256)
    max_chars = budget * 4
    if len(text) > max_chars:
        text = text[:max_chars] + "\n…[truncated]"

    system = (
        "You are a documentation summarizer. Given source documentation, "
        "produce a clean, easy-to-read Markdown summary. Lead with the purpose "
        "of the document, then use concise bullet points for key ideas, "
        "commands, and concepts. Preserve important commands and code snippets "
        "verbatim. Never invent details absent from the source. Output only "
        "Markdown with no preamble or commentary."
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": "Documentation to summarize:\n\n" + text},
    ]
    resp = llm.create_chat_completion(
        messages=messages, max_tokens=max_tokens, temperature=temperature
    )
    return resp["choices"][0]["message"]["content"].strip()


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize documentation into clean Markdown bullet points "
                    "using a local llama-cpp-python model."
    )
    parser.add_argument("input", nargs="?", type=Path,
                        help="Input document (.html/.htm/.md/.txt/.rst)")
    parser.add_argument("--model", help="Path to a GGUF model (default: auto "
                        "from ~/models/)")
    parser.add_argument("--output", "-o", type=Path,
                        help="Write summary to this file (default: "
                             "~/talkie/summaries/dd-mm-yyyy-summary.md)")
    parser.add_argument("--stdout", action="store_true",
                        help="Print result to stdout instead of writing a file")
    parser.add_argument("--clean-only", action="store_true",
                        help="Only run HTML->Markdown cleaning, skip the LLM")
    parser.add_argument("--list-models", action="store_true",
                        help="List GGUF models in ~/models/ and exit")
    parser.add_argument("--n-ctx", type=int, default=8192,
                        help="Context window size (default: 8192)")
    parser.add_argument("--gpu-layers", type=int, default=0,
                        help="Layers to offload to GPU; 0 = CPU only (default)")
    parser.add_argument("--max-tokens", type=int, default=1024,
                        help="Max summary tokens (default: 1024)")
    parser.add_argument("--temperature", type=float, default=0.2,
                        help="Sampling temperature (default: 0.2)")
    args = parser.parse_args()

    if args.list_models:
        for m in list_models():
            print(m)
        return

    if not args.input:
        parser.error("an input document is required (or use --list-models)")

    cleaned = load_document(args.input)

    if args.clean_only:
        result = cleaned
    else:
        model_path = resolve_model(args.model)
        print(f"Loading model {model_path.name} …", file=sys.stderr)
        result = summarize(
            cleaned, model_path, args.n_ctx, args.gpu_layers,
            args.max_tokens, args.temperature,
        )

    if args.output:
        out_path = args.output
    elif not args.stdout:
        out_path = default_summary_path()
    else:
        out_path = None

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(result, encoding="utf-8")
        print(f"Wrote summary to {out_path}", file=sys.stderr)
    else:
        print(result)


if __name__ == "__main__":
    main()

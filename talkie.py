#!/usr/bin/env python3
"""talkie — unified TUI router for the talkie toolset.

A single curses menu that routes to the project's functions:
  [D] Dictate            -> runs dictation.py (voice -> transcript)
  [S] Summarize docs     -> runs summarize_docs.py in-process, with interactive
                            file + model selection, saving to
                            ~/talkie/summaries/dd-mm-yyyy-summary.md
  [M] List models        -> shows GGUF models in ~/models/
  [Q] Quit

Run with:  venv/bin/python talkie.py
"""

from __future__ import annotations

import contextlib
import curses
import os
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
DICTATE = BASE / "dictation.py"

# Import the summarizer so we can drive its functions in-process.
sys.path.insert(0, str(BASE))
import summarize_docs as sd  # noqa: E402


# --------------------------------------------------------------------------- #
# Low-level curses helpers
# --------------------------------------------------------------------------- #

def _status(stdscr, msg: str) -> None:
    h, w = stdscr.getmaxyx()
    stdscr.erase()
    stdscr.addstr(0, 0, msg[: w - 1])
    stdscr.refresh()


def message(stdscr, msg: str) -> None:
    h, w = stdscr.getmaxyx()
    stdscr.erase()
    stdscr.addstr(0, 0, msg[: w - 1])
    stdscr.addstr(h - 1, 0, "press any key to continue")
    stdscr.refresh()
    stdscr.getch()


def text_input(stdscr, prompt: str) -> str:
    h, w = stdscr.getmaxyx()
    buf = ""
    curses.curs_set(1)
    try:
        while True:
            stdscr.erase()
            stdscr.addstr(0, 0, prompt[: w - 1])
            stdscr.addstr(1, 0, buf[: w - 1])
            stdscr.addstr(h - 1, 0, "Enter confirm | Esc cancel")
            stdscr.move(1, min(len(buf), w - 1))
            stdscr.refresh()
            ch = stdscr.getch()
            if ch in (10, 13):
                return buf.strip()
            if ch == 27:
                return ""
            if ch in (curses.KEY_BACKSPACE, 127, 8):
                buf = buf[:-1]
            elif 32 <= ch < 256:
                buf += chr(ch)
    finally:
        curses.curs_set(0)


def scroll_view(stdscr, title: str, lines: list[str]) -> None:
    h, w = stdscr.getmaxyx()
    top = 0
    while True:
        stdscr.erase()
        stdscr.addstr(0, 0, title[: w - 1])
        stdscr.addstr(1, 0, "-" * (w - 1))
        visible = h - 4
        for i in range(top, min(top + visible, len(lines))):
            line = lines[i]
            if len(line) > w - 1:
                line = line[: w - 1]
            try:
                stdscr.addstr(2 + i - top, 0, line)
            except curses.error:
                pass
        footer = "up/down or pgup/pgdn scroll | q quit"
        try:
            stdscr.addstr(h - 1, 0, footer)
        except curses.error:
            pass
        stdscr.refresh()
        ch = stdscr.getch()
        if ch in (ord("q"), ord("Q")):
            return
        if ch == curses.KEY_DOWN:
            top = min(top + 1, max(0, len(lines) - visible))
        elif ch == curses.KEY_UP:
            top = max(0, top - 1)
        elif ch == curses.KEY_NPAGE:
            top = min(top + visible, max(0, len(lines) - visible))
        elif ch == curses.KEY_PPAGE:
            top = max(0, top - visible)


def choose_from_list(stdscr, title: str, items: list[str]) -> int | None:
    h, w = stdscr.getmaxyx()
    top = 0
    sel = 0
    visible = h - 4
    while True:
        stdscr.erase()
        stdscr.addstr(0, 0, title[: w - 1])
        stdscr.addstr(1, 0, "up/down select | Enter confirm | q cancel")
        for i in range(top, min(top + visible, len(items))):
            marker = ">" if i == sel else " "
            line = items[i]
            if len(line) > w - 3:
                line = line[: w - 3]
            try:
                stdscr.addstr(2 + i - top, 0, f"{marker} {line}")
            except curses.error:
                pass
        stdscr.refresh()
        ch = stdscr.getch()
        if ch in (ord("q"), ord("Q")):
            return None
        if 48 <= ch <= 57:  # digit 0-9: jump straight to that entry
            d = ch - 48
            if d < len(items):
                return d
        if ch == curses.KEY_DOWN:
            sel = min(sel + 1, len(items) - 1)
            if sel >= top + visible:
                top = sel - visible + 1
        elif ch == curses.KEY_UP:
            sel = max(sel - 1, 0)
            if sel < top:
                top = sel
        elif ch in (10, 13):
            return sel


# --------------------------------------------------------------------------- #
# Routed functions
# --------------------------------------------------------------------------- #

def do_dictate(stdscr) -> None:
    _status(stdscr, "Launching dictation… (return here when you quit it)")
    # dictation.py is its own full-screen curses app: drop our screen, run it,
    # then restore the terminal state.
    curses.def_prog_mode()
    curses.endwin()
    try:
        subprocess.run([sys.executable, str(DICTATE)])
    except OSError as exc:
        print(f"Failed to launch dictation: {exc}")
    finally:
        curses.reset_prog_mode()
        stdscr.refresh()


def do_list_models(stdscr) -> None:
    models = sd.list_models()
    lines = [str(m) for m in models] or ["(no models found in ~/models/)"]
    scroll_view(stdscr, "Local GGUF models (~/models/)", lines)


def do_summarize(stdscr) -> None:
    path = text_input(stdscr, "Documentation file to summarize:")
    if not path:
        return
    src = Path(os.path.expanduser(path))
    if not src.exists():
        message(stdscr, f"File not found: {path}")
        return

    models = sd.list_models()
    names = [m.name for m in models]
    items = ["Auto (default preference)"] + names
    idx = choose_from_list(stdscr, "Select model", items)
    if idx is None:
        return
    model_path = sd.resolve_model(None) if idx == 0 else sd.MODELS_DIR / names[idx - 1]

    try:
        _status(stdscr, f"Loading model {model_path.name} …")
        cleaned = sd.load_document(src)
        _status(stdscr, f"Summarizing {src.name} with {model_path.name} …")
        with contextlib.redirect_stderr(open(os.devnull, "w")):
            summary = sd.summarize(
                cleaned, model_path, n_ctx=8192, gpu_layers=0,
                max_tokens=1024, temperature=0.2,
            )
    except Exception as exc:  # noqa: BLE001 - surface any model/load failure
        message(stdscr, f"Summarization failed: {exc}")
        return

    out = sd.default_summary_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(summary, encoding="utf-8")
    scroll_view(stdscr, f"Summary saved to {out}", summary.splitlines())


# --------------------------------------------------------------------------- #
# Main menu
# --------------------------------------------------------------------------- #

def main_menu(stdscr) -> str:
    options = [
        ("D", "Dictate (voice -> transcript)"),
        ("S", "Summarize documentation"),
        ("M", "List local GGUF models"),
        ("Q", "Quit"),
    ]
    while True:
        h, w = stdscr.getmaxyx()
        stdscr.erase()
        stdscr.addstr(0, 0, "talkie — tool router")
        stdscr.addstr(2, 0, "Choose a function:")
        for i, (k, desc) in enumerate(options):
            stdscr.addstr(4 + i, 0, f"  [{k}] {desc}")
        try:
            stdscr.addstr(h - 1, 0, "press the key for a function")
        except curses.error:
            pass
        stdscr.refresh()
        ch = stdscr.getch()
        c = chr(ch).lower() if 0 <= ch < 256 else ""
        if c in ("q", "d", "s", "m"):
            return c


def main(stdscr) -> None:
    curses.curs_set(0)
    while True:
        choice = main_menu(stdscr)
        if choice == "q":
            break
        if choice == "d":
            do_dictate(stdscr)
        elif choice == "s":
            do_summarize(stdscr)
        elif choice == "m":
            do_list_models(stdscr)


if __name__ == "__main__":
    try:
        curses.wrapper(main)
    except KeyboardInterrupt:
        pass

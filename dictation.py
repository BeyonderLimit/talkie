#!/usr/bin/env python3
"""
Offline terminal dictation tool.

Controls:
  r  Start or resume recording
  p  Pause recording
  s  Stop, save transcript, and exit
  q  Quit without saving

Spoken punctuation:
  "comma"          -> ,
  "period"         -> .
  "question mark"  -> ?
  "exclamation mark" -> !
  "colon"          -> :
  "semicolon"      -> ;
  "new line"       -> newline
  "new paragraph"  -> blank line

If a recasepunc punctuation model is configured in config.json
(punctuation_model_path), the transcript is re-cased and punctuated
automatically when you press s to save; the spoken-punctuation mapping above
then only affects the live on-screen text.
"""

from __future__ import annotations

import contextlib
import curses
import importlib.util
import io
import json
import queue
import re
import sys
import textwrap
import time
import warnings
from datetime import datetime
from pathlib import Path
from threading import Event

import sounddevice as sd
from vosk import KaldiRecognizer, Model, SetLogLevel

BASE_DIR = Path(__file__).resolve().parent
CONFIG_FILE = BASE_DIR / "config.json"
OUTPUT_DIR = BASE_DIR / "transcripts"

# Avoid Vosk diagnostic output interfering with the curses screen.
SetLogLevel(-1)

PUNCTUATION_PATTERNS = [
    (r"\bnew paragraph\b", "\n\n"),
    (r"\bnew line\b", "\n"),
    (r"\bquestion mark\b", "?"),
    (r"\bexclamation mark\b", "!"),
    (r"\bexclamation point\b", "!"),
    (r"\bsemicolon\b", ";"),
    (r"\bsemi colon\b", ";"),
    (r"\bcomma\b", ","),
    (r"\bperiod\b", "."),
    (r"\bfull stop\b", "."),
    (r"\bcolon\b", ":"),
]


def load_config() -> dict:
    if not CONFIG_FILE.is_file():
        raise RuntimeError(
            "No config.json found. Run setup first:\n"
            "  python3 setup_dictation.py"
        )

    config = json.loads(CONFIG_FILE.read_text())

    for key in ("device", "samplerate", "model_path"):
        if key not in config:
            raise RuntimeError(f"config.json is missing required key: {key}")

    if not Path(config["model_path"]).is_dir():
        raise RuntimeError(
            "Configured Vosk model directory does not exist:\n"
            f"  {config['model_path']}\n"
            "Run setup_dictation.py again."
        )

    return config


def apply_spoken_punctuation(text: str) -> str:
    """Convert spoken punctuation words to printable punctuation."""
    text = text.strip()

    for pattern, replacement in PUNCTUATION_PATTERNS:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)

    # Remove unwanted whitespace before punctuation.
    text = re.sub(r"\s+([,.;:?!])", r"\1", text)

    # Keep line breaks clean and avoid spaces immediately after a newline.
    text = re.sub(r" *\n *", "\n", text)

    # Collapse ordinary repeated spaces but preserve newlines.
    text = re.sub(r"[ \t]{2,}", " ", text)

    return text.strip()


def append_text(transcript: str, addition: str) -> str:
    """Join finalized recognition segments cleanly."""
    addition = apply_spoken_punctuation(addition)
    if not addition:
        return transcript

    if not transcript:
        return addition

    if addition.startswith((".", ",", ";", ":", "?", "!", "\n")):
        return transcript + addition

    if transcript.endswith("\n"):
        return transcript + addition

    return transcript + " " + addition


def wrapped_lines(text: str, width: int) -> list[str]:
    """Wrap transcript while preserving paragraph/newline structure."""
    lines: list[str] = []

    for paragraph in text.splitlines() or [""]:
        if not paragraph:
            lines.append("")
            continue

        lines.extend(
            textwrap.wrap(
                paragraph,
                width=max(10, width),
                break_long_words=True,
                break_on_hyphens=False,
            )
            or [""]
        )

    return lines


def save_transcript(transcript: str) -> Path:
    OUTPUT_DIR.mkdir(exist_ok=True)

    # Requested format: talk-mm-dd-yyyy-hh-mm.txt
    filename = datetime.now().strftime("talk-%m-%d-%Y-%H-%M.txt")
    output_path = OUTPUT_DIR / filename

    # Avoid overwriting if two recordings stop in the same minute.
    if output_path.exists():
        filename = datetime.now().strftime("talk-%m-%d-%Y-%H-%M-%S.txt")
        output_path = OUTPUT_DIR / filename

    output_path.write_text(transcript.strip() + "\n", encoding="utf-8")
    return output_path


_PUNCTUATION_PREDICTOR: object | None = None


def _load_punctuation_predictor(model_dir: Path):
    """Load the Vosk recasepunc PyTorch model for post-processing.

    recasepunc.py ships inside the model directory and predates the installed
    torch/transformers, so a few compatibility shims are needed:
      - torch.load must run with weights_only=False (torch >= 2.6 defaults to
        True, which rejects the BertTokenizer embedded in the checkpoint).
      - transformers 5.x removed BasicTokenizer/WordpieceTokenizer from
        tokenization_bert, and the checkpoint's tokenizer was saved by running
        recasepunc.py as a script, so its WordpieceTokenizer unpickles from
        "__main__"; both classes are shimmed in place.
      - the checkpoint saves bert.embeddings.position_ids, a buffer current
        transformers no longer persists; load the weights with strict=False.
    The result is cached: loading it is slow (1.3 GB checkpoint, BERT weights).
    Model construction is chatty on stderr, which would corrupt the curses
    screen, so logging is suppressed and stderr is redirected while it runs.
    """
    global _PUNCTUATION_PREDICTOR
    if _PUNCTUATION_PREDICTOR is not None:
        return _PUNCTUATION_PREDICTOR

    checkpoint = model_dir / "checkpoint"
    module_file = model_dir / "recasepunc.py"
    if not checkpoint.is_file() or not module_file.is_file():
        raise RuntimeError(f"Incomplete punctuation model in {model_dir}")

    import torch

    _orig_torch_load = torch.load
    if not getattr(_orig_torch_load, "_talkie_compat", False):

        def torch_load_compat(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return _orig_torch_load(*args, **kwargs)

        torch_load_compat._talkie_compat = True
        torch.load = torch_load_compat

    import transformers.models.bert.tokenization_bert as tokenization_bert

    if not hasattr(tokenization_bert, "BasicTokenizer"):

        class BasicTokenizer:
            def __init__(self, *args, **kwargs):
                pass

        tokenization_bert.BasicTokenizer = BasicTokenizer

    if not hasattr(tokenization_bert, "WordpieceTokenizer"):

        class WordpieceTokenizer:
            def __init__(self, *args, **kwargs):
                pass

        tokenization_bert.WordpieceTokenizer = WordpieceTokenizer

    # The checkpoint's tokenizer was saved by running recasepunc.py as a
    # script, so its WordpieceTokenizer was pickled with module "__main__".
    main_module = sys.modules.get("__main__")
    if main_module is not None:
        if not hasattr(main_module, "BasicTokenizer"):
            main_module.BasicTokenizer = tokenization_bert.BasicTokenizer
        if not hasattr(main_module, "WordpieceTokenizer"):
            main_module.WordpieceTokenizer = tokenization_bert.WordpieceTokenizer

    spec = importlib.util.spec_from_file_location("recasepunc", module_file)
    recasepunc = importlib.util.module_from_spec(spec)
    with warnings.catch_warnings():
        # The module emits \p{...} regex SyntaxWarnings on import.
        warnings.simplefilter("ignore")
        spec.loader.exec_module(recasepunc)

    import torch.nn as nn

    _orig_load_state_dict = nn.Module.load_state_dict

    def load_state_dict_compat(self, state_dict, *args, **kwargs):
        kwargs.setdefault("strict", False)
        return _orig_load_state_dict(self, state_dict, *args, **kwargs)

    # Patch only the freshly loaded recasepunc.Model class.
    recasepunc.Model.load_state_dict = load_state_dict_compat

    import logging

    for name in ("transformers", "huggingface_hub", "urllib3"):
        logging.getLogger(name).setLevel(logging.ERROR)

    with contextlib.redirect_stderr(io.StringIO()):
        predictor = recasepunc.CasePuncPredictor(str(checkpoint), lang="en")

    _PUNCTUATION_PREDICTOR = predictor
    return predictor


def restore_case_punctuation(transcript: str, model_dir: Path) -> str:
    """Re-case and punctuate a raw Vosk transcript with the recasepunc model.

    The model derives capitalization and punctuation from the words alone, so
    any existing punctuation is stripped and each line is processed on its
    own; blank lines (spoken "new paragraph") are preserved.
    """
    predictor = _load_punctuation_predictor(model_dir)
    recased: list[str] = []

    for line in transcript.splitlines():
        line = line.strip()
        if not line:
            recased.append("")
            continue

        line = re.sub(r"[.,;:?!]", " ", line).lower()
        line = re.sub(r"\s+", " ", line).strip()
        if not line:
            recased.append("")
            continue

        tokens = list(enumerate(predictor.tokenize(line)))
        text = ""
        with contextlib.redirect_stderr(io.StringIO()):
            for token, case_label, punc_label in predictor.predict(
                tokens, lambda item: item[1]
            ):
                prediction = predictor.map_punc_label(
                    predictor.map_case_label(token[1], case_label), punc_label
                )
                if token[1][0] == "'" or (len(text) > 0 and text[-1] == "'"):
                    text += prediction
                elif token[1][0] != "#":
                    text += " " + prediction
                else:
                    text += prediction

        text = re.sub(r"\s+([,.;:?!])", r"\1", text).strip()
        recased.append(text)

    return "\n".join(recased)


def run_tui(screen) -> None:
    config = load_config()
    punctuation_model_path = config.get("punctuation_model_path")
    model = Model(config["model_path"])
    recognizer = KaldiRecognizer(model, config["samplerate"])
    recognizer.SetWords(False)

    audio_queue: queue.Queue[bytes] = queue.Queue(maxsize=64)
    accepting_audio = Event()
    accepting_audio.set()

    transcript = ""
    partial = ""
    state = "RECORDING"
    started_at = time.monotonic()
    paused_total = 0.0
    pause_started: float | None = None
    saved_path: Path | None = None
    status_override: str | None = None

    def audio_callback(indata, frames, time_info, status) -> None:
        # Never print from an audio callback: curses owns the terminal.
        if status:
            return

        if not accepting_audio.is_set():
            return

        try:
            audio_queue.put_nowait(bytes(indata))
        except queue.Full:
            # Prefer dropping audio over blocking the realtime callback.
            pass

    def finalize_current_segment() -> None:
        nonlocal transcript, partial
        result = json.loads(recognizer.FinalResult())
        transcript = append_text(transcript, result.get("text", ""))
        partial = ""

    def draw() -> None:
        screen.erase()
        height, width = screen.getmaxyx()
        width = max(20, width)

        if state == "PAUSED":
            elapsed = (pause_started or time.monotonic()) - started_at - paused_total
        else:
            elapsed = time.monotonic() - started_at - paused_total

        minutes, seconds = divmod(int(elapsed), 60)

        title = " Offline Dictation "
        if status_override:
            status = (
                f"Status: {status_override} | Time: {minutes:02d}:{seconds:02d}"
            )
        else:
            status = f"Status: {state} | Time: {minutes:02d}:{seconds:02d}"
        controls = "r=start/resume  p=pause  s=stop+save  q=quit without saving"

        try:
            screen.addnstr(0, 0, title, width - 1, curses.A_BOLD)
            screen.addnstr(1, 0, status, width - 1)
            screen.addnstr(2, 0, controls, width - 1, curses.A_DIM)
            screen.hline(3, 0, "-", width - 1)

            display_text = transcript
            if partial:
                display_text += (" " if display_text else "") + partial

            lines = wrapped_lines(display_text, width - 2)
            usable_height = max(1, height - 5)
            visible = lines[-usable_height:]

            for row, line in enumerate(visible, start=4):
                screen.addnstr(row, 0, line, width - 1)

            if saved_path:
                screen.addnstr(
                    height - 1,
                    0,
                    f"Saved: {saved_path}",
                    width - 1,
                    curses.A_BOLD,
                )

            screen.refresh()
        except curses.error:
            # A very small terminal may not fit every UI element.
            pass

    screen.nodelay(True)
    screen.keypad(True)
    curses.curs_set(0)

    try:
        with sd.RawInputStream(
            samplerate=config["samplerate"],
            blocksize=8000,
            device=config["device"],
            dtype="int16",
            channels=1,
            callback=audio_callback,
        ):
            while state != "STOPPED":
                try:
                    audio = audio_queue.get(timeout=0.08)
                except queue.Empty:
                    audio = None

                if audio is not None and state == "RECORDING":
                    if recognizer.AcceptWaveform(audio):
                        result = json.loads(recognizer.Result())
                        transcript = append_text(transcript, result.get("text", ""))
                        partial = ""
                    else:
                        result = json.loads(recognizer.PartialResult())
                        partial = apply_spoken_punctuation(
                            result.get("partial", "")
                        )

                key = screen.getch()

                if key in (ord("p"), ord("P")) and state == "RECORDING":
                    finalize_current_segment()
                    state = "PAUSED"
                    accepting_audio.clear()
                    pause_started = time.monotonic()

                    # Discard audio captured just before pausing.
                    while not audio_queue.empty():
                        try:
                            audio_queue.get_nowait()
                        except queue.Empty:
                            break

                elif key in (ord("r"), ord("R")) and state == "PAUSED":
                    if pause_started is not None:
                        paused_total += time.monotonic() - pause_started
                    pause_started = None
                    state = "RECORDING"
                    accepting_audio.set()

                elif key in (ord("s"), ord("S")):
                    if state == "RECORDING":
                        finalize_current_segment()

                    if punctuation_model_path:
                        status_override = "Restoring punctuation/capitalization..."
                        draw()
                        try:
                            transcript = restore_case_punctuation(
                                transcript, Path(punctuation_model_path)
                            )
                            status_override = None
                        except Exception:
                            status_override = (
                                "Punctuation restore failed; saving raw text"
                            )
                            draw()
                            time.sleep(1.5)

                    state = "STOPPED"
                    saved_path = save_transcript(transcript)
                    draw()
                    time.sleep(1.5)

                elif key in (ord("q"), ord("Q")):
                    state = "STOPPED"

                draw()

    except Exception as exc:
        raise RuntimeError(f"Audio/dictation error: {exc}") from exc


def main() -> None:
    try:
        curses.wrapper(run_tui)
    except RuntimeError as exc:
        print(f"Error: {exc}")
        raise SystemExit(1)
    except KeyboardInterrupt:
        print("\nStopped without saving.")
        raise SystemExit(130)


if __name__ == "__main__":
    main()
    

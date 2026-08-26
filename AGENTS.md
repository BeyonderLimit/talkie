# AGENTS.md

Offline terminal dictation tool (Vosk speech recognition + curses TUI). Two
standalone Python scripts, no package, no tests, no build system.

## Commands

- Run dictation: `venv/bin/python dictation.py`
- Interactive setup (downloads models, writes `config.json`):
  `venv/bin/python setup_dictation.py`
- Venv: Python 3.14 (homebrew) at `venv/`. NOTE: `setup_dictation.py:255` prints
  `.venv` but the real directory is `venv`.

## Setup / config

- `config.json` is machine-specific (absolute `model_path`, numeric `device`
  index into PortAudio devices) and is untracked. `dictation.py` hard-fails
  without it — run `setup_dictation.py` to generate.
- There is no `requirements.txt`; the venv already has `vosk`, `sounddevice`,
  `numpy` (also `torch`/`pyaudio`, which are unused by this repo — don't assume
  they matter). If the venv is rebuilt: `venv/bin/pip install vosk sounddevice numpy`.
- Vosk models are large downloads into `models/`; `download_model()` skips
  already-installed dirs. Do not modify or delete `models/` (uncommitted).

## Runtime quirks

- `dictation.py` is a curses app: it must run on a real terminal (not piped
  stdin), and it sets `SetLogLevel(-1)` to keep Vosk's stderr off the screen.
- It depends on working audio input (PipeWire/PulseAudio/ALSA + PortAudio).
  `run_tui` wraps all audio/stream errors in `RuntimeError`; `setup_dictation.py`
  prints its own audio-hardware error and exits.
- Transcripts are written to `transcripts/talk-MM-DD-YYYY-HH-MM.txt`
  (`save_transcript`, `dictation.py:151`); timestamps in the future collide only
  within the same minute, hence the `-S` fallback name.
- Spoken punctuation ("comma", "period", "new paragraph", …) is mapped in
  `PUNCTUATION_PATTERNS` (`dictation.py:54`) and applied by
  `apply_spoken_punctuation` — add new spoken words there.

## Recasepunc punctuation model

- Optional, configured via `punctuation_model_path` in `config.json`. It is
  NOT a Vosk model: it's a PyTorch BERT recasing/punctuation model that ships
  its own `recasepunc.py` + `checkpoint` inside the model directory.
- On `s`, `restore_case_punctuation` (`dictation.py:265`) runs the transcript
  through it; it strips existing punctuation, re-cases each line, and preserves
  blank lines. Result is cached in `_PUNCTUATION_PREDICTOR`. `dictation.py`
  never reads this path on startup — only at save time.
- `recasepunc.py` predates the venv's torch/transformers and needs the compat
  shims in `_load_punctuation_predictor` (`dictation.py:170`): `weights_only=False`
  for `torch.load`, `BasicTokenizer`/`WordpieceTokenizer` stubs (checkpoint
  unpickles them from `transformers…tokenization_bert` and `__main__`), and
  `strict=False` for `position_ids`. If you bump torch/transformers, re-test.
- First load downloads `bert-base-uncased` from Hugging Face and takes ~5s
  plus RAM for the 1.3 GB checkpoint; prediction is CPU-only (~0.2 s/short line).
  Failures fall back to saving the raw transcript with an on-screen notice.
  The TUI silences stderr and transformers/hf logging during the load because
  curses owns the terminal.

## Git

- Repo has no commits yet; `config.json`, `models/`, `transcripts/`, `venv/`
  are untracked. `config.json` and `transcripts/` should stay untracked (machine
  config + user output); the root has no `.gitignore`.

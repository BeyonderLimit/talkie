#!/usr/bin/env python3
"""
Interactive initial setup for offline dictation.

Creates:
  config.json
  models/<selected-model-directory>/
  models/vosk-recasepunc-en-0.22/     (optional punctuation model)
"""

from __future__ import annotations

import json
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import sounddevice as sd


BASE_DIR = Path(__file__).resolve().parent
CONFIG_FILE = BASE_DIR / "config.json"
MODELS_DIR = BASE_DIR / "models"


# Vosk speech-recognition models. One of these is required.
MODELS = [
    {
        "id": "small-en-us",
        "label": "English (US), small — recommended for limited resources",
        "directory": "vosk-model-small-en-us-0.15",
        "url": "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip",
    },
    {
        "id": "en-us-lgraph",
        "label": "English (US), larger lgraph model — better accuracy, more resources",
        "directory": "vosk-model-en-us-0.22-lgraph",
        "url": "https://alphacephei.com/vosk/models/vosk-model-en-us-0.22-lgraph.zip",
    },
]


# These are post-processing models, not speech-recognition models.
# They add capitalization and punctuation to the transcript produced by Vosk.
PUNCTUATION_MODELS = [
    {
        "id": "recasepunc-en",
        "label": "English punctuation and capitalization restoration",
        "directory": "vosk-recasepunc-en-0.22",
        "url": "https://alphacephei.com/vosk/models/vosk-recasepunc-en-0.22.zip",
    },
]


def choose(prompt: str, count: int, default: int = 0) -> int:
    """Read a numeric selection, returning a zero-based index."""
    while True:
        raw = input(f"{prompt} [{default + 1}]: ").strip()
        if not raw:
            return default

        try:
            choice = int(raw) - 1
            if 0 <= choice < count:
                return choice
        except ValueError:
            pass

        print(f"Enter a number from 1 to {count}.")


def ask_yes_no(prompt: str, default: bool = True) -> bool:
    """Read a yes/no answer."""
    default_text = "Y/n" if default else "y/N"

    while True:
        raw = input(f"{prompt} [{default_text}]: ").strip().lower()

        if not raw:
            return default
        if raw in {"y", "yes"}:
            return True
        if raw in {"n", "no"}:
            return False

        print("Enter y or n.")


def list_input_devices() -> list[tuple[int, dict]]:
    """Return PortAudio devices with one or more input channels."""
    devices = sd.query_devices()
    default_input = sd.default.device[0]

    found = []
    print("\nAvailable microphone/input devices:\n")

    for index, device in enumerate(devices):
        if device["max_input_channels"] < 1:
            continue

        marker = " (DEFAULT)" if index == default_input else ""
        print(
            f"  {len(found) + 1}. Device {index}: {device['name']}{marker}\n"
            f"     Inputs: {device['max_input_channels']} | "
            f"Default rate: {int(device['default_samplerate'])} Hz"
        )
        found.append((index, device))

    return found


def safe_extract(zip_path: Path, destination: Path) -> None:
    """Extract a ZIP while preventing path traversal."""
    destination = destination.resolve()

    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            target = (destination / member.filename).resolve()

            if destination not in target.parents and target != destination:
                raise RuntimeError(
                    f"Unsafe ZIP member refused: {member.filename}"
                )

        archive.extractall(destination)


def download_model(model: dict) -> Path:
    """Download and unpack a model if it is not already installed."""
    MODELS_DIR.mkdir(exist_ok=True)
    model_path = MODELS_DIR / model["directory"]

    if model_path.is_dir():
        print(f"\nModel already exists: {model_path}")
        return model_path

    print(f"\nDownloading:\n  {model['label']}\n  {model['url']}")
    print("This may take a while. Downloading model archive...")

    with tempfile.TemporaryDirectory() as tmp:
        archive_path = Path(tmp) / "model.zip"

        try:
            urllib.request.urlretrieve(model["url"], archive_path)
        except Exception as exc:
            raise RuntimeError(f"Download failed: {exc}") from exc

        print("Extracting model...")
        safe_extract(archive_path, MODELS_DIR)

    if not model_path.is_dir():
        raise RuntimeError(
            "Archive extracted, but the expected model directory was not found:\n"
            f"  {model_path}"
        )

    print(f"Installed model in: {model_path}")
    return model_path


def choose_punctuation_model() -> dict | None:
    """Optionally select an installed/downloadable punctuation model."""
    print("\nPunctuation models are optional.")
    print("They restore capitalization and punctuation after transcription.")

    if not ask_yes_no("\nInstall/use an English punctuation model?", default=True):
        return None

    print("\nAvailable punctuation models:\n")

    for number, model in enumerate(PUNCTUATION_MODELS, start=1):
        installed = (MODELS_DIR / model["directory"]).is_dir()
        status = " [installed]" if installed else ""
        print(f"  {number}. {model['label']}{status}")

    model_choice = choose(
        "\nSelect a punctuation model",
        len(PUNCTUATION_MODELS),
        default=0,
    )

    return PUNCTUATION_MODELS[model_choice]


def main() -> None:
    print("Offline Dictation Setup")
    print("=" * 24)

    try:
        input_devices = list_input_devices()
    except Exception as exc:
        print(f"\nCould not query audio hardware: {exc}", file=sys.stderr)
        print("Check that PipeWire/PulseAudio/ALSA and PortAudio are working.")
        raise SystemExit(1)

    if not input_devices:
        print("\nNo microphone-capable input devices were found.", file=sys.stderr)
        raise SystemExit(1)

    device_choice = choose(
        "\nSelect a microphone device",
        len(input_devices),
        default=0,
    )
    device_index, device_info = input_devices[device_choice]

    print("\nAvailable dictation models:\n")

    for number, model in enumerate(MODELS, start=1):
        installed = (MODELS_DIR / model["directory"]).is_dir()
        status = " [installed]" if installed else ""
        print(f"  {number}. {model['label']}{status}")

    model_choice = choose("\nSelect a dictation model", len(MODELS), default=0)
    selected_model = MODELS[model_choice]

    try:
        model_path = download_model(selected_model)
    except RuntimeError as exc:
        print(f"\nSetup failed: {exc}", file=sys.stderr)
        raise SystemExit(1)

    selected_punctuation_model = choose_punctuation_model()
    punctuation_model_path: Path | None = None

    if selected_punctuation_model is not None:
        try:
            punctuation_model_path = download_model(selected_punctuation_model)
        except RuntimeError as exc:
            print(f"\nPunctuation-model setup failed: {exc}", file=sys.stderr)
            raise SystemExit(1)

    config = {
        "device": device_index,
        "device_name": device_info["name"],
        "samplerate": int(device_info["default_samplerate"]),
        "model_path": str(model_path),
        "punctuation_model_path": (
            str(punctuation_model_path)
            if punctuation_model_path is not None
            else None
        ),
    }

    CONFIG_FILE.write_text(json.dumps(config, indent=2) + "\n")

    print(f"\nSaved configuration: {CONFIG_FILE}")

    if punctuation_model_path is not None:
        print(f"Punctuation model: {punctuation_model_path}")

    print("\nNext run:")
    print("  source .venv/bin/activate")
    print("  python3 dictation.py")


if __name__ == "__main__":
    main()
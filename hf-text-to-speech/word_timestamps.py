#!/usr/bin/env python3
"""Word-level timestamps for an audio file using whisper_timestamped.

CLI examples:

  uv run python word_timestamps.py output/hello.wav
  uv run python word_timestamps.py output/hello.wav --model small --language en

Output:

  [
    {"word": "This", "start": 0.00, "end": 0.24},
    {"word": "is", "start": 0.24, "end": 0.42}
  ]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

DEFAULT_MODEL = "base"
DEFAULT_LANGUAGE = "en"
DEFAULT_DEVICE = "cpu"
DEFAULT_DOWNLOAD_ROOT = "~/ml-models"


def _load_env() -> None:
    """Load repo-root `.env` (or local `.env`) and expand WHISPER_HOME."""
    here = Path(__file__).resolve().parent
    env_path = here.parent / ".env"
    if not env_path.is_file():
        env_path = here / ".env"
    load_dotenv(env_path)

    if "WHISPER_HOME" in os.environ:
        os.environ["WHISPER_HOME"] = os.path.expanduser(os.environ["WHISPER_HOME"])


def whisper_download_root() -> str:
    """Directory Whisper saves model weights into (`WHISPER_HOME`, else `~/ml-models`)."""
    _load_env()
    root = Path(os.environ.get("WHISPER_HOME", DEFAULT_DOWNLOAD_ROOT)).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    return str(root)


class WordTimestamper:
    """Loads a Whisper model once and transcribes audio files into word timings."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        *,
        language: str | None = DEFAULT_LANGUAGE,
        device: str = DEFAULT_DEVICE,
    ) -> None:
        import whisper_timestamped as whisper

        self._whisper = whisper
        self.language = language
        download_root = whisper_download_root()
        self.model = whisper.load_model(model_name, device=device, download_root=download_root)

    def __call__(
        self,
        audio_path: str | Path,
        *,
        initial_prompt: str | None = None,
    ) -> list[dict[str, Any]]:
        audio = self._whisper.load_audio(str(audio_path))
        result = self._whisper.transcribe(
            self.model,
            audio,
            language=self.language,
            initial_prompt=initial_prompt,
            vad=False,
            verbose=None,
        )
        words: list[dict[str, Any]] = []
        for segment in result.get("segments", []):
            for w in segment.get("words", []):
                text = str(w.get("text", "")).strip()
                if not text:
                    continue
                words.append(
                    {
                        "word": text,
                        "start": round(float(w["start"]), 2),
                        "end": round(float(w["end"]), 2),
                    }
                )
        return words


def get_word_timestamps(
    audio_path: str | Path,
    *,
    model_name: str = DEFAULT_MODEL,
    language: str | None = DEFAULT_LANGUAGE,
    device: str = DEFAULT_DEVICE,
    initial_prompt: str | None = None,
) -> list[dict[str, Any]]:
    """One-shot helper; use `WordTimestamper` directly to reuse the model across files."""
    timestamper = WordTimestamper(model_name, language=language, device=device)
    return timestamper(audio_path, initial_prompt=initial_prompt)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Word-level timestamps via whisper_timestamped.")
    parser.add_argument("audio", type=Path, help="Path to audio file")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Whisper model name (tiny, base, small, ...)")
    parser.add_argument("--language", default=DEFAULT_LANGUAGE, help="Language code; empty to auto-detect")
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    parser.add_argument("--prompt", help="Optional initial prompt (e.g. the expected script)")
    args = parser.parse_args(argv)

    if not args.audio.is_file():
        print(f"ERROR audio not found: {args.audio}", file=sys.stderr, flush=True)
        return 2

    words = get_word_timestamps(
        args.audio,
        model_name=args.model,
        language=args.language or None,
        device=args.device,
        initial_prompt=args.prompt,
    )
    print(json.dumps(words, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

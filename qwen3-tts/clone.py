#!/usr/bin/env python3
"""Clone a reference voice with Qwen3-TTS-12Hz-1.7B-Base.

CLI examples:

  uv run python clone.py clone.example.json
  uv run python clone.py --input '{"ref_audio":"input/ref.wav","ref_text":"Hello.","text":["Hi."],"output_path":"output/"}'

Input JSON:

  {
    "ref_audio": "input/ref.wav",
    "ref_text": "Exact transcript of the reference clip.",
    "text": ["Hello from a cloned voice.", "Second line."],
    "output_path": "output/"
  }

The clone prompt is built once with create_voice_clone_prompt and reused
for every line via voice_clone_prompt.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

LANGUAGE = "English"
MODEL_DIR = "~/ml-models/Qwen3-TTS-12Hz-1.7B-Base"


def _resolve_path(value: str, *, base_dir: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        candidate = (base_dir / path).resolve()
        if candidate.exists():
            return candidate
        path = Path.cwd() / path
    return path.resolve()


def _parse_request(data: Any, *, base_dir: Path) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("input JSON must be an object")

    ref_audio = data.get("ref_audio")
    ref_text = data.get("ref_text")
    texts = data.get("text", data.get("texts"))
    output_path = data.get("output_path") or data.get("path")
    language = data.get("language") or LANGUAGE

    if not ref_audio or not isinstance(ref_audio, str):
        raise ValueError("input needs string 'ref_audio'")
    if ref_text is None or not str(ref_text).strip():
        raise ValueError("input needs non-empty 'ref_text'")
    if texts is None:
        raise ValueError("input needs 'text' as a list of strings")
    if isinstance(texts, str):
        texts = [texts]
    if not isinstance(texts, list) or not texts:
        raise ValueError("'text' must be a non-empty list of strings")
    cleaned: list[str] = []
    for i, item in enumerate(texts):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"text[{i}] must be a non-empty string")
        cleaned.append(item)
    if not output_path or not isinstance(output_path, str):
        raise ValueError("input needs string 'output_path' (directory)")

    ref_path = _resolve_path(ref_audio, base_dir=base_dir)
    if not ref_path.is_file():
        raise ValueError(f"ref_audio not found: {ref_path}")

    return {
        "ref_audio": str(ref_path),
        "ref_text": str(ref_text),
        "texts": cleaned,
        "output_dir": _resolve_path(output_path, base_dir=base_dir),
        "language": str(language),
    }


def _parse_input_arg(raw: str) -> tuple[Any, Path]:
    """Parse clone request from a JSON file path or a JSON string."""
    stripped = raw.lstrip()
    if stripped.startswith("{"):
        return json.loads(raw), Path.cwd()

    path = Path(raw)
    try:
        is_file = path.is_file()
    except OSError:
        is_file = False
    if is_file:
        return json.loads(path.read_text(encoding="utf-8")), path.resolve().parent
    return json.loads(raw), Path.cwd()


def _load_model() -> tuple[Any, str, Any]:
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    import torch
    from qwen_tts import Qwen3TTSModel

    model_path = str(Path(MODEL_DIR).expanduser())
    if torch.backends.mps.is_available():
        device = "mps"
        dtypes = (torch.bfloat16, torch.float32)
    elif torch.cuda.is_available():
        device = "cuda:0"
        dtypes = (torch.bfloat16, torch.float16, torch.float32)
    else:
        device = "cpu"
        dtypes = (torch.float32,)

    last_err: Exception | None = None
    for dtype in dtypes:
        try:
            print(
                f"loading model path={model_path!r} device={device} dtype={dtype}",
                flush=True,
            )
            model = Qwen3TTSModel.from_pretrained(
                model_path,
                device_map=device,
                dtype=dtype,
                attn_implementation="sdpa",
            )
            return model, device, dtype
        except Exception as exc:  # noqa: BLE001 — try the next dtype
            last_err = exc
            print(
                f"WARN load failed dtype={dtype}: {type(exc).__name__}: {exc}",
                flush=True,
            )
    assert last_err is not None
    raise last_err


def clone_from_request(request: dict[str, Any]) -> list[dict[str, Any]]:
    """Build one clone prompt, then synthesize every text line."""
    texts: list[str] = request["texts"]
    output_dir: Path = request["output_dir"]
    language: str = request["language"]
    total = len(texts)

    print(
        f"clone start lines={total} ref_audio={request['ref_audio']!r} "
        f"output_path={output_dir}",
        flush=True,
    )

    load_t0 = time.perf_counter()
    try:
        model, device, dtype = _load_model()
    except Exception as exc:  # noqa: BLE001 — surface load failure on every line
        load_err = f"model load failed: {type(exc).__name__}: {exc}"
        print(f"ERROR {load_err}", flush=True)
        return [
            {
                "index": i,
                "ok": False,
                "text": line,
                "output_path": str(output_dir / f"{i:02d}.wav"),
                "duration_s": None,
                "error": load_err,
            }
            for i, line in enumerate(texts, start=1)
        ]
    print(
        f"model ready in {time.perf_counter() - load_t0:.1f}s "
        f"(device={device}, dtype={dtype})",
        flush=True,
    )

    prompt_t0 = time.perf_counter()
    try:
        print("building voice clone prompt once", flush=True)
        prompt_items = model.create_voice_clone_prompt(
            ref_audio=request["ref_audio"],
            ref_text=request["ref_text"],
        )
    except Exception as exc:  # noqa: BLE001
        prompt_err = f"prompt build failed: {type(exc).__name__}: {exc}"
        print(f"ERROR {prompt_err}", flush=True)
        return [
            {
                "index": i,
                "ok": False,
                "text": line,
                "output_path": str(output_dir / f"{i:02d}.wav"),
                "duration_s": None,
                "error": prompt_err,
            }
            for i, line in enumerate(texts, start=1)
        ]
    print(f"prompt ready in {time.perf_counter() - prompt_t0:.1f}s", flush=True)

    import soundfile as sf

    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for i, line in enumerate(texts, start=1):
        out_path = output_dir / f"{i:02d}.wav"
        preview = line.replace("\n", " ").strip()
        print(
            f"[{i}/{total}] start → {out_path} text: "
            f"{preview[:120]}{'…' if len(preview) > 120 else ''}",
            flush=True,
        )
        t0 = time.perf_counter()
        try:
            wavs, sr = model.generate_voice_clone(
                text=line,
                language=language,
                voice_clone_prompt=prompt_items,
            )
            if not wavs:
                raise RuntimeError("no audio generated")
            audio = wavs[0]
            sf.write(out_path, audio, sr)
            duration_s = float(len(audio)) / float(sr)
            wall_s = time.perf_counter() - t0
            entry = {
                "index": i,
                "ok": True,
                "text": line,
                "output_path": str(out_path),
                "duration_s": round(duration_s, 3),
                "error": None,
            }
            print(
                f"[{i}/{total}] done  → {out_path} "
                f"(audio {duration_s:.2f}s, wall {wall_s:.1f}s)",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001 — continue remaining lines
            wall_s = time.perf_counter() - t0
            err = f"{type(exc).__name__}: {exc}"
            entry = {
                "index": i,
                "ok": False,
                "text": line,
                "output_path": str(out_path),
                "duration_s": None,
                "error": err,
            }
            print(f"[{i}/{total}] FAIL  → {out_path} ({wall_s:.1f}s) {err}", flush=True)
        results.append(entry)

    ok_n = sum(1 for r in results if r["ok"])
    print(f"finished {ok_n}/{total} ok", flush=True)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Clone a reference voice onto a list of texts with Qwen3-TTS.",
    )
    parser.add_argument(
        "input",
        nargs="?",
        help="Path to clone JSON file, or inline JSON object",
    )
    parser.add_argument(
        "--input",
        dest="input_opt",
        help="Same as positional input (path or JSON string)",
    )
    parser.add_argument(
        "--results-json",
        type=Path,
        help="Optional path to write the results list as JSON",
    )
    args = parser.parse_args(argv)

    raw = args.input_opt or args.input
    if not raw:
        parser.error("provide clone JSON file/string as positional arg or --input")

    try:
        data, base_dir = _parse_input_arg(raw)
        request = _parse_request(data, base_dir=base_dir)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR invalid input: {exc}", file=sys.stderr, flush=True)
        return 2

    results = clone_from_request(request)

    if args.results_json is not None:
        args.results_json.parent.mkdir(parents=True, exist_ok=True)
        args.results_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"wrote results: {args.results_json}", flush=True)

    print(json.dumps(results), flush=True)
    return 0 if results and all(r["ok"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

# Qwen3-TTS Voice Clone

Local voice cloning with **[Qwen/Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base)** via the official [`qwen-tts`](https://github.com/QwenLM/Qwen3-TTS) package. Provide a short reference clip plus its transcript, then synthesize new lines in that voice.

This Mac path uses PyTorch **MPS** (`sdpa`, not FlashAttention 2). Weights live under `~/ml-models`.

## What it does

1. **Load model** — `Qwen3TTSModel.from_pretrained("~/ml-models/Qwen3-TTS-12Hz-1.7B-Base")` once on MPS.
2. **Build prompt** — `create_voice_clone_prompt(ref_audio, ref_text)` once.
3. **Clone** — Each string in `text` is synthesized with the shared `voice_clone_prompt` and written as `01.wav`, `02.wav`, … under `output_path`.

## Setup

Uses [uv](https://docs.astral.sh/uv/) for the project environment.

**System dependency:** [SoX](https://sox.sourceforge.net/) (and `ffmpeg` for common audio formats):

```bash
brew install sox ffmpeg
```

Download the official weights:

```bash
huggingface-cli download Qwen/Qwen3-TTS-12Hz-1.7B-Base \
  --local-dir ~/ml-models/Qwen3-TTS-12Hz-1.7B-Base
```

Then:

```bash
cd qwen3-tts
uv sync
```

## CLI clone

```bash
cd qwen3-tts
uv run python clone.py clone.example.json
uv run python clone.py --input '{"ref_audio":"input/ref.wav","ref_text":"Exact transcript.","text":["Hello."],"output_path":"output/"}'
```

Input JSON:

```json
{
  "ref_audio": "input/ref.wav",
  "ref_text": "Exact transcript of the reference clip.",
  "text": [
    "Hello from a cloned voice.",
    "This second line reuses the same cloned voice."
  ],
  "output_path": "output/"
}
```

Optional key: `language` (default `English`). `ref_audio` is a local audio path. Use a clean 3+ second reference clip and the exact transcript for best cloning.

Each result includes the output WAV path and `"duration_s"`. Exit code `0` if all lines succeeded, `1` if any failed, `2` if the input JSON is invalid. The final stdout line is the full results JSON list.

## Dependencies

| Package         | Role                                      |
| --------------- | ----------------------------------------- |
| qwen-tts        | Qwen3-TTS inference and voice clone APIs  |
| torch / torchaudio | Model runtime (MPS on Apple Silicon)   |
| soundfile       | Write WAV output                          |
| huggingface-hub | Download helpers                          |

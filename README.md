# cpu-voice

Speech to text and text to speech on the CPU, with exact word times, in one small command.

**Status:** `transcribe` works. `speak` and `serve` are next.

## What it does

```
$ cpu-voice transcribe note.m4a
{"text": "mister Quilter is the apostle of the middle classes, ...", "seconds": 5.855, "words": [{"word": "mister", "start": 0.24, "end": 0.72}, ...]}
```

Any format ffmpeg reads, any length. Exit code 0; 1 with one sentence on standard error; 2 when the file is not sound; 64 when the command line is wrong. A file that was cut off gives what is left, code 0, and a warning on standard error.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and ffmpeg.

```bash
git clone https://github.com/Parzon/cpu-voice && cd cpu-voice
./check
uv tool install .            # puts cpu-voice on the path
cpu-voice fetch              # 1.1 GB, once
cpu-voice transcribe note.m4a
```

The models go to `~/local-ai/models-cpu/cpu-voice`, or to `$CPU_VOICE_MODELS`.

## How it is built

Python 3.12, ONNX Runtime, numpy. See [docs/architecture.md](docs/architecture.md).

## Licence

MIT for this code. What it uses:

| What | Licence |
|---|---|
| [Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) by NVIDIA, [int8 export](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx) | CC BY 4.0 |
| [Silero VAD](https://github.com/snakers4/silero-vad) | MIT |
| onnx-asr, ONNX Runtime | MIT |
| ffmpeg, started as a separate program | LGPL or GPL, depending on the build |

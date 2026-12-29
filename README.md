# cpu-voice

Speech to text and text to speech on the CPU, with exact word times, in one small command.

**Status:** works; first version of 29 December 2026.

## What it does

```
$ cpu-voice transcribe note.m4a
{"text": "mister Quilter is the apostle of the middle classes, ...", "seconds": 5.855, "words": [{"word": "mister", "start": 0.24, "end": 0.72}, ...]}
```

Any format ffmpeg reads, any length. Exit code 0; 1 with one sentence on standard error; 2 when the file is not sound; 64 when the command line is wrong. A file that was cut off gives what is left, code 0, and a warning on standard error.

```
$ echo "Qwen3.5-4B costs \$0, says Dr. Rao." | cpu-voice speak --out news.wav --timings news.json
$ cat news.json
{"seconds": 3.84, "words": [{"word": "Qwen3.5-4B", "start": 0.05, "end": 1.586}, {"word": "costs", "start": 1.586, "end": 1.898}, ...]}
```

The timed words are the text's own words, each once, in order, as written, whatever they became when read aloud. Voices: `af_heart` (default), `af_bella`, `am_michael`, and with a British accent `bf_emma`, `bm_george`. They are the model's own stock voices; the program has no way to copy a person's voice. A name that is said wrong gets a line in [names.py](src/cpu_voice/names.py).

**Without waiting for the models.** `cpu-voice serve` keeps them in memory, on 127.0.0.1:9961 only. The two commands use it by themselves when it runs, and other programs can ask it directly:

```
$ curl -s --data-binary @note.m4a http://127.0.0.1:9961/transcribe
$ curl -s -d '{"text": "Your next meeting is at half past ten.", "voice": "af_heart"}' http://127.0.0.1:9961/speak > reply.wav
$ curl -s http://127.0.0.1:9961/health
```

`/speak` answers with a WAV file and `X-Seconds`; with `"timings": true` in the request, with JSON that holds the word times and the WAV file in base64. An error is a status and `{"error": "one sentence"}`. It takes at most 5 minutes of sound or 3,000 characters at a time; the commands do longer work themselves. [docs/cpu-voice.service](docs/cpu-voice.service) runs it from the start of the machine.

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
| [Kokoro 82M](https://huggingface.co/hexgrad/Kokoro-82M), [export with durations](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX-timestamped), its voices | Apache 2.0 |
| [misaki](https://github.com/hexgrad/misaki), and the [spelling model](https://huggingface.co/PeterReid/graphemes_to_phonemes_en_us) | Apache 2.0 |
| onnx-asr, ONNX Runtime, spaCy and its `en_core_web_sm` | MIT |
| num2words (misaki needs it) | LGPL |
| numpy | BSD |
| ffmpeg, started as a separate program | LGPL or GPL, depending on the build |

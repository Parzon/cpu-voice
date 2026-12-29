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

The timed words are the text's own words, each once, in order, as written, whatever they became when read aloud. A name that is said wrong gets a line in [names.py](src/cpu_voice/names.py).

**Voices.** `zoey` (default) speaks with the engine Phonon. When Phonon cannot be loaded, `af_heart` of the engine Kokoro speaks and a warning says so; the server names the voice in `X-Voice`. Kokoro also has `af_bella`, `am_michael`, and with a British accent `bf_emma`, `bm_george`. `CPU_VOICE_DEFAULT=af_heart` changes the default, for the commands and the server alike. All are stock voices of their makers; the program has no way to copy a person's voice. Phonon says the same text a little differently each time.

**Without waiting for the models.** `cpu-voice serve` keeps them in memory, on 127.0.0.1:9961 only. The two commands use it by themselves when it runs, and other programs can ask it directly:

```
$ curl -s --data-binary @note.m4a http://127.0.0.1:9961/transcribe
$ curl -s -d '{"text": "Your next meeting is at half past ten.", "voice": "zoey"}' http://127.0.0.1:9961/speak > reply.wav
$ curl -s http://127.0.0.1:9961/health
```

**When an answer is likely**, say so: `/transcribe?expect=yes,no,stop,not+now`, or `transcribe --expect yes,no,stop`. The text stays what was heard, and `"expected"` names the phrase whose sound fits, or null. Name every phrase that means something at that moment, also those that must not be confused with a yes: they compete. "yes", "no" and "stop" in 360 recordings of real people were right in 344 cases as text and in 358 with this; in a second sample, with the finished program, in 354. None was taken for another of the three. But of 420 other single words ("down", "on", "go", ...), 25 were taken for one of them, so a yes that costs something still needs a second look.

`/speak` answers with a WAV file, `X-Seconds` and `X-Voice`; with `"timings": true` in the request, with JSON that holds the word times and the WAV file in base64. An error is a status and `{"error": "one sentence"}`. It takes at most 5 minutes of sound or 3,000 characters at a time; the commands do longer work themselves. [docs/cpu-voice.service](docs/cpu-voice.service) runs it from the start of the machine.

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

## Measured

On 29 December 2026, on a processor with 24 threads of which this uses 8, while other programs kept it half busy.

| What | Result |
|---|---|
| Transcribe 8 minutes of clear read English (LibriSpeech, 73 clips) | 3.3% word errors, 54 times faster than real time |
| Transcribe one hour | 67 s, 1.9 GB of memory at most |
| Speak 717 words, five minutes of news with prices, dates, model names | `zoey` 35 s for 275 s of sound with word times, 0.9 GB; `af_heart` 46 s for 296 s, 1.0 GB |
| Transcribe that sound again and compare | `zoey` 2.7% of the words differ, most of them only in spelling; a few were heard as another word ("design" as "dine", "late" as "laid", "crore" as "curr") |
| 60 sentences of a voice assistant, three times each: one-word answers, prices, times, model names, Indian names (`bench/spoken_back.py`) | `zoey` 2.3% of 1605 words differ; no word left out or invented, every short answer right |
| 780 recordings of one word by real people, with `--expect yes,no,stop` (`bench/real_people.py`) | "no" 150 of 150, "stop" 60 of 60, "yes" 144 of 150; the least sure are "up" 32 and "off" 33 of 60 |
| 400 people from India and South Asia, one read sentence each | 3.9% word errors, counting "ten" and "10" as the same; 8.0% in the stricter count of `bench/real_people.py`, on other speakers |
| Word starts of `speak`, on the same 717 words | `af_heart` against a forced aligner (wav2vec2): 90% within 0.05 s, 99% within 0.09 s, after taking off a constant 0.014 s. `zoey` gets its times from that aligner, which found Kokoro's known word starts within 0.05 s for 90% and 0.08 s for 99% |
| Word starts of `transcribe`, against the times of `speak` | half within 0.05 s, 90% within 0.12 s |
| Command without a server, 3.5 s voice note / 12-word reply | 1.8 s / 0.7 s |
| Server, 3.5 s voice note | 0.17 to 0.21 s; 0.22 s while it also speaks |
| Server, reply of 1 word / 12 words / 19 words | `zoey` 0.08 s / 0.21 s / 0.37 s; `af_heart` needs 0.41 to 0.62 s for the 12 words |
| Memory of the server | 1.5 GB at the start, 3.9 GB at most in a soak under a cap of 5 GB: 8 rounds in 7 minutes, each with 123 recordings of up to 223 s that expected 27 phrases, three at once, and 15 texts spoken meanwhile, most by `zoey`, some by `af_heart`, some with word times. It last grew in round 6 |

## Is it right for your voice?

Recordings of 400 people from India and its neighbours went well (see above), but nobody has tested your voice, your phone and your rooms. One voice note answers that. Read this aloud into the phone, the way you normally talk, and send the file to the server:

> On Tuesday I spoke to Priya about the budget. She wants three quotes before Friday, and the cheapest one so far is forty-two thousand rupees. Please remind me to call the plumber tomorrow morning, move the dentist to the ninth of January, and add milk, onions and coriander to the shopping list. The new model runs on the server in the other room, and it answers in less than a second.

Then `cpu-voice transcribe note.m4a`, and count the wrong words. The text has 71 words: up to three wrong is as good as the measurement above, and more than eight means that another model is worth trying.

## How it is built

Python 3.12, ONNX Runtime, numpy. See [docs/architecture.md](docs/architecture.md).

## Limits

- It speaks English only, and leaves out words in other scripts with a warning. Transcripts are written in English letters whatever is spoken.
- A comma or full stop in a transcript is the model's guess. It does not say who is speaking.
- A single word spoken alone by a Kokoro voice is not always clear, most of all with the British ones: of 20 such words at three noise levels, 98% were heard right from `am_michael`, 93% from `af_heart`, 77% from `bf_emma` and 55% from `bm_george`. In a sentence they are fine. So a computer voice that says one word is a poor test of the listening half.
- Unknown names are pronounced by a small model that gets about one word in six wrong.
- A date like 3/4/2026 is read as the third of April.
- Tried on Linux only. It needs ffmpeg.

## Licence

MIT for this code. What it uses:

| What | Licence |
|---|---|
| [Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) by NVIDIA, [int8 export](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx) | CC BY 4.0 |
| [Silero VAD](https://github.com/snakers4/silero-vad) | MIT |
| [Phonon 31M](https://huggingface.co/gradium/phonon-31m-en) by Gradium | Apache 2.0: LICENSE file and model card. The larger Phonon models are CC BY-NC and not used here |
| The voice Zoey, from [phonon-voices](https://huggingface.co/gradium/phonon-voices) by Gradium | Apache 2.0, stated in the header of its card; there is no licence file, and it does not say how the voice was made |
| [ptts](https://github.com/gradium-ai/xn-ptts), the program that runs Phonon | MIT or Apache 2.0 |
| [wav2vec2-base-960h](https://huggingface.co/facebook/wav2vec2-base-960h) by Facebook, as [ONNX](https://huggingface.co/Xenova/wav2vec2-base-960h) | Apache 2.0; the page of the conversion names that model and no licence of its own |
| [Kokoro 82M](https://huggingface.co/hexgrad/Kokoro-82M), [export with durations](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX-timestamped), its voices | Apache 2.0 |
| [misaki](https://github.com/hexgrad/misaki), and the [spelling model](https://huggingface.co/PeterReid/graphemes_to_phonemes_en_us) | Apache 2.0 |
| onnx-asr, ONNX Runtime, spaCy and its `en_core_web_sm` | MIT |
| num2words (misaki needs it) | LGPL |
| numpy | BSD |
| ffmpeg, started as a separate program | LGPL or GPL, depending on the build |

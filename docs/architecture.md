# Architecture

Four zoom levels (the C4 model). Stop reading when you know enough. Every diagram must be true today.

## Level 1: Context
Other programs on a home server need ears and a voice. This is one small program for both, on the processor, so that the graphics card stays free for the language model.

```mermaid
flowchart LR
  callers([Other programs: voice notes, spoken news, videos])
  voice[cpu-voice]
  hub[(Hugging Face)]

  callers -->|"a sound file, or a text"| voice
  voice -->|"the text or the sound, with the time of every word"| callers
  voice -->|"model files, once, only for the command fetch"| hub
```

What it is not: it never listens to a microphone, keeps no recording and sends nothing anywhere.

## Level 2: Containers

```mermaid
flowchart LR
  caller([Caller]) -->|"file name, or text"| command["cpu-voice transcribe, speak (Python command)"]
  talker([Voice orchestrator]) -->|"HTTP, 127.0.0.1:9961"| server["cpu-voice serve (Python service)"]
  command -->|"short work, when it runs"| server
  command & server -->|"start, read samples from"| ffmpeg["ffmpeg"]
  command & server -->|read| models[("model folder, 1.1 GB")]
```

| Container | Technology | Runs as | Lost if it dies |
|---|---|---|---|
| Command | Python 3.12, ONNX Runtime | one process per call | that call; nothing is left half done |
| Server | the same program, Python's own HTTP server | a systemd user service (`docs/cpu-voice.service`) | the requests of that moment; commands go on without it |
| ffmpeg | installed on the system | a child of either | the same |
| Model folder | files, `~/local-ai/models-cpu/cpu-voice` or `$CPU_VOICE_MODELS` | | fetched again |

## Level 3: Components

```mermaid
flowchart TB
  main["__main__"] --> phrases & remote & server & engines & models & files & sound & speak
  server --> phrases & listen & speak & sound & models
  engines --> models & decode & ears & listen & speak
  engines -->|zoey| phonon & clock
  engines -->|the other voices| phonemes & spelling & mouth
  ears --> listen & english & phrases & expecting
  listen --> decode & pauses & timing & phrases
  expecting --> phrases
  mouth & phonon --> speak
  phonon --> sentences & batches & names & models
  phonemes --> sentences & spelling & batches & names
  speak --> sentences & batches & aligning & sound & timing
  aligning --> sound
  sentences --> reading & names
  reading --> numerals & names
```

(`errors` is used by nearly all and left out of the picture.) Both halves have the same shape: a pure part that decides (`listen`, `speak`), and the engine passed in (`ears`; `phonon` or `mouth`).

| Module | One job | Needs | Pure? |
|---|---|---|---|
| `errors` | What can go wrong, in words for the caller | | yes |
| `timing` | The shape of a word with its time | | yes |
| `models` | Which model files, which version, where; `fetch` them | `errors` | takes the network as a function |
| `decode` | Any file as a stream of samples | `errors` | runs ffmpeg |
| `pauses` | Where a long recording may be cut | | yes |
| `listen` | Sound to words: cut, let the engine hear, one time line | `decode`, `pauses`, `timing`, `phrases` | takes the engine as an argument |
| `phrases` | Phrases a caller expects, and how the model would write them | | yes |
| `expecting` | Which expected phrase the sound was, by probability | `phrases` | yes |
| `english` | Which pieces of words an English transcript may contain | | yes |
| `ears` | The listening engine: Parakeet, kept to English, and Silero | `listen`, `english`, `phrases`, `expecting` | runs models |
| `numerals` | Numbers as words | | yes |
| `names` | The lists: abbreviations, units, names and how to say them | | data |
| `reading` | What one written word sounds like: money, dates, addresses, model names | `numerals`, `names` | yes |
| `sentences` | A text as sentences in which every written word keeps its number | `reading`, `names` | yes |
| `spelling` | Phonemes for a word in no dictionary, by a tiny model in numpy | | reads its model |
| `phonemes` | Phonemes for a sentence, by misaki | `sentences`, `spelling`, `batches`, `names` | runs spaCy |
| `batches` | How much the voice says in one go | | yes |
| `aligning` | When each word of a batch is really heard | `sound` | yes |
| `sound` | Loudness, silence, and whole files | | all but the files |
| `speak` | Text to sound: batches, pauses, loudness, one time line | `sentences`, `batches`, `aligning`, `sound`, `timing` | takes the engine as an argument |
| `phonon` | The speaking engine Phonon, which reads letters | `speak`, `sentences`, `batches`, `names`, `models` | runs a model |
| `clock` | When each letter of a known text is heard, for Phonon | | runs a model; the search is pure |
| `mouth` | The speaking engine Kokoro, which reads phonemes and knows its times | `speak` | runs a model |
| `files` | A file that is whole or not there | | no |
| `engines` | The models put to work, each loaded once; for the command and the server | both halves | no |
| `server` | HTTP on 127.0.0.1: who may ask, how much, how long | `listen`, `speak`, `sound`, `models` | takes the engines as an argument |
| `remote` | Asking a running server | `errors` | no |
| `__main__` | Command line | `remote`, `server`, `engines`, `models`, `files` | no |

## Level 4: Code

**Long recordings.** ffmpeg delivers four seconds at a time. Silero gives each 32 ms a probability that somebody speaks. When 30 s have gathered, they are cut in the middle of the longest pause after the tenth second, and what comes after the cut stays for the next piece. So memory does not grow with the recording, and Parakeet, whose cost grows with the square of the length, gets pieces of 10 to 30 s. A piece in which nobody speaks for three frames in a row is never given to Parakeet, which would otherwise invent a word now and then.

**Exact word times.** `text.split()` numbers the written words, and every step keeps the number: "$3.5" becomes "three point five", then `θɹˈi pˈYnt fˈIv`, then a range of phonemes, then a range of samples. Kokoro says how long each phoneme lasts, 50 ms late, which `mouth` corrects; for Phonon `clock` finds the letters. Both count the silence of a comma to the word before it. So in `aligning`, where the sound itself is silent between two words, the edges of that silence are the times.

**Two engines, one path.** Both get the same words from `sentences`, so numbers, dates and names are read by the same rules. For Kokoro each word becomes phonemes; for Phonon it stays letters, and names it would say wrong are respelled. Then batches, pauses, loudness and word times are the same code. Phonon does not say when it says what: when times are wanted, `clock` looks for the letters of the known text in the sound, on the best way through time.

**Batches.** Kokoro is best with 100 to 200 phonemes and takes at most 510. Whole sentences are put together; only a sentence of more than 400 is cut, at the comma nearest its middle. Each batch loses the silence around it, is brought to the same loudness, and gets the pause that its end calls for.

**An expected phrase.** With `expect=yes,no`, the text is written as always. Then the decoder is asked how probable each phrase is for the same sound, along its best way through time, and the best phrase is given as `expected` when the written text is at most 7 times likelier. Only speech of up to three seconds is compared. The sound goes through the large part of the model once, so this costs about 20 ms.

**A request to the server** passes these gates in order: the Host is this machine and there is no Origin (403), the path exists (404), one of two places is free within 20 s (503), the length is given and small enough (411, 413), it is sound or JSON (415, 400), there is something to say (422). Between pieces of work the clock is checked (60 s, 503). Every failure is `{"error": "one sentence"}`, and the log gets one line without a word of what was said.

## Across all levels
- **Where state lives.** Only in the model folder, and only `models` writes there: under another name first, renamed when the fingerprint is right. The files a caller asks for are written the same way by `sound`.
- **What comes in from outside.** Sound files from anywhere, read by ffmpeg, which may open local files but no network address. What was said is text for the caller, never an instruction. The server keeps a recording only while it is transcribed, in a temporary file.
- **When the power goes.** A half fetched model continues where it stopped. A spoken file is there whole or not at all; at worst a hidden `.part` file stays behind.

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
  caller([Caller]) -->|"file name, or text"| program["cpu-voice (Python command)"]
  program -->|"starts, reads samples from"| ffmpeg["ffmpeg"]
  program -->|reads| models[("model folder, 1.1 GB")]
```

| Container | Technology | Runs as | Lost if it dies |
|---|---|---|---|
| cpu-voice | Python 3.12, ONNX Runtime | a command, one process per call | that call; nothing is left half done |
| ffmpeg | installed on the system | a child of cpu-voice | the same |
| Model folder | files, `~/local-ai/models-cpu/cpu-voice` or `$CPU_VOICE_MODELS` | | fetched again |

## Level 3: Components

```mermaid
flowchart TB
  main["__main__"] --> models & decode & ears & listen & phonemes & mouth & speak & sound
  ears --> listen
  listen --> decode & pauses & timing
  mouth --> speak
  phonemes --> sentences & spelling & batches & names
  speak --> sentences & batches & aligning & sound & timing
  aligning --> sound
  sentences --> reading & names
  reading --> numerals & names
```

Both halves have the same shape: a pure part that decides (`listen`, `speak`), and the engine passed in (`ears`, `mouth`).

| Module | One job | Needs | Pure? |
|---|---|---|---|
| `errors` | What can go wrong, in words for the caller | | yes |
| `timing` | The shape of a word with its time | | yes |
| `models` | Which model files, which version, where; `fetch` them | `errors` | takes the network as a function |
| `decode` | Any file as a stream of samples | `errors` | runs ffmpeg |
| `pauses` | Where a long recording may be cut | | yes |
| `listen` | Sound to words: cut, let the engine hear, one time line | `decode`, `pauses`, `timing` | takes the engine as an argument |
| `ears` | The listening engine: Parakeet and Silero | `listen` | runs models |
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
| `mouth` | The speaking engine: Kokoro | `speak` | runs a model |
| `__main__` | Command line | all | no |

## Level 4: Code

**Long recordings.** ffmpeg delivers four seconds at a time. Silero gives each 32 ms a probability that somebody speaks. When 30 s have gathered, they are cut in the middle of the longest pause after the tenth second, and what comes after the cut stays for the next piece. So memory does not grow with the recording, and Parakeet, whose cost grows with the square of the length, gets pieces of 10 to 30 s. A piece in which nobody speaks for three frames in a row is never given to Parakeet, which would otherwise invent a word now and then.

**Exact word times.** `text.split()` numbers the written words, and every step keeps the number: "$3.5" becomes "three point five", then `θɹˈi pˈYnt fˈIv`, then a range of phonemes, then a range of samples. Kokoro says how long each phoneme lasts, 50 ms late and with the silence of a comma counted to the word before it. So `aligning` moves the places, and where the sound itself is silent between two words, the edges of that silence are the times.

**Batches.** Kokoro is best with 100 to 200 phonemes and takes at most 510. Whole sentences are put together; only a sentence of more than 400 is cut, at the comma nearest its middle. Each batch loses the silence around it, is brought to the same loudness, and gets the pause that its end calls for.

## Across all levels
- **Where state lives.** Only in the model folder, and only `models` writes there: under another name first, renamed when the fingerprint is right. The files a caller asks for are written the same way by `sound`.
- **What comes in from outside.** Sound files from anywhere, read by ffmpeg, which may open local files but no network address. What was said is text for the caller, never an instruction.
- **When the power goes.** A half fetched model continues where it stopped. A spoken file is there whole or not at all; at worst a hidden `.part` file stays behind.

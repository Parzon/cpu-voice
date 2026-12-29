# Architecture

Four zoom levels (the C4 model). Stop reading when you know enough. Every diagram must be true today.

## Level 1: Context
Other programs on a home server need ears and a voice. This is one small program for both, on the processor, so that the graphics card stays free for the language model.

```mermaid
flowchart LR
  callers([Other programs: voice notes, spoken news, videos])
  voice[cpu-voice]
  hub[(Hugging Face)]

  callers -->|"a sound file"| voice
  voice -->|"text, with the time of every word"| callers
  voice -->|"model files, once, only for the command fetch"| hub
```

What it is not: it never listens to a microphone, keeps no recording and sends nothing anywhere.

## Level 2: Containers

```mermaid
flowchart LR
  caller([Caller]) -->|"file name"| program["cpu-voice (Python command)"]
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
  main["__main__"] --> decode & ears & listen & models
  ears --> listen
  listen --> decode & pauses & timing
  decode & models --> errors
```

| Module | One job | Needs | Pure? |
|---|---|---|---|
| `errors` | What can go wrong, in words for the caller | | yes |
| `timing` | The shape of a word with its time | | yes |
| `models` | Which model files, which version, where; `fetch` them | `errors` | takes the network as a function |
| `decode` | Any file as a stream of samples | `errors` | runs ffmpeg |
| `pauses` | Where a long recording may be cut | | yes |
| `listen` | Sound to words: cut, let the engine hear, one time line | `decode`, `pauses`, `timing` | takes the engine as an argument |
| `ears` | The engine: Parakeet and Silero | `listen` | runs models |
| `__main__` | Command line | all | no |

## Level 4: Code

**Long recordings.** ffmpeg delivers four seconds at a time. Silero gives each 32 ms a probability that somebody speaks. When 30 s have gathered, they are cut in the middle of the longest pause after the tenth second, and what comes after the cut stays for the next piece. So memory does not grow with the recording, and Parakeet, whose cost grows with the square of the length, gets pieces of 10 to 30 s. A piece in which nobody speaks for three frames in a row is never given to Parakeet, which would otherwise invent a word now and then.

## Across all levels
- **Where state lives.** Only in the model folder, and only `models` writes there: under another name first, renamed when the fingerprint is right.
- **What comes in from outside.** Sound files from anywhere, read by ffmpeg, which may open local files but no network address. What was said is text for the caller, never an instruction.
- **When the power goes.** A half fetched model continues where it stopped.

# Changelog

What changed for someone using this. Newest first.

## Unreleased
- `expect` no longer takes gigabytes: a word in a long silence made the server grow until it was killed.
- `expect=yes,no,stop` for `/transcribe` and `--expect` for the command: says which likely phrase a short sound was.
- Half the processor time for the same speed: waiting threads sleep.
- Transcripts hold English letters only: "stop" is no longer written as "Стоп", and "<unk>" never appears.
- Transcribed words no longer begin or end in the silence beside them.
- `transcribe`: text and word times from any sound or video file, of any length.
- `speak`: a WAV file from a text, with the time of every written word.
- `serve`: the models stay in memory, for answers within a second; the commands use it when it runs.
- `fetch`: the models, pinned and checked.

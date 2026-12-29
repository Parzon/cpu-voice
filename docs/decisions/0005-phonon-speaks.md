# 5. Phonon speaks, and Kokoro is its fallback

**Situation.** The owner did not like any of Kokoro's voices in the voice assistant. He chose Zoey, a voice of Phonon 31M (Gradium, Apache 2.0), by ear from samples.

**Choice.** Phonon beside Kokoro, chosen by the name of the voice; `zoey` is the default. It runs on the processor through `ptts`, a compiled library that needs only numpy. If it cannot be loaded, `af_heart` speaks, so that a damaged file or an old processor never makes the assistant silent.

**Our reading rules stay.** Phonon can read numbers itself. On 60 sentences of the assistant, 43 came back word for word with its own rules and 46 with ours, and the word times need to know what is said anyway. Its own rules are switched off, or they would read everything twice.

**Word times** come from a letter model (wav2vec2, 95 MB) that is loaded when somebody asks for times. The assistant does not ask, so it does not wait for it.

**Price.** One more engine to keep working, 160 MB of files, and speech that is not the same twice, so tests compare words and not sounds. Every sound is still made whole before it is sent. Phonon could deliver the first piece after some 20 ms; that needs a caller that can play pieces.

**Instead of.** The larger Phonon models and those for other languages: their licence (CC BY-NC) forbids earning money. Taking Kokoro out: it is the only one that gives exact times by itself, and the fallback.

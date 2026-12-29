# 1. Phonemes from misaki and a small model, not from eSpeak

**Situation.** Kokoro reads phonemes, not letters. The usual packages (`kokoro-onnx`, `phonemizer`) get them from eSpeak NG, which is GPL 3. This program is MIT and other projects build on it.

**Choice.** misaki, the dictionary and rules Kokoro was trained with (Apache 2.0), with spaCy (MIT) to tell "I read it" from "I will read it". Words in no dictionary go to a model of 750,000 numbers that was trained on the same dictionary (Apache 2.0); it runs in 100 lines of numpy. On 500 dictionary words it gave exactly the dictionary's phonemes for 84%.

**Price.** English only. spaCy brings many packages, half a second at the start, and about 250 MB on the disk.

**Instead of.** eSpeak as a separate program would keep the licences apart, but it is not installed here, and its phonemes are not the ones Kokoro learned.

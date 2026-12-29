# 4. Expected phrases are recognised by their sound, not by their letters

**Situation.** While a question is open, "yes", "no" and "stop" are likely, and a word of a third of a second is easily written wrong: "Yeah.", "Now", or nothing.

**Choice.** The model itself says how probable each expected phrase is for the sound. A phrase counts when what was written is at most 7 times likelier (a margin of 2 as a logarithm). The text is never changed; the caller gets both.

**Measured** with "yes", "no" and "stop" expected, real people, one word each:

| Margin | Right, of 360 | Taken for another of the three | Other words taken for one of them, of 420 |
|---|---|---|---|
| text alone | 344 | 0 | 1 |
| 0 | 353 | 0 | 8 |
| **2** | **358** | **0** | **25** |
| 4 | 360 | 0 | 58 |

A second sample of 360, with the finished program: 354 right ("no" 150 of 150, "stop" 60 of 60, "yes" 144 of 150).

Of 148 short read sentences by South Asian speakers none was taken for one of the three, of 141 pieces of Indian conversation 3.

**Instead of.** Comparing letters: "Now" looks like "no", but so does "not", and "Yeah." looks like "yes" also when "no" was said. Raising the chance of some words while the model writes: it changes the text, and nobody can see any more what was heard.

**Our own voices are a poor test of this.** Said alone, some words are not clear when Kokoro speaks them: "no" by `af_heart` is "Now", "more" by `bf_emma` is "Not", "stop" by `bm_george` is "Zdob", also for Whisper large-v3-turbo, a different model that was told to expect English.

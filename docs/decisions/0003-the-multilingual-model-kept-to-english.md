# 3. Parakeet v3, kept to English, and not the English-only v2

**Situation.** The owner speaks English, from India. Parakeet v3 knows 25 languages, and a single short word was sometimes written in the wrong one ("Стоп."). Parakeet v2 (CC BY 4.0, same size and speed) knows English only.

**Measured** on 29 December 2026, int8 models, the same sound for both:

| Test | v2 | v3 | v3 kept to English |
|---|---|---|---|
| "yes" and "no" by 300 real people (Speech Commands, one second each) | 60% right | 95% | 95% |
| Ten one-word commands by 780 real people, those included | 70% | 83% | 83% |
| 400 speakers from India and South Asia, read sentences (Common Voice) | 4.6% word errors | 3.9% | not run |
| Indian speakers in conversation (EdAcc, 234 pieces) | 17.8% | 16.8% | not run |
| 73 clips of read American English (LibriSpeech) | 2.6% | 3.3% | not run |
| 55 short commands by our own five voices, with noise (`bench/`) | 90% | 85% | 87% |

**Choice.** v3. v2 is better for our own voices and for read American English, but it wrote "Yeah." for 24 of 150 people who said "no". That is the one mistake a conversation cannot afford. While v3 decides, pieces with letters that English does not have, and its signs for itself such as "<unk>", are not offered.

**What did not help short sounds.** Half a second of silence around the sound made real people worse (83% to 76%, "yes" and "no" 95% to 90%). One second after it changed nothing (84%). Cutting the silence away changed nothing for our voices (86% and 85%).

**Price.** The decoder step of onnx-asr is wrapped from outside, so its version stays pinned.

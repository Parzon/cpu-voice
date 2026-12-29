# 2. A server that keeps the models in memory

**Situation.** A command that loads its models needs about a second before it starts to work. For a spoken conversation that is a second of silence in each direction.

**Choice.** `cpu-voice serve` answers short requests over HTTP on 127.0.0.1. The commands `transcribe` and `speak` use it when it is there and do the same work themselves when it is not, so nobody depends on it. It takes at most 5 minutes of sound or 3,000 characters, two requests at a time and 60 seconds of work: a long recording is done by the command, in a process of its own, and never makes a conversation wait.

**Price.** Memory held all day, on a machine with 62 GB: 1.5 GB at the start, up to 3.9 GB under heavy load (measured in a soak with both voices, see the README; 3.5 GB before Phonon came). ONNX Runtime keeps what it once needed for the longest pieces. `docs/cpu-voice.service` stops the server at 5 GB.

**It was stopped by that limit twice** on 29 December 2026. With `expect`, each request kept the chances of all 8,000 word pieces for every phrase at every moment: 2.1 GB for 27 phrases and 28 seconds of sound. Now only the pieces that occur are kept, which takes 39 MB, and `tests/test_real.py` fails above 100 MB.

**Left for later.** ONNX Runtime can be told not to remember a plan for every length of sound. In a trial that lowered the peak from 3.6 to 2.9 GB, but pieces of 28 seconds took a quarter longer. Kokoro runs that way now, because it lost no speed. For Parakeet it is the first thing to do if the limit is ever met again; short sounds would not get slower.

**Instead of.** A socket that starts the server when somebody asks: it would save the memory and bring back the wait for the first sentence, which is the one that matters.

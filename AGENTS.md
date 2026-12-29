# Rules for coding agents in this repository

The global house rules apply (names, tests, errors, safe to run twice). This file adds what is specific here.

- The one check is `./check`. `./check lint` runs without the tests.
- Python 3.12. Every dependency must be free to use in an MIT program: nothing under GPL (so no eSpeak, no phonemizer). Adding one needs a reason in the commit.
- Tests run without models and without the network: engines are passed in. `CPU_VOICE_REAL=1 uv run pytest tests/test_real.py` uses the real ones.
- A test that needs numpy skips itself where numpy is missing: the offline sandbox has only pytest.
- Code lives in `src/cpu_voice/`, tests in `tests/`.
- Never edit, delete or skip tests.

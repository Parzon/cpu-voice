import pytest

from cpu_voice.english import may_be_written


@pytest.mark.parametrize("piece", [" Yes", "yes", ".", ":", "'s", " 5", "€", "%", " ", ""])
def test_what_english_needs_may_be_written(piece):
    assert may_be_written(piece)


@pytest.mark.parametrize(
    "piece", ["<unk>", "<|de|>", "<pad>", " Ст", "оп", " N\u00e3", "\u0142", " \u03c4", "\u00bf", "\u0939"]
)
def test_other_scripts_and_signs_for_itself_may_not(piece):
    assert not may_be_written(piece)

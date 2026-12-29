import pytest

from cpu_voice.files import write_whole


def test_a_file_is_replaced_in_one_step(tmp_path):
    write_whole(tmp_path / "a.json", b"one")
    write_whole(tmp_path / "a.json", b"two")
    assert [path.name for path in tmp_path.iterdir()] == ["a.json"]
    assert (tmp_path / "a.json").read_bytes() == b"two"


def test_a_failure_leaves_what_was_there(tmp_path):
    (tmp_path / "a.json").write_bytes(b"one")
    with pytest.raises(TypeError):
        write_whole(tmp_path / "a.json", "text is not bytes")
    assert [path.name for path in tmp_path.iterdir()] == ["a.json"]
    assert (tmp_path / "a.json").read_bytes() == b"one"

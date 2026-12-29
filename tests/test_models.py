import hashlib
import io

import pytest

from cpu_voice.errors import VoiceError
from cpu_voice.models import ModelFile, fetch, model_folder, require

CONTENT = b"weights" * 1000
FILE = ModelFile(
    "voice/model.onnx", "somebody/model/resolve/abc/model.onnx", hashlib.sha256(CONTENT).hexdigest()
)


class Web:
    """Serves CONTENT; can break off after some bytes, and can ignore the wish to begin later."""

    def __init__(self, content=CONTENT, break_after=None, resumes=True):
        self.content, self.break_after, self.resumes, self.starts = content, break_after, resumes, []

    def __call__(self, address, start):
        assert address == f"https://huggingface.co/{FILE.source}"
        self.starts.append(start)
        start = start if self.resumes else 0
        if self.break_after is None:
            return io.BytesIO(self.content[start:]), start
        return Breaking(self.content[start : start + self.break_after]), start


class Breaking(io.BytesIO):
    """A connection that is lost after its last byte."""

    def read(self, size=-1):
        block = super().read(size)
        if not block:
            raise OSError("connection lost")
        return block


def test_a_missing_file_is_fetched_once(tmp_path):
    web = Web()
    assert fetch(tmp_path, [FILE], str, web) == 1
    assert fetch(tmp_path, [FILE], str, web) == 0
    assert (tmp_path / FILE.path).read_bytes() == CONTENT
    assert web.starts == [0]


@pytest.mark.parametrize("resumes", [True, False])
def test_a_download_that_was_cut_off_is_finished_later(tmp_path, resumes):
    with pytest.raises(VoiceError, match="connection lost"):
        fetch(tmp_path, [FILE], str, Web(break_after=3000))
    assert not (tmp_path / FILE.path).exists()
    web = Web(resumes=resumes)
    assert fetch(tmp_path, [FILE], str, web) == 1
    assert web.starts == [3000]
    assert (tmp_path / FILE.path).read_bytes() == CONTENT


def test_a_changed_file_is_never_put_in_place(tmp_path):
    with pytest.raises(VoiceError, match="damaged or was changed"):
        fetch(tmp_path, [FILE], str, Web(content=b"something else"))
    assert list((tmp_path / "voice").iterdir()) == []


def test_a_damaged_file_is_fetched_again(tmp_path):
    (tmp_path / "voice").mkdir()
    (tmp_path / FILE.path).write_bytes(b"half")
    assert fetch(tmp_path, [FILE], str, Web()) == 1


def test_missing_models_are_named_with_the_way_to_get_them(tmp_path):
    with pytest.raises(VoiceError, match="cpu-voice fetch"):
        require(tmp_path, [FILE])
    fetch(tmp_path, [FILE], str, Web())
    require(tmp_path, [FILE])


def test_the_folder_can_be_chosen():
    assert str(model_folder({"CPU_VOICE_MODELS": "/models"})) == "/models"
    assert str(model_folder({})).endswith("/local-ai/models-cpu/cpu-voice")

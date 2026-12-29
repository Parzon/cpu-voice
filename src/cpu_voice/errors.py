"""What can go wrong, in words for the person who called."""


class VoiceError(Exception):
    """The work cannot be done; the message is one sentence that says why and what to do."""


class NotAudioError(VoiceError):
    """The file given is not something with sound in it."""


class EngineError(VoiceError):
    """A speaking engine cannot be loaded. Another one may still work."""


class TooLongError(VoiceError):
    """More than the server takes in one request. The command line does it without the server."""

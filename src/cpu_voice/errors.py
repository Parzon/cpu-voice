"""What can go wrong, in words for the person who called."""


class VoiceError(Exception):
    """The work cannot be done; the message is one sentence that says why and what to do."""


class NotAudioError(VoiceError):
    """The file given is not something with sound in it."""


class TooLongError(VoiceError):
    """More than the server takes in one request. The command line does it without the server."""

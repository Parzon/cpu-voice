from cpu_voice.batches import LONGEST, Sounded, to_batches


def sentence(count, first=0, phonemes="abcd", end="."):
    words = [Sounded(first + place, phonemes) for place in range(count)]
    words[-1] = Sounded(words[-1].index, phonemes + end)
    return words


def test_short_sentences_are_said_together():
    batches = list(to_batches([(sentence(2, 0), False), (sentence(2, 2), False), (sentence(2, 4), True)]))
    assert len(batches) == 1
    assert batches[0].phonemes == "abcd abcd. abcd abcd. abcd abcd."
    assert batches[0].ends_paragraph


def test_a_paragraph_ends_a_batch_unless_it_is_only_a_heading():
    batches = list(to_batches([(sentence(1, 0), True), (sentence(20, 1), True), (sentence(20, 21), True)]))
    assert [len(batch.words) for batch in batches] == [21, 20]


def test_a_giant_sentence_is_cut_between_words_and_no_word_is_lost():
    batches = list(to_batches([(sentence(1000), True)]))
    assert all(len(batch.phonemes) <= LONGEST for batch in batches)
    assert [word.index for batch in batches for word in batch.words] == list(range(1000))
    assert [batch.ends_sentence for batch in batches] == [False] * (len(batches) - 1) + [True]


def test_a_giant_sentence_is_cut_at_a_comma_when_there_is_one():
    words = sentence(100)
    words[40] = Sounded(40, "abcd,")
    batches = list(to_batches([(words, True)]))
    assert [len(batch.words) for batch in batches] == [41, 59]


def test_spans_leave_out_the_punctuation_and_mark_words_without_sound():
    words = [Sounded(0, "(ab),"), Sounded(1, ""), Sounded(2, "—"), Sounded(3, "cd ef.")]
    (batch,) = to_batches([(words, True)])
    assert batch.phonemes == "(ab), — cd ef."
    spans = list(batch.spans())
    assert batch.phonemes[spans[0][1] : spans[0][2]] == "ab"
    assert batch.phonemes[spans[3][1] : spans[3][2]] == "cd ef"
    assert all(start == end for _, start, end in spans[1:3])


def test_nothing_gives_nothing():
    assert list(to_batches([])) == []
    (only_marks,) = to_batches([([Sounded(0, "—")], True)])
    assert not only_marks.has_sound

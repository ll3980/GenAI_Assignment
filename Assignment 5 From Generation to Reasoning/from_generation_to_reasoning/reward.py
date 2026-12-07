"""Verifiable response-format reward and SQuAD answer scoring."""

from collections import Counter
import re
import string

FORMAT_WEIGHT = 2.0


def format_ok(text, stopped):
    answer = text.strip()
    body = answer[:-1]
    return (
        stopped
        and len(answer.splitlines()) == 1
        and answer.endswith(".")
        and not body.endswith(".")
        and any(character.isalnum() for character in body)
    )


def normalize(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def score_answer(text, references):
    actual = normalize(text)
    actual_tokens = actual.split()
    exact = 0.0
    f1 = 0.0
    for reference in references:
        expected = normalize(reference)
        expected_tokens = expected.split()
        exact = max(exact, float(actual == expected))
        overlap = sum((Counter(actual_tokens) & Counter(expected_tokens)).values())
        if overlap:
            f1 = max(f1, 2.0 * overlap / (len(actual_tokens) + len(expected_tokens)))
    return exact, f1


def sequence_reward(text, stopped, references):
    f1 = score_answer(text, references)[1]
    return f1 + FORMAT_WEIGHT * format_ok(text, stopped) * (0.5 + 0.5 * f1)

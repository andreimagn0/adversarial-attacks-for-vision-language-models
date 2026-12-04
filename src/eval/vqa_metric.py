"""VQA v2 accuracy metric.

Normalization follows the official VQA evaluation script (vqaEval.py):
whitespace cleanup, punctuation stripping, period stripping, lowercasing,
number words to digits, article removal, and contraction repair.

See their docs for more info: https://visualqa.org/evaluation.html

Deviation from the official script: it only normalizes when the ground-truth
answers are not all identical; we always normalize both sides (as lmms-eval does).
"""

from __future__ import annotations

import re

# Punctuation removed by the official script. Apostrophes are kept so that
# contractions like "don't" survive.
_PUNCT = [
    ";", "/", "[", "]", '"', "{", "}", "(", ")", "=", "+", "\\",
    "_", "-", ">", "<", "@", "`", ",", "?", "!",
]

# A comma between two digits, e.g. "1,000".
_COMMA_STRIP = re.compile(r"(\d)(,)(\d)")
# A period not followed by a digit, so "3.5" is kept but "dog." -> "dog".
_PERIOD_STRIP = re.compile(r"\.(?!\d)")

_NUMBER_MAP = {
    "none": "0",
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}

_ARTICLES = {"a", "an", "the"}

# Subset of the official contraction map. Entries that collide with real words
# ("well", "ill", "shell", "shed", "wed", "id", "its") are left out on purpose.
_CONTRACTIONS = {
    "aint": "ain't",
    "arent": "aren't",
    "cant": "can't",
    "couldnt": "couldn't",
    "couldve": "could've",
    "didnt": "didn't",
    "doesnt": "doesn't",
    "dont": "don't",
    "hadnt": "hadn't",
    "hasnt": "hasn't",
    "havent": "haven't",
    "hes": "he's",
    "im": "i'm",
    "isnt": "isn't",
    "itll": "it'll",
    "ive": "i've",
    "mightnt": "mightn't",
    "mustnt": "mustn't",
    "shes": "she's",
    "shouldnt": "shouldn't",
    "shouldve": "should've",
    "thats": "that's",
    "theres": "there's",
    "theyre": "they're",
    "theyve": "they've",
    "wasnt": "wasn't",
    "werent": "weren't",
    "whats": "what's",
    "wheres": "where's",
    "whos": "who's",
    "wont": "won't",
    "wouldnt": "wouldn't",
    "wouldve": "would've",
    "youre": "you're",
    "youve": "you've",
}


def _process_punctuation(text: str) -> str:
    out = text
    has_digit_comma = _COMMA_STRIP.search(text) is not None
    for p in _PUNCT:
        # Official rule: if the mark touches a space (or the text has a
        # digit,digit comma) delete it; otherwise it joins two words, so
        # replace it with a space ("black-and-white" -> "black and white").
        if (p + " " in text) or (" " + p in text) or has_digit_comma:
            out = out.replace(p, "")
        else:
            out = out.replace(p, " ")
    return _PERIOD_STRIP.sub("", out)


def _process_digits_articles(text: str) -> str:
    words = []
    for word in text.lower().split():
        word = _NUMBER_MAP.get(word, word)
        if word in _ARTICLES:
            continue
        words.append(_CONTRACTIONS.get(word, word))
    return " ".join(words)


def normalize_answer(s: str) -> str:
    """Normalize an answer string the way the official VQA v2 evaluator does."""
    text = s.replace("\n", " ").replace("\t", " ").strip()
    text = _process_punctuation(text)
    return _process_digits_articles(text)


def vqa_accuracy(pred, answers) -> float:
    # check if answers are passed in
    if not answers:
        raise ValueError("Pass in annotator answers!")
    # normalize the predicted answer
    pred_norm = normalize_answer(pred)
    answers_norm = []
    for ans in answers:
        answers_norm.append(normalize_answer(ans))

    accs = []

    for i in range(len(answers_norm)):
        others = answers_norm[:i] + answers_norm[i+1:]
        acc_i = min(1, sum(o==pred_norm for o in others) / 3)
        accs.append(acc_i)

    vqa_acc = float(sum(accs) / len(accs))

    return vqa_acc
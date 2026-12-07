"""The SQuAD 1.1 public training and development splits."""

from dataclasses import dataclass
import json
from pathlib import Path
import random
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
import shutil

from .model import ANSWER_BUDGET, MAX_TRAIN_TOKENS, encode_prompt

SQUAD_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset"
SQUAD_FILES = {"train": "train-v1.1.json", "dev": "dev-v1.1.json"}


@dataclass
class Question:
    id: str
    context: str
    question: str
    references: list[str]
    prompt: list[int]
    answer: list[int]


def read_split(data_dir, split):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / SQUAD_FILES[split]
    if not path.exists():
        with NamedTemporaryFile(dir=data_dir, delete=False) as pending:
            temporary = Path(pending.name)
        try:
            with urlopen(f"{SQUAD_URL}/{path.name}", timeout=60) as response:
                with temporary.open("wb") as target:
                    shutil.copyfileobj(response, target)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    data = json.loads(path.read_text(encoding="utf-8"))
    return [
        (qa["id"], paragraph["context"], qa["question"], [a["text"] for a in qa["answers"]])
        for article in data["data"]
        for paragraph in article["paragraphs"]
        for qa in paragraph["qas"]
    ]


def select_questions(tokenizer, data_dir, split, seed, offset, count, max_prompt_tokens):
    rows = read_split(data_dir, split)
    random.Random(seed).shuffle(rows)
    selected = []
    eligible = 0
    for identifier, context, question, references in rows:
        prompt = encode_prompt(tokenizer, context, question)
        answer = tokenizer.encode(" " + references[0], add_special_tokens=False)
        answer.append(tokenizer.eos_token_id)
        if (
            len(prompt) > max_prompt_tokens
            or len(answer) > ANSWER_BUDGET
            or len(prompt) + len(answer) > MAX_TRAIN_TOKENS
        ):
            continue
        eligible += 1
        if eligible <= offset:
            continue
        selected.append(Question(identifier, context, question, references, prompt, answer))
        if len(selected) == count:
            return selected
    raise ValueError(f"Could not select {count} eligible {split} questions after offset {offset}.")

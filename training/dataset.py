import json
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset


@dataclass
class QAExample:
    context: str
    question: str
    answer_text: str
    answer_start: int


def load_qa_examples(path: str):
    file_path = Path(path)
    data = json.loads(file_path.read_text())

    if isinstance(data, dict):
        data = data.get("data", [])

    examples = []

    for item in data:
        context = item["context"].strip()
        question = item["question"].strip()
        answers = item["answers"]
        answer_text = answers["text"][0].strip()
        answer_start = answers.get("answer_start", [None])[0]

        if answer_start is None:
            answer_start = context.find(answer_text)

        if answer_start < 0:
            raise ValueError(f"Could not find answer '{answer_text}' inside context.")

        examples.append(
            QAExample(
                context=context,
                question=question,
                answer_text=answer_text,
                answer_start=answer_start,
            )
        )

    return examples


class QADataset(Dataset):
    def __init__(self, examples, tokenizer, max_length=384, stride=128):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.stride = stride

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        example = self.examples[index]
        answer_end = example.answer_start + len(example.answer_text)

        encoding = self.tokenizer(
            example.question,
            example.context,
            truncation="only_second",
            max_length=self.max_length,
            stride=self.stride,
            return_offsets_mapping=True,
            return_tensors="pt",
            padding="max_length",
        )

        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)
        offset_mapping = encoding["offset_mapping"].squeeze(0)
        sequence_ids = encoding.sequence_ids(0)

        start_position = 0
        end_position = 0

        for i, (start, end) in enumerate(offset_mapping.tolist()):
            if sequence_ids[i] != 1:
                continue
            if start <= example.answer_start < end:
                start_position = i
            if start < answer_end <= end:
                end_position = i

        if start_position == 0 or end_position == 0:
            for i, (start, end) in enumerate(offset_mapping.tolist()):
                if sequence_ids[i] != 1:
                    continue
                if start == example.answer_start:
                    start_position = i
                if end == answer_end:
                    end_position = i

        item = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "start_positions": torch.tensor(start_position, dtype=torch.long),
            "end_positions": torch.tensor(end_position, dtype=torch.long),
            "context": example.context,
            "question": example.question,
            "answer_text": example.answer_text,
        }

        return item

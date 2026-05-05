import argparse
import random
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.qa_model import load_model_and_tokenizer
from training.dataset import QADataset, load_qa_examples
from training.metrics import exact_match_score, f1_score


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_dataloader(examples, tokenizer, batch_size, max_length, stride, shuffle):
    dataset = QADataset(
        examples=examples,
        tokenizer=tokenizer,
        max_length=max_length,
        stride=stride,
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def train_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0.0

    for batch in tqdm(dataloader, desc="Training", leave=False):
        optimizer.zero_grad()

        outputs = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            start_positions=batch["start_positions"].to(device),
            end_positions=batch["end_positions"].to(device),
        )

        loss = outputs.loss
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / max(len(dataloader), 1)


def predict_answer(model, tokenizer, question, context, device, max_length, stride):
    encoding = tokenizer(
        question,
        context,
        truncation="only_second",
        max_length=max_length,
        stride=stride,
        return_offsets_mapping=True,
        return_tensors="pt",
        padding="max_length",
    )

    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)
    offset_mapping = encoding["offset_mapping"][0].tolist()
    sequence_ids = encoding.sequence_ids(0)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)

    start_idx = torch.argmax(outputs.start_logits, dim=-1).item()
    end_idx = torch.argmax(outputs.end_logits, dim=-1).item()

    if end_idx < start_idx:
        end_idx = start_idx

    if sequence_ids[start_idx] != 1 or sequence_ids[end_idx] != 1:
        return ""

    start_char = offset_mapping[start_idx][0]
    end_char = offset_mapping[end_idx][1]
    return context[start_char:end_char].strip()


def evaluate(model, tokenizer, examples, device, max_length, stride):
    model.eval()
    exact_matches = []
    f1_scores = []

    for example in tqdm(examples, desc="Evaluating", leave=False):
        prediction = predict_answer(
            model=model,
            tokenizer=tokenizer,
            question=example.question,
            context=example.context,
            device=device,
            max_length=max_length,
            stride=stride,
        )

        exact_matches.append(exact_match_score(prediction, example.answer_text))
        f1_scores.append(f1_score(prediction, example.answer_text))

    exact_match = sum(exact_matches) / max(len(exact_matches), 1)
    f1 = sum(f1_scores) / max(len(f1_scores), 1)
    return {"exact_match": exact_match, "f1": f1}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_file", type=str, required=True)
    parser.add_argument("--eval_file", type=str, required=True)
    parser.add_argument("--model_name", type=str, default="distilbert-base-uncased")
    parser.add_argument("--output_dir", type=str, default="outputs/distilbert-qa")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=3e-5)
    parser.add_argument("--max_length", type=int, default=384)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_examples = load_qa_examples(args.train_file)
    eval_examples = load_qa_examples(args.eval_file)

    model, tokenizer = load_model_and_tokenizer(args.model_name)
    model.to(device)

    train_loader = build_dataloader(
        examples=train_examples,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        max_length=args.max_length,
        stride=args.stride,
        shuffle=True,
    )

    optimizer = AdamW(model.parameters(), lr=args.learning_rate)

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, device)
        metrics = evaluate(
            model=model,
            tokenizer=tokenizer,
            examples=eval_examples,
            device=device,
            max_length=args.max_length,
            stride=args.stride,
        )

        print(
            f"Epoch {epoch}/{args.epochs} "
            f"train_loss={train_loss:.4f} "
            f"exact_match={metrics['exact_match']:.4f} "
            f"f1={metrics['f1']:.4f}"
        )

    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Saved model to {output_dir}")


if __name__ == "__main__":
    main()

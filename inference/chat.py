import argparse

import torch

from models.qa_model import load_trained_model


def answer_question(model, tokenizer, context, question, device, max_length=384, stride=128):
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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, required=True)
    parser.add_argument("--max_length", type=int, default=384)
    parser.add_argument("--stride", type=int, default=128)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = load_trained_model(args.model_dir)
    model.to(device)
    model.eval()

    print("Interactive QA session")
    print("Type 'exit' to quit")

    while True:
        context = input("Context: ").strip()
        if context.lower() == "exit":
            break

        question = input("Question: ").strip()
        if question.lower() == "exit":
            break

        answer = answer_question(
            model=model,
            tokenizer=tokenizer,
            context=context,
            question=question,
            device=device,
            max_length=args.max_length,
            stride=args.stride,
        )

        print(f"Answer: {answer}\n")


if __name__ == "__main__":
    main()

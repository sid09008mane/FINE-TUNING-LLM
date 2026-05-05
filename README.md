# Fine-Tuning LLM for Question Answering

This repository fine-tunes a small HuggingFace transformer model for extractive question answering using PyTorch. It uses `DistilBERT` by default, supports custom datasets in JSON format, saves trained checkpoints, evaluates with Exact Match and F1, and includes an interactive inference script.

## Repository Structure

```text
fine-tuning-llm/
├── README.md
├── requirements.txt
├── data/
│   └── sample_qa.json
├── models/
│   ├── __init__.py
│   └── qa_model.py
├── training/
│   ├── __init__.py
│   ├── dataset.py
│   ├── metrics.py
│   └── train.py
└── inference/
    ├── __init__.py
    └── chat.py
```

## Features

- Fine-tunes `distilbert-base-uncased` for question answering
- Loads training and evaluation data from JSON
- Handles answer span alignment with tokenizer offsets
- Runs custom training and evaluation loops in PyTorch
- Computes loss, Exact Match, and token-level F1
- Saves model and tokenizer for reuse
- Runs interactive question answering from a trained checkpoint

## Dataset Format

The project expects a JSON array or a JSON object with a `data` field.

Each example should look like this:

```json
{
  "context": "Paris is the capital of France.",
  "question": "What is the capital of France?",
  "answers": {
    "text": ["Paris"],
    "answer_start": [0]
  }
}
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Training

Train with the sample dataset:

```bash
python -m training.train \
  --train_file data/sample_qa.json \
  --eval_file data/sample_qa.json \
  --output_dir outputs/distilbert-qa
```

Useful options:

```bash
python -m training.train \
  --train_file path/to/train.json \
  --eval_file path/to/eval.json \
  --model_name distilbert-base-uncased \
  --output_dir outputs/custom-run \
  --epochs 3 \
  --batch_size 8 \
  --learning_rate 3e-5 \
  --max_length 384 \
  --stride 128
```

## Inference

Run the interactive CLI after training:

```bash
python -m inference.chat --model_dir outputs/distilbert-qa
```

Example session:

```text
Context: Paris is the capital of France. It is known for the Eiffel Tower.
Question: What is the capital of France?
Answer: Paris
```

## Notes

- This project uses an extractive question answering setup, so answers must appear inside the context.
- The sample dataset is intentionally small for demonstration. Real fine-tuning quality depends on a larger dataset.
- The saved output directory contains both the fine-tuned model weights and tokenizer files.

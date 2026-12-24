
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup

try:
    from .dataset import (
        SPIDER_DIR,
        load_spider_data,
        prepare_examples,
        tokenize_examples
    )
    from .model import (
        load_tokenizer,
        load_model,
        get_device
    )
except ImportError:
    from dataset import (
        SPIDER_DIR,
        load_spider_data,
        prepare_examples,
        tokenize_examples
    )
    from model import (
        load_tokenizer,
        load_model,
        get_device
    )


PROJECT_ROOT = Path(__file__).resolve().parents[3]

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "text_to_sql"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
BEST_MODEL_DIR = OUTPUT_DIR / "best_model"


class SpiderDataset(Dataset):
    """PyTorch dataset for tokenized Spider examples."""

    def __init__(self, tokenized_data):
        self.data = tokenized_data

    def __len__(self):
        return len(self.data["input_ids"])

    def __getitem__(self, index):
        return {
            "input_ids": torch.tensor(
                self.data["input_ids"][index],
                dtype=torch.long
            ),
            "attention_mask": torch.tensor(
                self.data["attention_mask"][index],
                dtype=torch.long
            ),
            "labels": torch.tensor(
                self.data["labels"][index],
                dtype=torch.long
            )
        }


def evaluate(model, loader, device):
    """Calculate average validation loss."""

    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for batch in loader:

            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }

            outputs = model(**batch)
            total_loss += outputs.loss.item()

    return total_loss / len(loader)


def save_checkpoint(model, optimizer, scheduler, epoch, path):
    """Save model and training state."""

    path.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(path)

    torch.save(
        {
            "epoch": epoch,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict()
        },
        path / "training_state.pt"
    )


def train(args):

    device = get_device()

    print("Training device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # Load training data and schemas.
    print("\nLoading Spider training data...")

    train_data, schema_map = load_spider_data()

    # Load development data separately.
    dev_path = SPIDER_DIR / "dev.json"

    with open(dev_path, "r", encoding="utf-8") as file:
        dev_data = json.load(file)

    train_examples = prepare_examples(
        train_data,
        schema_map
    )

    dev_examples = prepare_examples(
        dev_data,
        schema_map
    )

    if args.max_train_samples:
        train_examples = train_examples[:args.max_train_samples]

    if args.max_dev_samples:
        dev_examples = dev_examples[:args.max_dev_samples]

    print("Training examples:", len(train_examples))
    print("Validation examples:", len(dev_examples))

    # Load tokenizer.
    tokenizer = load_tokenizer()

    print("\nTokenizing training data...")

    train_tokens = tokenize_examples(
        train_examples,
        tokenizer,
        args.max_input_length,
        args.max_target_length
    )

    print("Tokenizing validation data...")

    dev_tokens = tokenize_examples(
        dev_examples,
        tokenizer,
        args.max_input_length,
        args.max_target_length
    )

    train_dataset = SpiderDataset(train_tokens)
    dev_dataset = SpiderDataset(dev_tokens)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True
    )

    dev_loader = DataLoader(
        dev_dataset,
        batch_size=args.batch_size,
        shuffle=False
    )

    # Load pretrained model.
    model = load_model(device=device)

    optimizer = AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=0.01
    )

    total_steps = len(train_loader) * args.epochs

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.1),
        num_training_steps=total_steps
    )

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    best_validation_loss = float("inf")
    history = []

    # Training loop.
    for epoch in range(args.epochs):

        model.train()
        total_train_loss = 0.0

        print(f"\nEpoch {epoch + 1}/{args.epochs}")

        for step, batch in enumerate(train_loader):

            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }

            optimizer.zero_grad(set_to_none=True)

            outputs = model(**batch)
            loss = outputs.loss

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()
            scheduler.step()

            total_train_loss += loss.item()

            if (step + 1) % 50 == 0:
                print(
                    f"Training step {step + 1}/{len(train_loader)} "
                    f"Loss: {loss.item():.4f}"
                )

        average_train_loss = (
            total_train_loss / len(train_loader)
        )

        # Evaluate after each epoch.
        validation_loss = evaluate(
            model,
            dev_loader,
            device
        )

        print(f"Training loss: {average_train_loss:.4f}")
        print(f"Validation loss: {validation_loss:.4f}")

        history.append({
            "epoch": epoch + 1,
            "training_loss": average_train_loss,
            "validation_loss": validation_loss
        })

        # Save epoch checkpoint.
        save_checkpoint(
            model,
            optimizer,
            scheduler,
            epoch + 1,
            CHECKPOINT_DIR / f"epoch_{epoch + 1}"
        )

        # Save best model.
        if validation_loss < best_validation_loss:

            best_validation_loss = validation_loss

            model.save_pretrained(BEST_MODEL_DIR)
            tokenizer.save_pretrained(BEST_MODEL_DIR)

            print("New best model saved!")

    # Save training history.
    history_path = OUTPUT_DIR / "training_history.json"

    with open(history_path, "w", encoding="utf-8") as file:
        json.dump(history, file, indent=4)

    print("\nTraining completed!")
    print("Best validation loss:", best_validation_loss)
    print("Best model:", BEST_MODEL_DIR)
    print("Training history:", history_path)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=3e-5)

    parser.add_argument("--max_input_length", type=int, default=1024)
    parser.add_argument("--max_target_length", type=int, default=256)

    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_dev_samples", type=int, default=None)

    args = parser.parse_args()

    train(args)


import json
from pathlib import Path

from transformers import AutoTokenizer

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.execute_verify_sql.generation.dataset import (
    SPIDER_DIR, load_spider_data, prepare_examples
)

MODEL_NAME = "t5-small"
MAX_INPUT_LENGTH = 1024
MAX_TARGET_LENGTH = 256


def analyze_lengths(examples, tokenizer, field, limit):
    texts = [
        item[field] for item in examples
    ]

    encoded = tokenizer(
        texts,
        truncation=False,
        padding=False
    )

    lengths = [
        len(ids) for ids in encoded["input_ids"]
    ]

    over_limit = sum(
        length > limit for length in lengths
    )

    sorted_lengths = sorted(lengths)

    def percentile(p):
        index = int((len(sorted_lengths) - 1) * p)
        return sorted_lengths[index]

    print(f"\n{field.upper()} STATISTICS")
    print("-" * 40)
    print("Total examples:", len(lengths))
    print("Average tokens:", round(sum(lengths) / len(lengths), 2))
    print("Median tokens:", percentile(0.50))
    print("90th percentile:", percentile(0.90))
    print("95th percentile:", percentile(0.95))
    print("Maximum tokens:", max(lengths))
    print(f"Limit: {limit}")
    print("Examples exceeding limit:", over_limit)
    print(
        "Truncation percentage:",
        round(over_limit / len(lengths) * 100, 2),
        "%"
    )
    for alternative_limit in [768, 1024]:
        count = sum(length > alternative_limit for length in lengths)
        percentage = count / len(lengths) * 100

        print(
            f"Exceeding {alternative_limit}: "
            f"{count} ({percentage:.2f}%)"
        )

def main():
    print("Loading Spider data...")

    train_data, schema_map = load_spider_data()

    with open(
        SPIDER_DIR / "dev.json",
        "r",
        encoding="utf-8"
    ) as file:
        dev_data = json.load(file)

    train_examples = prepare_examples(
        train_data, schema_map
    )

    dev_examples = prepare_examples(
        dev_data, schema_map
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    print("\nTRAINING SET")
    analyze_lengths(
        train_examples,
        tokenizer,
        "input_text",
        MAX_INPUT_LENGTH
    )

    analyze_lengths(
        train_examples,
        tokenizer,
        "target_text",
        MAX_TARGET_LENGTH
    )

    print("\nDEVELOPMENT SET")
    analyze_lengths(
        dev_examples,
        tokenizer,
        "input_text",
        MAX_INPUT_LENGTH
    )

    analyze_lengths(
        dev_examples,
        tokenizer,
        "target_text",
        MAX_TARGET_LENGTH
    )

    print("\nLength analysis completed!")


if __name__ == "__main__":
    main()

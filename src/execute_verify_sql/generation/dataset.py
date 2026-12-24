
import json
from pathlib import Path

from transformers import AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SPIDER_DIR = PROJECT_ROOT / "data" / "raw" / "spider"

MODEL_NAME = "t5-small"


def load_spider_data():
    """Load Spider training examples and database schemas."""

    train_path = SPIDER_DIR / "train_spider.json"
    schema_path = SPIDER_DIR / "tables.json"

    with open(train_path, "r", encoding="utf-8") as file:
        train_data = json.load(file)

    with open(schema_path, "r", encoding="utf-8") as file:
        schemas = json.load(file)

    schema_map = {
        schema["db_id"]: schema
        for schema in schemas
    }

    return train_data, schema_map



def format_schema(schema):
    table_names = schema["table_names_original"]
    column_names = schema["column_names_original"]

    primary_keys = set(schema["primary_keys"])
    foreign_keys = schema["foreign_keys"]

    # Map each column index to its table and column name.
    column_map = {}

    for column_id, (table_id, column_name) in enumerate(column_names):
        if table_id == -1:
            continue

        column_map[column_id] = (
            table_names[table_id],
            column_name
        )

    # Build table descriptions with primary-key annotations.
    tables = []

    for table_id, table_name in enumerate(table_names):
        columns = []

        for column_id, (column_table_id, column_name) in enumerate(column_names):
            if column_table_id != table_id:
                continue

            if column_id in primary_keys:
                columns.append(f"{column_name} [PK]")
            else:
                columns.append(column_name)

        tables.append(
            f"{table_name} ( {', '.join(columns)} )"
        )

    # Build foreign-key relationships.
    foreign_key_descriptions = []

    for source_id, target_id in foreign_keys:
        if source_id not in column_map or target_id not in column_map:
            continue

        source_table, source_column = column_map[source_id]
        target_table, target_column = column_map[target_id]

        foreign_key_descriptions.append(
            f"{source_table}.{source_column} -> "
            f"{target_table}.{target_column}"
        )

    schema_text = " | ".join(tables)

    if foreign_key_descriptions:
        schema_text += (
            " foreign keys: "
            + " ; ".join(foreign_key_descriptions)
        )

    return schema_text

def create_input(question, schema):
    """Combine natural-language question and schema."""

    schema_text = format_schema(schema)

    return (
        f"question: {question} "
        f"schema: {schema_text}"
    )


def prepare_examples(data, schema_map):
    """Create model input and target pairs."""

    examples = []

    for item in data:
        db_id = item["db_id"]

        if db_id not in schema_map:
            continue

        input_text = create_input(
            item["question"],
            schema_map[db_id]
        )

        target_text = item["query"]

        examples.append({
            "input_text": input_text,
            "target_text": target_text,
            "db_id": db_id
        })

    return examples


def tokenize_examples(examples, tokenizer, max_input_length=1024,
                      max_target_length=256):
    """Tokenize inputs and SQL targets for T5."""

    inputs = [item["input_text"] for item in examples]
    targets = [item["target_text"] for item in examples]

    model_inputs = tokenizer(
        inputs,
        max_length=max_input_length,
        truncation=True,
        padding="max_length"
    )

    labels = tokenizer(
        text_target=targets,
        max_length=max_target_length,
        truncation=True,
        padding="max_length"
    )

    # Ignore padding tokens when calculating training loss.
    label_ids = labels["input_ids"]

    model_inputs["labels"] = [
        [
            token if token != tokenizer.pad_token_id else -100
            for token in sequence
        ]
        for sequence in label_ids
    ]

    return model_inputs


def main():
    print("Loading Spider dataset...")

    data, schema_map = load_spider_data()

    examples = prepare_examples(data, schema_map)

    print("Training examples:", len(examples))
    print("Available schemas:", len(schema_map))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    tokenized = tokenize_examples(
        examples[:5],
        tokenizer
    )

    print("\nSample model input:")
    print(examples[0]["input_text"])

    print("\nExpected SQL:")
    print(examples[0]["target_text"])

    print("\nTokenized input length:",
          len(tokenized["input_ids"][0]))

    print("Tokenized target length:",
          len(tokenized["labels"][0]))

    print("\nDataset preprocessing test successful!")


if __name__ == "__main__":
    main()

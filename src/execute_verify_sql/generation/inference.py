
import argparse
from pathlib import Path

from transformers import AutoTokenizer, T5ForConditionalGeneration

try:
    from .dataset import load_spider_data, create_input
    from .model import generate_sql, get_device
except ImportError:
    from dataset import load_spider_data, create_input
    from model import generate_sql, get_device


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_MODEL_PATH = (
    PROJECT_ROOT / "outputs" / "text_to_sql" / "best_model"
)


def load_trained_model(model_path):
    """Load a fine-tuned T5 model and tokenizer."""

    device = get_device()

    tokenizer = AutoTokenizer.from_pretrained(model_path)

    model = T5ForConditionalGeneration.from_pretrained(
        model_path
    )

    model.to(device)
    model.eval()

    return model, tokenizer, device


def predict(question, db_id, model_path=DEFAULT_MODEL_PATH):
    """Generate SQL for a question and selected database."""

    _, schema_map = load_spider_data()

    if db_id not in schema_map:
        raise ValueError(
            f"Database '{db_id}' not found in Spider schemas."
        )

    schema = schema_map[db_id]

    input_text = create_input(question, schema)

    model, tokenizer, device = load_trained_model(
        model_path
    )

    sql = generate_sql(
        model=model,
        tokenizer=tokenizer,
        input_text=input_text,
        device=device
    )

    return sql


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Generate SQL using fine-tuned T5."
    )

    parser.add_argument(
        "--question",
        required=True,
        help="Natural-language database question"
    )

    parser.add_argument(
        "--db_id",
        required=True,
        help="Spider database ID"
    )

    parser.add_argument(
        "--model_path",
        default=str(DEFAULT_MODEL_PATH)
    )

    args = parser.parse_args()

    predicted_sql = predict(
        question=args.question,
        db_id=args.db_id,
        model_path=args.model_path
    )

    print("\nGenerated SQL:")
    print(predicted_sql)

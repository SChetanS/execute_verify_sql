import torch
from transformers import T5ForConditionalGeneration, AutoTokenizer

MODEL_NAME = "t5-small"

def get_device():
    """Select GPU when available, otherwise CPU."""
    return torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

def load_tokenizer(model_name=MODEL_NAME):
    """Load the tokenizer."""
    return AutoTokenizer.from_pretrained(model_name)

def load_model(model_name=MODEL_NAME, device=None):
    """Load pretrained T5 for sequence-to-sequence generation."""

    if device is None:
        device = get_device()

    model = T5ForConditionalGeneration.from_pretrained(
        model_name
    )

    model.to(device)
    return model


def generate_sql(
    model,
    tokenizer,
    input_text,
    device=None,
    max_input_length=1024,
    max_output_length=256,
    num_beams=4
):
    """Generate SQL from a question and database schema."""

    if device is None:
        device = get_device()

    model.eval()

    encoded = tokenizer(
        input_text,
        max_length=max_input_length,
        truncation=True,
        return_tensors="pt"
    )

    encoded = {
        key: value.to(device)
        for key, value in encoded.items()
    }

    with torch.no_grad():
        output_ids = model.generate(
            **encoded,
            max_length=max_output_length,
            num_beams=num_beams,
        )

    return tokenizer.decode(
        output_ids[0],
        skip_special_tokens=True
    )

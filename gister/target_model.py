"""Loading the target model and its tokenizer. Only scripts that run the target import this module."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from gister.target import TARGET_ID


def load_target():
    """Qwen3-8B in 4-bit NF4 with bf16 compute, the configuration every result in this repo uses."""
    quantization = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
    )
    model = AutoModelForCausalLM.from_pretrained(
        TARGET_ID, quantization_config=quantization, dtype=torch.bfloat16, device_map="cuda"
    )
    return model.eval()


def load_tokenizer():
    return AutoTokenizer.from_pretrained(TARGET_ID)

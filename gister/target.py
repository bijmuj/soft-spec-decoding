"""The target model and the facts about it that the rest of the code depends on."""

import torch

TARGET_ID = "Qwen/Qwen3-8B"

# Indices into the HF `hidden_states` tuple (0 = token embeddings). Index 36 is the output of the final norm,
# the state the LM head reads. These are the layers stored in the state caches under data/.
CACHED_LAYERS = (18, 24, 30, 36)
FINAL_LAYER = 36

# Tokens per drafting round for the chunk drafters. A round scores at most CHUNK_LEN + 1 accepted tokens
# (the drafted tokens plus the target's bonus token).
CHUNK_LEN = 8


def load_target():
    """Qwen3-8B in 4-bit NF4 with bf16 compute, the configuration every result in this repo uses."""
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    quantization = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
    )
    model = AutoModelForCausalLM.from_pretrained(
        TARGET_ID, quantization_config=quantization, dtype=torch.bfloat16, device_map="cuda"
    )
    return model.eval()


def load_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(TARGET_ID)

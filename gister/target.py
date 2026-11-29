"""Facts about the target model that the rest of the code depends on.

This module holds constants only and imports nothing heavy, so the data layer, the models and the tests can
use it without loading transformers. The functions that load the model live in gister.target_model.
"""

TARGET_ID = "Qwen/Qwen3-8B"

# Indices into the HF `hidden_states` tuple (0 = token embeddings). Index 36 is the output of the final norm,
# the state the LM head reads. These are the layers stored in the state caches under data/.
CACHED_LAYERS = (18, 24, 30, 36)
FINAL_LAYER = 36

# Tokens per drafting round for the chunk drafters. A round scores at most CHUNK_LEN + 1 accepted tokens
# (the drafted tokens plus the target's bonus token).
CHUNK_LEN = 8

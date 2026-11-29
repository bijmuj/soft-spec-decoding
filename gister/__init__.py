"""Gister: a speculative-decoding drafter for Qwen3-8B that reads the target's hidden states.

Layout
    gister.paths         where data, checkpoints, results and logs live
    gister.target        facts about the target: its id, cached layers and the chunk length
    gister.target_model  loading the target and its tokenizer (imports transformers)
    gister.prompts       train, dev and eval prompt sets (imports datasets)
    gister.config        dataclass configs parsed from the command line, run names
    gister.data          cached target states, normalization, drafting rounds, encoded latents
    gister.head          the target's frozen LM head
    gister.metrics       accepted tokens per round and related measures
    gister.nn            shared building blocks and schedules
    gister.models        stage-1 autoencoder, stage-2 predictor, span gist models
    gister.checkpoints   saving and loading, including checkpoints written by the legacy scripts
"""

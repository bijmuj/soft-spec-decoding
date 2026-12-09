"""The stage-1 training objective and checkpoint compatibility, on CPU."""

import importlib.util
from pathlib import Path

import torch

from gister.checkpoints import load_weights
from gister.data import StateCache
from gister.data.cache import discover_layers
from gister.head import LMHead
from gister.models.stage1 import ChunkAutoencoder

ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location("train_stage1", ROOT / "scripts" / "train_stage1.py")
train_stage1 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(train_stage1)

LEGACY_NAMES = (
    ("head_feature_in.", "hf."),
    ("state_in.", "inp."),
    ("encoder_cell_pos", "cell_e"),
    ("latent_queries", "q"),
    ("encoder.", "enc."),
    ("to_mean.", "mu."),
    ("to_log_var.", "lv."),
    ("latent_in.", "zin."),
    ("latent_pos", "lat_e"),
    ("decoder_cell_queries", "cell_d"),
    ("decoder.", "dec."),
    ("out_norm.", "nout."),
    ("out.", "out."),
)


def batch(cache_dir, layers, rows: int = 4):
    cache = StateCache(cache_dir, "train", layers)
    return cache.chunk(cache.chunk_starts(8)[:rows], 8)


def config(batch: int = 4, **overrides):
    values = {"k": 8, "zdim": 64, "d": 16, "depth": 1, "headfeat": True, "steps": 1, "batch": batch}
    values.update(overrides)
    return train_stage1.Stage1Config(**values)


def test_loss_is_finite_and_backprops(tiny_cache):
    layers = discover_layers(tiny_cache)
    head = LMHead.load(tiny_cache, "cpu")
    model = ChunkAutoencoder(
        state_dim=64, layers=len(layers), chunk_len=8, latent_size=64, width=16, depth=1, head_feature=True
    )
    loss, stats = train_stage1.stage1_loss(model, batch(tiny_cache, layers), head, config())
    assert torch.isfinite(loss)
    assert set(stats) == {"kl", "prior_kl", "agree_train"}
    loss.backward()
    assert model.state_in.weight.grad is not None


def test_gate_penalty_reaches_the_selector(many_layer_cache):
    layers = discover_layers(many_layer_cache)
    head = LMHead.load(many_layer_cache, "cpu")
    model = ChunkAutoencoder(
        state_dim=64,
        layers=len(layers),
        chunk_len=8,
        latent_size=64,
        width=16,
        depth=1,
        head_feature=True,
        layer_gate=True,
        gate_width=16,
    )
    cells = batch(many_layer_cache, layers)
    loss, stats = train_stage1.stage1_loss(model, cells, head, config(layer_gate=True, gate_l1=1.0))
    assert "gate_l1" in stats
    assert len(stats["gates"]) == len(layers)
    assert stats["gates"][-1] == 1.0  # the final layer is pinned open
    loss.backward()
    assert model.selector.bias.grad is not None
    assert (model.selector.bias.grad[:-1] > 0).all()


def test_loss_without_the_gate_has_no_gate_stats(tiny_cache):
    layers = discover_layers(tiny_cache)
    head = LMHead.load(tiny_cache, "cpu")
    model = ChunkAutoencoder(
        state_dim=64, layers=len(layers), chunk_len=8, latent_size=64, width=16, depth=1, head_feature=True
    )
    _, stats = train_stage1.stage1_loss(model, batch(tiny_cache, layers), head, config())
    assert "gate_l1" not in stats


def legacy_state_dict(model: ChunkAutoencoder) -> dict:
    """Rename a modern state dict back to the attribute names the legacy ae_gate.py checkpoint used."""
    out = {}
    for key, value in model.state_dict().items():
        for new, old in LEGACY_NAMES:
            if key.startswith(new):
                out[old + key[len(new) :]] = value
                break
        else:
            raise KeyError(key)
    return out


def test_legacy_checkpoint_names_still_load():
    kwargs = {"state_dim": 64, "layers": 4, "chunk_len": 8, "latent_size": 64, "width": 16, "depth": 1}
    source = ChunkAutoencoder(head_feature=True, **kwargs)
    target = ChunkAutoencoder(head_feature=True, **kwargs)
    missing, skipped = load_weights(target, legacy_state_dict(source), legacy=True)
    assert not missing
    assert not skipped
    torch.manual_seed(0)
    cells, head_rows = torch.randn(2, 32, 64), torch.randn(2, 8, 64)
    with torch.no_grad():
        assert torch.allclose(source.encode(cells, head_rows)[0], target.encode(cells, head_rows)[0])


def test_middle_row_error_ignores_pruned_layers():
    model = ChunkAutoencoder(state_dim=8, layers=3, chunk_len=2, latent_size=8, width=16, depth=1, layer_gate=True)
    cells = torch.zeros(1, 6, 8)
    cells[:, :2] = 100.0  # a pruned layer whose reconstruction is nowhere near
    decoded = torch.zeros(1, 6, 8)
    gates = torch.tensor([[0.0, 1.0, 1.0]])
    with_gate = train_stage1.middle_row_error(decoded, cells, final_rows=4, model=model, gates=gates)
    without_gate = train_stage1.middle_row_error(decoded, cells, final_rows=4, model=model, gates=None)
    assert float(with_gate) == 0.0  # layer 0 is off, so its rows are not scored
    assert float(without_gate) > 0.0

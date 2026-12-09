"""The layer selector and its integration into the stage-1 autoencoder."""

import numpy as np
import pytest
import torch

from gister.data import StateCache
from gister.data.cache import discover_layers, parse_layer_spec
from gister.models.stage1 import ChunkAutoencoder
from gister.selection import LayerSelector, gate_cells, selected_layers

DIM, LAYERS, CHUNK, WIDTH = 32, 7, 8, 16


def cells(batch: int = 3) -> torch.Tensor:
    return torch.randn(batch, LAYERS * CHUNK, DIM)


def test_gates_are_independent_sigmoids_not_a_softmax():
    selector = LayerSelector(DIM, LAYERS, CHUNK, hidden=WIDTH)
    with torch.no_grad():
        selector.keys.zero_()
    gates = selector.gates(cells())
    assert gates.shape == (3, LAYERS)
    # The final layer is the drafter's target, so its gate is pinned at 1; the rest sit at 0.5 with a zero bias.
    assert torch.allclose(gates[:, :-1], torch.full_like(gates[:, :-1], 0.5))
    assert (gates[:, -1] == 1).all()
    with torch.no_grad():
        selector.bias.fill_(3.0)
    # A softmax over layers would sum to 1; independent sigmoids let every selectable layer be on.
    assert (selector.gates(cells())[:, :-1] > 0.9).all()


def test_l1_penalty_lowers_every_gate():
    selector = LayerSelector(DIM, LAYERS, CHUNK, hidden=WIDTH)
    selector.l1(selector.gates(cells())).backward()
    # d mean(gate) / d bias = gate * (1 - gate) > 0, so gradient descent pushes every selectable gate down.
    assert selector.bias.grad is not None
    assert (selector.bias.grad[:-1] > 0).all()
    assert selector.bias.grad[-1] == 0  # the pinned final layer gets no sparsity pressure
    assert selector.keys.grad is not None


def test_gate_cells_repeats_per_position():
    gates = torch.tensor([[0.0, 1.0]])
    expanded = gate_cells(gates, chunk_len=3)
    assert expanded.shape == (1, 6, 1)
    assert expanded.flatten().tolist() == [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]


def test_selected_layers_reports_mean_gates():
    gates = torch.tensor([[0.9, 0.2, 0.5]])
    report = selected_layers(gates, (18, 24, 30))
    assert report["keep"] == [18, 30]
    assert report["mean_gate"] == pytest.approx({"18": 0.9, "24": 0.2, "30": 0.5})
    assert report["active_fraction"] == pytest.approx(2 / 3)


def test_autoencoder_without_a_gate_keeps_the_plain_state_dict():
    model = ChunkAutoencoder(state_dim=DIM, layers=4, chunk_len=CHUNK, latent_size=64, width=WIDTH, depth=1)
    assert model.selector is None
    assert not any(key.startswith("selector") for key in model.state_dict())
    other = ChunkAutoencoder(state_dim=DIM, layers=4, chunk_len=CHUNK, latent_size=64, width=WIDTH, depth=1)
    other.load_state_dict(model.state_dict())


def test_gated_autoencoder_shapes_and_gate_gradient():
    model = ChunkAutoencoder(
        state_dim=DIM,
        layers=LAYERS,
        chunk_len=CHUNK,
        latent_size=64,
        width=WIDTH,
        depth=1,
        layer_gate=True,
        gate_width=WIDTH,
    )
    batch = cells()
    mean, log_var = model.encode(batch)
    assert mean.shape == (3, 4, 16)
    assert log_var.shape == mean.shape
    gates = model.gates(batch)
    assert gates is not None
    assert gates.shape == (3, LAYERS)
    assert bool(((gates >= 0) & (gates <= 1)).all())
    assert model.decode(mean).shape == batch.shape
    model.gates(batch).mean().backward()
    assert model.selector.bias.grad is not None


def test_gates_change_the_encoding():
    model = ChunkAutoencoder(
        state_dim=DIM,
        layers=LAYERS,
        chunk_len=CHUNK,
        latent_size=64,
        width=WIDTH,
        depth=1,
        layer_gate=True,
        gate_width=WIDTH,
    )
    batch = cells()
    with torch.no_grad():
        open_mean, _ = model.encode(batch)
        model.selector.bias.fill_(-30.0)  # every gate ~ 0: the encoder sees only its position embeddings
        closed_mean, _ = model.encode(batch)
    assert not torch.allclose(open_mean, closed_mean)


def test_parse_layer_spec_covers_the_final_layer_once():
    assert parse_layer_spec("all") == tuple(range(37))
    assert parse_layer_spec("ALL") == tuple(range(37))
    assert parse_layer_spec("0:36:2") == tuple(range(0, 37, 2))
    assert 36 in parse_layer_spec("0:36:4")
    assert parse_layer_spec("18,24,30,36") == (18, 24, 30, 36)
    assert parse_layer_spec("18,24,30") == (18, 24, 30, 36)


def test_discover_layers_and_subset_reading(many_layer_cache):
    assert discover_layers(many_layer_cache) == (0, 6, 12, 18, 24, 30, 36)
    cache = StateCache(many_layer_cache, "train", (12, 36))
    chunk = cache.chunk(np.array([0, 1]), CHUNK)
    assert chunk.shape == (2, 2 * CHUNK, 64)  # state dim from the fixture cache

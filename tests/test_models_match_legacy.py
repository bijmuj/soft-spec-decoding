"""Each model must compute the same function as its legacy class once the legacy weights are renamed, and (where
construction order was kept) draw the same initial weights from the same seed."""

import ae_gate
import plan_full
import plan_gist
import pytest
import stage2
import torch

from gister.checkpoints import load_weights, rename_legacy_keys
from gister.models import ChunkAutoencoder, GistDenoiser, GistEncoder, NextChunkPredictor, SpanDecoder

D, WIDTH, B = 64, 32, 3
torch.set_grad_enabled(False)


def assert_same_init(legacy_module, new_module):
    renamed = rename_legacy_keys(legacy_module.state_dict(), type(new_module).LEGACY_RENAMES)
    own = new_module.state_dict()
    assert renamed.keys() == own.keys()
    for key in own:
        assert torch.equal(renamed[key], own[key]), key


def ported(legacy_module, new_module):
    load_weights(new_module, legacy_module.state_dict(), legacy=True)
    return legacy_module.eval(), new_module.eval()


@pytest.mark.parametrize("head_feature", [False, True])
def test_chunk_autoencoder(head_feature):
    torch.manual_seed(0)
    legacy = ae_gate.AE(D, 4, 8, 128, d=WIDTH, depth=2, headfeat=head_feature)
    torch.manual_seed(0)
    new = ChunkAutoencoder(D, 4, 8, 128, width=WIDTH, depth=2, head_feature=head_feature)
    assert_same_init(legacy, new)
    legacy, new = ported(legacy, new)
    cells, head_rows = torch.randn(B, 32, D), torch.randn(B, 8, D)
    for got, want in zip(new.encode(cells, head_rows), legacy.encode(cells, None, head_rows), strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    latent = torch.randn(B, 4, 32)
    torch.testing.assert_close(new.decode(latent), legacy.decode(latent), rtol=0, atol=0)


@pytest.mark.parametrize("history", [1, 2])
def test_next_chunk_predictor_plain(history):
    torch.manual_seed(0)
    legacy = stage2.Search(4, 16, WIDTH, 2, history, raw=32, D=D)
    torch.manual_seed(0)
    new = NextChunkPredictor(4, 16, WIDTH, 2, history, chunk_rows=32, state_dim=D)
    assert_same_init(legacy, new)
    legacy, new = ported(legacy, new)
    inputs = (torch.randn(B, 4 * history, 16), torch.randn(B, 4, 16), torch.rand(B), torch.randn(B, 32, D))
    torch.testing.assert_close(new(*inputs), legacy(*inputs), rtol=0, atol=0)


def test_next_chunk_predictor_direct():
    legacy = stage2.Search(4, 16, WIDTH, 2, 1, raw=32, D=D, out_dim=D)
    legacy.nq = 8
    legacy.pos = torch.nn.Parameter(torch.randn(4 + 8, WIDTH) * 0.02)
    new = NextChunkPredictor(4, 16, WIDTH, 2, 1, chunk_rows=32, state_dim=D, direct_outputs=8)
    legacy, new = ported(legacy, new)
    inputs = (torch.randn(B, 4, 16), torch.zeros(B, 8, 16), torch.zeros(B), torch.randn(B, 32, D))
    torch.testing.assert_close(new(*inputs), legacy(*inputs), rtol=0, atol=0)


def test_next_chunk_predictor_context_as_keys_and_values():
    context_rows = 2 * 6
    legacy = stage2.Search(4, 16, WIDTH, 2, 1, raw=32, D=D, kvc=context_rows)
    del legacy.body
    new = NextChunkPredictor(4, 16, WIDTH, 2, 1, chunk_rows=32, state_dim=D, context_rows=context_rows)
    legacy, new = ported(legacy, new)
    chunk, context = torch.randn(B, 32, D), torch.randn(B, context_rows, D)
    context[0, :3] = 0  # rows outside the answer are zero in the data
    padding = context.abs().sum(-1) == 0
    history, x_t, t = torch.randn(B, 4, 16), torch.randn(B, 4, 16), torch.rand(B)
    want = legacy(history, x_t, t, torch.cat([chunk, context], 1))
    torch.testing.assert_close(new(history, x_t, t, chunk, context, padding), want, rtol=0, atol=0)


def test_gist_encoder():
    torch.manual_seed(0)
    legacy = plan_gist.PlanEnc(4, D, 6, d=WIDTH, depth=2)
    torch.manual_seed(0)
    new = GistEncoder(4, D, 6, width=WIDTH, depth=2)
    assert_same_init(legacy, new)
    legacy, new = ported(legacy, new)
    rows, inside = torch.randn(B, 32, D), torch.rand(B, 32) > 0.3
    torch.testing.assert_close(new(rows, inside), legacy(rows, inside), rtol=0, atol=0)


@pytest.mark.parametrize(("context_positions", "masked"), [(0, False), (5, False), (0, True)])
def test_span_decoder(context_positions, masked):
    torch.manual_seed(0)
    legacy = plan_full.SpanDec(4, 6, D, d=WIDTH, depth=2, C=context_positions, mdm=masked)
    torch.manual_seed(0)
    new = SpanDecoder(4, 6, D, width=WIDTH, depth=2, context_positions=context_positions, masked=masked)
    assert_same_init(legacy, new)
    legacy, new = ported(legacy, new)
    gist, chunk = torch.randn(B, 4, 6), torch.randn(B, 32, D)
    context = torch.randn(B, 2 * context_positions, D) if context_positions else None
    known_rows, known = (torch.randn(B, 32, D), torch.rand(B, 32) > 0.5) if masked else (None, None)
    torch.testing.assert_close(
        new(gist, chunk, context, known_rows, known), legacy(gist, chunk, context, known_rows, known), rtol=0, atol=0
    )


def test_gist_denoiser():
    torch.manual_seed(0)
    legacy = plan_full.GistFlow(4, 6, D, 5, d=WIDTH, depth=2)
    torch.manual_seed(0)
    new = GistDenoiser(4, 6, D, 5, width=WIDTH, depth=2)
    assert_same_init(legacy, new)
    legacy, new = ported(legacy, new)
    chunk, context = torch.randn(B, 32, D), torch.randn(B, 10, D)
    x_t, t = torch.randn(B, 4, 6), torch.rand(B)
    torch.testing.assert_close(new(chunk, context, x_t, t), legacy(chunk, context, x_t, t), rtol=0, atol=0)
    got = new.sample(chunk, context, 4, torch.Generator().manual_seed(0), 3.0)
    want = legacy.sample(chunk, context, 6, 4, torch.Generator().manual_seed(0), 3.0)
    torch.testing.assert_close(got, want, rtol=0, atol=0)
    want_det = plan_full.unit(legacy(chunk, context, torch.zeros(B, 4, 6), torch.zeros(B)))
    torch.testing.assert_close(new.predict(chunk, context), want_det, rtol=0, atol=0)


def test_unknown_legacy_key_is_an_error():
    with pytest.raises(KeyError, match="no rename rule"):
        rename_legacy_keys({"mystery.weight": torch.zeros(1)}, GistEncoder.LEGACY_RENAMES)

import pytest
import torch

from data.seq_tasks import MotifTask, StretchTask, make_task
from model.baselines import IndexSeq2Seq, MaskedCanvas
from model.diffusion import CoeffDenoiser, GaussianDiffusion
from model.signal_codec import SignalCodec


def test_stretch_token_at_a_fixed_index_changes_with_length():
    task = StretchTask(vocab_size=8)
    a = task.sample(1, 16, 16).tgt[0]
    b = task.sample(1, 32, 32).tgt[0]
    # Same continuous ramp, different grids: index 8 is not the same token.
    assert a[8].item() != b[8].item()
    assert a[0].item() == b[0].item()


def test_motif_events_survive_a_length_change():
    task = MotifTask(vocab_size=6, n_events=3, width=0.06)
    g = torch.Generator().manual_seed(0)
    latent = task.sample_latent(4, g)
    short = task.render_src(latent, 16)
    long = task.render_src(latent, 48)
    # Every event label that appears in the long render also appears in the short one,
    # or the short grid missed a narrow event. With this width and 3 events, short
    # renders should still contain the labels.
    for i in range(4):
        labels = set(latent["labels"][i].tolist())
        assert labels <= set(long[i].tolist())
        assert labels & set(short[i].tolist())


def test_length_cue_is_in_the_first_label():
    task = make_task("reverse", vocab_size=6, n_events=3, length_choices=[16, 24, 32, 40])
    g = torch.Generator().manual_seed(2)
    latent = task.sample_latent_for_length(8, 24, g)
    assert torch.equal(latent["labels"][:, 0], torch.full((8,), 2))
    assert torch.equal(task.target_length(latent), torch.full((8,), 24))
    src = task.render_src(latent, 32)
    # The cue is a source event, so the source rendering contains label 2.
    assert (src == 2).any()


def test_reverse_is_not_a_copy():
    task = make_task("reverse", vocab_size=6, n_events=3)
    g = torch.Generator().manual_seed(1)
    batch = task.sample(32, 24, 24, g)
    assert not torch.equal(batch.src, batch.tgt)


def test_codec_readout_length_is_chosen_after_encoding():
    torch.manual_seed(0)
    model = SignalCodec(vocab_size=6, n_embd=16, n_basis=8, n_layer=1, n_head=2)
    tokens = torch.randint(0, 6, (3, 20))
    coef = model.encode(tokens)
    assert coef.shape == (3, 8, 16)
    for K in (12, 20, 28):
        logits = model.decode_logits(coef, K)
        assert logits.shape == (3, K, 6)


def test_fixed_fit_grid_still_decodes_at_a_chosen_length():
    torch.manual_seed(0)
    model = SignalCodec(vocab_size=6, n_embd=16, n_basis=8, n_layer=1, n_head=2, fit_grid=24)
    tokens = torch.randint(0, 6, (2, 18))
    coef = model.encode(tokens)
    assert coef.shape == (2, 8, 16)
    assert model.decode_logits(coef, 30).shape == (2, 30, 6)


def test_diffusion_shapes_and_canvas_refuses_another_length():
    diff = GaussianDiffusion(steps=5)
    den = CoeffDenoiser(n_basis=8, n_embd=16, n_layer=1, n_head=2)
    src = torch.randn(2, 8, 16)
    t = torch.tensor([0, 4])
    noise = torch.randn_like(src)
    xt = diff.q_sample(src, t, noise)
    eps = den(xt, t, src)
    assert eps.shape == src.shape

    canvas = MaskedCanvas(vocab_size=6, k_canvas=16, n_embd=16, n_layer=1, n_head=2)
    src_tok = torch.randint(0, 6, (2, 10))
    tgt = torch.randint(0, 6, (2, 16))
    loss = canvas.loss(src_tok, tgt)
    assert loss.ndim == 0
    with pytest.raises(ValueError):
        canvas.logits(src_tok, torch.zeros(2, 12, dtype=torch.long))

    index = IndexSeq2Seq(vocab_size=6, max_len=40, n_embd=16, n_layer=1, n_head=2)
    src_tok = torch.randint(0, 6, (2, 10))
    tgt_in = torch.randint(0, 6, (2, 5))
    short = index.logits(src_tok, tgt_in, 16)
    long = index.logits(src_tok, tgt_in, 32)
    assert short.shape == (2, 5, 6)
    assert not torch.equal(short, long)
    assert index.generate(src_tok, 16).shape == (2, 16)


@pytest.mark.parametrize("attention", ["discrete", "continuous"])
def test_denoiser_uses_the_source_and_every_parameter(attention):
    torch.manual_seed(0)
    den = CoeffDenoiser(n_basis=8, n_embd=16, n_layer=2, n_head=2, attention=attention)
    x, src, t = torch.randn(2, 8, 16), torch.randn(2, 8, 16), torch.tensor([0, 4])
    out = den(x, t, src)
    assert out.shape == x.shape
    assert not torch.allclose(out, den(x, t, src + 1.0))
    out.square().mean().backward()
    assert all(p.grad is not None for p in den.parameters())


def test_centred_layout_is_symmetric_and_default_unchanged():
    from model.attn_continuous import ContinuousBasis
    from model.positional import basis_centers, set_layout, time_grid
    assert torch.allclose(time_grid(4), torch.tensor([0.0, 0.25, 0.5, 0.75]))
    assert torch.allclose(basis_centers(3), torch.tensor([0.0, 0.5, 1.0]))
    set_layout("centred")
    try:
        assert torch.allclose(time_grid(4), torch.tensor([0.125, 0.375, 0.625, 0.875]))
        gain = ContinuousBasis(16).G(24, "cpu", torch.float64).norm(dim=1)
        assert torch.allclose(gain[0], gain[-1])     # first and last coefficient equally determined
    finally:
        set_layout("left")

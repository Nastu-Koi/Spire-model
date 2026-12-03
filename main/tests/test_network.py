import pytest
import torch
from dataclasses import replace

from main.network.config import ModelConfig
from main.network.model import PolicyNetwork
from main.network.policy import prepare_decisions
from main.play.wire import Sent, pack, tables, unpack
from main.tests.test_encoding import build, duel, map_frame


DEVICES = ["cpu", pytest.param("cuda", marks=[pytest.mark.cuda,
           pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")])]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.filterwarnings("error::UserWarning")
def test_encoder_precision_override_and_gradient_direction(device):
    frames = [duel("enemy:0"), map_frame()]
    model, vocab = build(frames)
    encoder = model.to(device).encoder
    batch = prepare_decisions(vocab, frames)[1].batch.to(device)
    target = torch.randn(sum(batch.host_lengths), model.config.hidden_size, device=device)

    def forward_backward():
        encoder.zero_grad(set_to_none=True)
        out = encoder(batch)
        (out * target).sum().backward()
        grad = torch.cat([p.grad.flatten() for p in encoder.parameters() if p.grad is not None])
        return out.detach(), grad

    exact, fp32_grad = forward_backward()
    with torch.autocast(device, dtype=torch.bfloat16):
        _, bf16_grad = forward_backward()
        encoder.config = replace(encoder.config, encoder_precision="fp32")
        torch.testing.assert_close(encoder(batch), exact, rtol=0, atol=0)
    assert torch.nn.functional.cosine_similarity(fp32_grad, bf16_grad, dim=0) >= 0.995


@pytest.mark.parametrize("device", DEVICES)
def test_bf16_encoder_tables_cold_incremental_and_warm(device):
    frames = [duel("enemy:0"), map_frame()]
    model, vocab = build(frames)
    model.to(device)
    cache = tables(model, 1)
    sent = Sent(0)
    projections = []
    hook = model.encoder.projection.register_forward_hook(lambda _, args, out: projections.append(out.dtype))
    with torch.no_grad():
        _, all_decisions = prepare_decisions(vocab, frames)
        expected = model.choose(all_decisions.to(device), sample=False, distributions=True)[3]
        with torch.autocast(device, dtype=torch.bfloat16):
            for step, subset in enumerate((frames[:1], frames, frames)):
                obs, dense = prepare_decisions(vocab, subset)
                arrived, _ = unpack([pack(dense, obs, sent)], cache)
                if step == 2:
                    assert not len(arrived.batch.new_token_rows) and not arrived.batch.programs
                if step:
                    assert cache.nodes or arrived.batch.programs
                actual = model.choose(arrived, sample=False, distributions=True)[3]
                direct = model.choose(dense.to(device), sample=False, distributions=True)[3]
                assert actual.dtype == torch.float32
                torch.testing.assert_close(actual, direct, rtol=0, atol=0.02)
                if step:
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0.04)
                    assert torch.equal(actual.argmax(-1), expected.argmax(-1))
    hook.remove()
    assert projections[0] == torch.float32 and set(projections[1:]) == {torch.bfloat16}
    assert cache.tokens.dtype == cache.program_vectors.dtype == torch.float32
    assert all(nodes.dtype == torch.float32 for nodes, _ in cache.nodes.values())


@pytest.mark.parametrize("device", DEVICES)
def test_bf16_private_attention_masks_gradients_and_fp32_heads(device):
    torch.manual_seed(51)
    model = PolicyNetwork(ModelConfig.tiny()).to(device)
    critic = model.value_head
    with torch.no_grad():
        for layer in (critic.projection, critic.combat.output, critic.outside.output, critic.aux_combat[-1]):
            layer.weight.normal_(std=0.05)
    state = torch.randn(3, 64, device=device, requires_grad=True)
    public = torch.randn(3, 4, 64, device=device, requires_grad=True)
    priv = torch.ones(3, 3, 4, dtype=torch.long, device=device)
    priv[1] = 0
    mask = torch.tensor([[False]*4, [True]*4, [True, False, True, False]], device=device)
    phase = torch.tensor([True, True, False], device=device)
    kwargs = dict(public=public, public_valid=mask, with_aux=True)
    expected = critic(state, phase, priv, **kwargs)
    with torch.autocast(device, dtype=torch.bfloat16):
        actual = critic(state, phase, priv, **kwargs)
        fused = critic._fused(state, priv, public, mask)
    assert torch.equal(fused[1], state[1])
    for got, ref in zip(actual, expected):
        assert got.dtype == torch.float32
        torch.testing.assert_close(got, ref, atol=0.01, rtol=0.01)
    sum(x.sum() for x in actual).backward()
    assert torch.isfinite(state.grad).all() and torch.isfinite(public.grad).all()
    assert torch.count_nonzero(public.grad[:2]) == 0
    assert public.grad[2].abs().sum() > 0
    for p in critic.parameters():
        assert p.grad is not None and p.grad.isfinite().all()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("grad", [False, True])
def test_fields_full_graph_under_autocast(device, grad):
    model, vocabulary = build([map_frame()])
    fields = prepare_decisions(vocabulary, [map_frame()])[1].batch.tokens.to(device)
    encoder = model.to(device).encoder
    compiled = torch.compile(encoder.fields, dynamic=True, fullgraph=True,
                             backend="inductor" if device == "cuda" else "eager")
    with torch.set_grad_enabled(grad), torch.autocast(device, dtype=torch.bfloat16):
        ref = encoder.fields(fields)
        got = compiled(fields)
        torch.testing.assert_close(got, ref, rtol=0.02, atol=0.03)
        if grad:
            got.sum().backward()
            assert encoder.numeric[0].weight.grad.isfinite().all()


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_critic_compile_lifecycle():
    model = PolicyNetwork(ModelConfig.tiny()).cuda().enable_compile()
    keys = tuple(model.state_dict())
    head = model.value_head
    state = torch.randn(3, 64, device="cuda")
    flags = torch.ones(3, device="cuda", dtype=torch.bool)
    private = torch.ones(3, 4, 4, device="cuda", dtype=torch.long)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        head(state, flags, private, any_combat=True).sum().backward()
        model.eval()
        with torch.no_grad():
            head(state, flags, private, any_combat=True)
    assert callable(head._compiled_fused) and callable(head._compiled_infer_fused)
    assert tuple(model.state_dict()) == keys
    model.enable_compile(False)
    assert head._compiled_fused is head._compiled_infer_fused is None
    model.enable_compile()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        head(state, flags, private, any_combat=True)
    model.cpu()
    assert head._compiled_fused is head._compiled_infer_fused is None

"""``flow_pass`` is openpi's training forward, and the AEFD step keeps the expert frozen.

Three claims about the one pass the final method is made of. Each fails silently if it is wrong:

1. ``flow_pass`` computes what ``PI0Pytorch.forward`` computes with the loss removed. If it did not,
   the student's decode and the frozen reference's would be two decision functions, and the
   difference AEFD minimises would be this repository's code rather than the two representations.
2. Freezing the action expert leaves the gradient on the VLM -- the last transformer layer's ``k_proj``
   and ``v_proj`` and the vision tower included -- and hands the expert no gradient slot at all. If it
   did not, the final method would be the no-op of docs §5.2 item 1: the loss would keep logging an
   AEFD number while nothing but the demonstration term trained.
3. The reference forward under ``torch.inference_mode`` builds no graph. If it did, the target would
   cost a second activation set of the whole joint pass on every step, for a tensor the loss only
   subtracts from.

The model is the ``dummy`` gemma pair on the card, the two camera slots filled with fabricated frames
and the third masked out, so no tokenizer, dataset or checkpoint is needed. openpi's projector width is
hardcoded to ``gemma_2b``'s, so the dummy pair needs one width adapter before images and language
tokens can be concatenated at all (``widen_projector``). The model is built once per fixture: tests 1
and 3 share a build that neither mutates, and the gradient test gets its own, so ``requires_grad``, the
training flag and gradient checkpointing cannot leak between tests.

GPU-only, because the arithmetic under test is bf16: on the CPU bf16 is a different arithmetic with a
different rounding order, and a forward there takes longer than this whole file does on the card.
"""
from __future__ import annotations

import contextlib
from collections.abc import Iterator

import pytest
import torch
from openpi.models.model import Observation
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from torch import nn

from aefd.flow import flow_pass, flow_samples_pass, set_attention
from aefd.model import CAMERA_SLOTS, PAD_SLOT, freeze_unused_parameters, model_config
from aefd.train import flow_terms, is_expert_param, sd_row_loss

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the arithmetic under test is the card's")

DEVICE = "cuda"
BATCH, HORIZON = 2, 8
#: the vision tower's resolution (openpi leaves nothing to resize) and a prompt far shorter than the
#: 200-token budget, whose row 1 loses three tokens to padding so the pad masks are not uniformly true
SIDE, PROMPT, PADDED = 224, 12, 3
#: every parameter openpi's ``forward`` hands a float32 tensor without casting it: the action expert's
#: outer projections (the flow state, the timestep MLP, the head's input) and the adaRMS
#: conditioning linear inside each expert norm, which that float32 timestep MLP feeds
FLOAT32_PARTS = ("action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out", "layernorm.dense", "norm.dense")


def build() -> PI0Pytorch:
    """A pi0.5 of the ``dummy`` config on the card, in a dtype arrangement openpi's forward runs in.

    The dtype partition is forced by ``PI0Pytorch.forward``, which casts no tensor on its way into
    the action expert: it hands the float32 flow state to ``action_in_proj``, the float32 timestep
    MLP's output to every adaRMS ``dense``, and the float32 ``suffix_out`` to ``action_out_proj``.
    Those parameters are therefore float32 -- the arrangement ``flow_pass``'s docstring describes for
    a released checkpoint, where openpi's loader converts only the paligemma -- and everything else,
    including the expert transformer that receives the bf16 suffix, keeps the paligemma's bf16. That
    is also what makes the test a test of ``flow_pass``'s bf16 branch: its ``suffix.to(bfloat16)`` is
    on the path, not a no-op.
    """
    torch.manual_seed(0)
    config = model_config(action_horizon=HORIZON, paligemma_variant="dummy", action_expert_variant="dummy")
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device(DEVICE):
            model = PI0Pytorch(config)
    finally:
        torch.set_default_dtype(default)
    model.to(dtype=torch.bfloat16)
    for name, parameter in model.named_parameters():
        if any(part in name for part in FLOAT32_PARTS):
            parameter.data = parameter.data.to(dtype=torch.float32)
    widen_projector(model)
    set_attention(model)
    return model.eval()


def widen_projector(model: PI0Pytorch) -> None:
    """Re-point openpi's SigLIP projector at the dummy text width.

    ``PaliGemmaWithExpertModel`` hardcodes the projector's output at 2048, ``gemma_2b``'s width,
    whatever the text model's width is. With the ``dummy`` variant's 64-wide language model,
    ``embed_prefix`` therefore cannot even concatenate image and language tokens: it fails inside
    ``torch.cat`` before any of the arithmetic these tests pin. The replacement is the same
    ``nn.Linear`` at the text width, so image tokens enter the joint pass in the language model's own
    width and every statement after the projector is openpi's.
    """
    paligemma = model.paligemma_with_expert.paligemma
    original = paligemma.multi_modal_projector.linear
    paligemma.multi_modal_projector.linear = nn.Linear(
        original.in_features, paligemma.config.text_config.hidden_size,
        dtype=original.weight.dtype, device=original.weight.device)


def observation(seed: int, *, image_gain: float = 1.0) -> Observation:
    """A fabricated observation in the shape ``Inputs.observation`` produces.

    Two camera slots in the batch's order carry [-1, 1] frames and the third is openpi's zero image
    with its mask false, which is pi05_libero's layout. ``image_gain`` scales the frames only, so
    ``observation(0)`` and ``observation(0, image_gain=0.8)`` are one physical state and one prompt
    under two renders -- the pair AEFD is defined on.
    """
    generator = torch.Generator().manual_seed(seed)
    images = {slot: ((torch.rand((BATCH, 3, SIDE, SIDE), generator=generator, dtype=torch.float32) * 2 - 1)
                     * image_gain).to(DEVICE)
              for slot in CAMERA_SLOTS}
    images[PAD_SLOT] = torch.zeros_like(images[CAMERA_SLOTS[0]])
    masks = {slot: torch.ones(BATCH, dtype=torch.bool, device=DEVICE) for slot in CAMERA_SLOTS}
    masks[PAD_SLOT] = torch.zeros(BATCH, dtype=torch.bool, device=DEVICE)
    tokens = torch.randint(0, 200_000, (BATCH, PROMPT), generator=generator, dtype=torch.int64).to(DEVICE)
    token_mask = torch.ones((BATCH, PROMPT), dtype=torch.bool, device=DEVICE)
    token_mask[1, -PADDED:] = False
    state = torch.randn((BATCH, 32), generator=generator, dtype=torch.float32).to(DEVICE)
    return Observation(images=images, image_masks=masks, state=state,
                       tokenized_prompt=tokens, tokenized_prompt_mask=token_mask)


def flow_batch(model: PI0Pytorch, *, seed: int = 1) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(actions, noise, time)`` in pi0.5's widths: one draw, shared by both decodes.

    AEFD compares two decision functions at one point of one flow, so the flow state and the time are
    drawn once per step and reused -- routines that draw their own would compare two draws.
    """
    generator = torch.Generator().manual_seed(seed)
    shape = (BATCH, HORIZON, model.config.action_dim)
    actions = torch.randn(shape, generator=generator, dtype=torch.float32).to(DEVICE)
    noise = torch.randn(shape, generator=generator, dtype=torch.float32).to(DEVICE)
    time = torch.rand(BATCH, generator=generator, dtype=torch.float32).to(DEVICE)
    return actions, noise, time


def gradient_norm(model: PI0Pytorch, *parts: str) -> float:
    """L2 norm of the one parameter whose name contains every one of ``parts``.

    Selected by name, and the selector has to match exactly one tensor: a name that matches nothing,
    or matches the action expert's twin layer, would make the caller's assertion vacuous.
    """
    matches = [(name, parameter) for name, parameter in model.named_parameters()
               if all(part in name for part in parts)]
    assert len(matches) == 1, [name for name, _ in matches]
    name, parameter = matches[0]
    assert parameter.grad is not None, name
    return parameter.grad.norm().item()


@contextlib.contextmanager
def deterministic_preprocessing(model: PI0Pytorch) -> Iterator[None]:
    """Force openpi's preprocessing onto its ``train=False`` branch for both passes.

    ``PI0Pytorch.forward`` hardcodes ``train=True``, which crops, rotates and colour-jitters every
    non-wrist camera on every call. Comparing two calls would then measure two augmentation draws
    instead of two implementations of one pass. ``flow_pass`` already passes ``train=False``
    (``aefd.flow.preprocess``), so pinning the instance method leaves both sides on the clean branch
    of the same function, and the patch is removed on the way out: the model is shared.
    """
    original = model._preprocess_observation

    # ``forward`` asks for ``train=True``; the augmentation draw is the only thing being taken out
    def clean(observation, *, train: bool = True):
        return original(observation, train=False)

    model._preprocess_observation = clean
    try:
        yield
    finally:
        del model._preprocess_observation


@pytest.fixture(scope="module")
def model() -> PI0Pytorch:
    """The build tests 1 and 3 share; neither changes a mode, a flag or ``requires_grad``."""
    return build()


@pytest.fixture(scope="module")
def trainable_model() -> PI0Pytorch:
    """The gradient test's own build, which it freezes the expert of and enables checkpointing on."""
    return build()


@torch.inference_mode()
def test_capturable_prefix_matches_openpi_including_padding(model):
    from aefd.eval.graphs import graph_prefix
    from aefd.flow import preprocess

    inputs = preprocess(model, observation(seed=8), trim_masked=True)[:4]
    expected = model.embed_prefix(*inputs)
    actual = graph_prefix(model, *inputs)
    for a, b in zip(actual, expected, strict=True):
        assert a.dtype == b.dtype
        assert torch.equal(a, b)


def test_flow_pass_is_openpis_training_forward_without_the_loss(model):
    """If this failed, the reference and the student would be two decision functions.

    ``torch.equal``, atol 0 -- bit-exact, not ``assert_close``. Both sides are openpi's statements on
    the same tensors -- the same embeddings, the same 4D mask, the same position ids, the same
    checkpointed joint pass, the same head -- so any nonzero ``atol`` would be hiding a difference in
    the computation rather than admitting to one. ``PI0Pytorch.forward`` returns the elementwise
    flow-matching error; taking the same reduction over the velocity ``flow_pass`` returns has to
    reproduce that tensor exactly.
    """
    actions, noise, time = flow_batch(model)
    x_t, u_t = flow_terms(actions, noise, time)
    obs = observation(seed=0)
    set_attention(model, "eager")
    try:
        with deterministic_preprocessing(model), torch.no_grad():
            velocity = flow_pass(model, obs, x_t, time)
            loss = model.forward(obs, actions, noise, time)
    finally:
        set_attention(model, "sdpa")
    assert torch.equal(loss, torch.nn.functional.mse_loss(u_t, velocity, reduction="none"))
    assert velocity.shape == (BATCH, HORIZON, model.config.action_dim)
    assert velocity.dtype == torch.float32


def test_sdpa_attention_matches_eager_within_bf16_rounding(model):
    actions, noise, time = flow_batch(model)
    x_t, _ = flow_terms(actions, noise, time)
    obs = observation(seed=0)
    set_attention(model, "eager")
    try:
        with torch.no_grad():
            eager = flow_pass(model, obs, x_t, time)
    finally:
        set_attention(model, "sdpa")
    with torch.no_grad():
        sdpa = flow_pass(model, obs, x_t, time)
    torch.testing.assert_close(sdpa, eager, rtol=2e-2, atol=2e-2)


def test_freezing_unused_parameters_removes_ddp_unused_search_without_changing_math():
    model = build().cuda()
    model.train()
    model.gradient_checkpointing_enable()
    actions, noise, time = flow_batch(model)
    x_t, _ = flow_terms(actions, noise, time)
    obs = observation(seed=0)
    model.zero_grad(set_to_none=True)
    flow_pass(model, obs, x_t, time).pow(2).mean().backward()
    unused = {name for name, parameter in model.named_parameters()
              if parameter.requires_grad and parameter.grad is None}
    assert unused
    assert set(freeze_unused_parameters(model)) == unused
    model.zero_grad(set_to_none=True)
    flow_pass(model, obs, x_t, time).pow(2).mean().backward()
    assert all(parameter.grad is not None for parameter in model.parameters() if parameter.requires_grad)


def test_freezing_the_expert_leaves_the_vlm_a_gradient(trainable_model):
    """Freezing the expert must not end the graph and starve the VLM.

    The expert is frozen with ``requires_grad_(False)`` on every ``is_expert_param``,
    checkpointing is on, and the model is training -- so the backward has to recompute through
    frozen weights and still reach the VLM's last attention projections and the vision tower. The
    reference is a *different* observation decoded under ``inference_mode``: a target, exactly as
    ``aefd.train.direct_step`` produces it.
    """
    model = trainable_model
    actions, noise, time = flow_batch(model)
    x_t, _ = flow_terms(actions, noise, time)
    clean, perturbed = observation(seed=0), observation(seed=0, image_gain=0.8)

    model.gradient_checkpointing_enable()
    frozen = []
    for name, parameter in model.named_parameters():
        if is_expert_param(name):
            frozen.append(name)
            parameter.requires_grad_(False)
    # the partition has to be non-empty, or "no expert parameter has a gradient" is vacuous
    assert frozen
    model.train()

    student = flow_pass(model, perturbed, x_t, time)
    with torch.inference_mode():
        reference = flow_pass(model, clean, x_t, time)
    sd_row_loss(student, reference).mean().backward()

    # a frozen parameter never gets a gradient slot at all: None, not a zero tensor, which is why
    # this asserts None -- the trainer's optimizer and DDP filter on requires_grad, so a slot here
    # would mean the freeze had not been applied before they were built
    assert [name for name, parameter in model.named_parameters()
            if is_expert_param(name) and parameter.grad is not None] == []
    # §5.2 item 1 names layer 17, the deployed VLM's last layer; the index comes from the config
    # because this pair's VLM is four layers deep, not eighteen
    last = model.paligemma_with_expert.paligemma.config.text_config.num_hidden_layers - 1
    assert gradient_norm(model, f"language_model.layers.{last}.", "k_proj") > 0.0
    assert gradient_norm(model, f"language_model.layers.{last}.", "v_proj") > 0.0
    # the vision tower's first parameter, so the gradient crossed the whole tower and not its end
    assert gradient_norm(model, "vision_tower", "patch_embedding", "weight") > 0.0
    assert reference.requires_grad is False
    # a real pair -- one state and one prompt under two renders -- so the target is not the student's
    # own decode and the loss this test backpropagated was not identically zero
    assert not torch.equal(student, reference)


def test_the_reference_forward_builds_no_graph(model):
    """If this failed, every step would hold a second activation set for the target.

    ``aefd.train.direct_step`` wraps the frozen reference in ``torch.inference_mode`` and passes its
    output to ``sd_row_loss``, which detaches it: the target is read, never differentiated. A
    forward outside that context returns the same numbers and keeps the whole joint pass's graph
    alive until the backward: activation memory of a second decode, held for a tensor nothing in the
    step differentiates.
    """
    actions, noise, time = flow_batch(model)
    x_t, _ = flow_terms(actions, noise, time)
    obs = observation(seed=0)
    with torch.inference_mode():
        target = flow_pass(model, obs, x_t, time)
    with torch.enable_grad():
        student = flow_pass(model, obs, x_t, time)

    assert target.requires_grad is False
    assert student.requires_grad is True


def test_static_image_keys_matches_full_pass_within_bf16_rounding(model):
    """Dropping the permanently-masked third camera slot saves a third of vision+attention work losslessly."""
    actions, noise, time = flow_batch(model)
    x_t, _ = flow_terms(actions, noise, time)
    obs = observation(seed=0)
    with torch.no_grad():
        full = flow_pass(model, obs, x_t, time)
        trimmed = flow_pass(model, obs, x_t, time, image_keys=CAMERA_SLOTS)
    torch.testing.assert_close(trimmed, full, rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8
                    or not torch.backends.cuda.is_flash_attention_available(), reason="requires CUDA FlashAttention")
@torch.no_grad()
def test_v3_packed_flow_graph_matches_independent_flows_with_mixed_padding(model):
    from aefd.model import WRIST_MASKED_SLOTS

    obs = observation(seed=42)
    states, times = [], []
    for seed in (43, 44):
        actions, noise, time = flow_batch(model, seed=seed)
        states.append(flow_terms(actions, noise, time)[0])
        times.append(time)
    x, t = torch.stack(states), torch.stack(times)
    reference = torch.stack([flow_pass(model, obs, x[k], t[k], image_keys=WRIST_MASKED_SLOTS)
                             for k in range(2)])
    # Capture the production preprocessor, RoPE and attention graph without
    # paying for an Inductor build on every test run.
    packed = torch.compile(flow_samples_pass, backend="eager", fullgraph=True, dynamic=False)
    output = packed(model, obs, x, t, image_keys=WRIST_MASKED_SLOTS, packed=True)
    torch.testing.assert_close(output, reference, atol=2e-2, rtol=2e-2)
    x[1] += 3
    t[1] = 1 - t[1]
    changed = packed(model, obs, x, t, image_keys=WRIST_MASKED_SLOTS, packed=True)
    assert torch.equal(changed[0], output[0])
    assert not torch.equal(changed[1], output[1])


def test_wrist_masked_image_keys_matches_a_zero_wrist_slot_with_mask_false(model):
    """Dropping the wrist slot removes 256 tokens without changing the attention semantics."""
    import dataclasses

    from aefd.model import WRIST_MASKED_SLOTS, WRIST_SLOT

    actions, noise, time = flow_batch(model)
    x_t, _ = flow_terms(actions, noise, time)
    obs = observation(seed=0)
    masked = dataclasses.replace(
        obs,
        images=obs.images | {WRIST_SLOT: torch.zeros_like(obs.images[WRIST_SLOT])},
        image_masks=obs.image_masks | {WRIST_SLOT: torch.zeros_like(obs.image_masks[WRIST_SLOT])})
    with torch.no_grad():
        full = flow_pass(model, masked, x_t, time, image_keys=CAMERA_SLOTS)
        trimmed = flow_pass(model, obs, x_t, time, image_keys=WRIST_MASKED_SLOTS)
    torch.testing.assert_close(trimmed, full, rtol=1e-2, atol=1e-2)


def test_gradient_checkpointing_disable_skips_recomputation(trainable_model, monkeypatch):
    """``--no-grad-checkpoint`` must genuinely disable checkpointing even in ``train()`` mode."""
    import torch.utils.checkpoint as ckpt

    model = trainable_model
    actions, noise, time = flow_batch(model)
    x_t, _ = flow_terms(actions, noise, time)
    obs = observation(seed=0)

    calls = 0
    real_checkpoint = ckpt.checkpoint

    def counting_checkpoint(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_checkpoint(*args, **kwargs)

    monkeypatch.setattr(ckpt, "checkpoint", counting_checkpoint)
    was_enabled = model.gradient_checkpointing_enabled
    try:
        model.train()
        model.gradient_checkpointing_disable()
        model.zero_grad(set_to_none=True)
        out_off = flow_pass(model, obs, x_t, time, image_keys=CAMERA_SLOTS)
        out_off.pow(2).mean().backward()
        assert calls == 0

        model.gradient_checkpointing_enable()
        model.zero_grad(set_to_none=True)
        out_on = flow_pass(model, obs, x_t, time, image_keys=CAMERA_SLOTS)
        out_on.pow(2).mean().backward()
        assert calls > 0
        torch.testing.assert_close(out_off.detach(), out_on.detach(), rtol=0, atol=0)
    finally:
        if was_enabled:
            model.gradient_checkpointing_enable()
        else:
            model.gradient_checkpointing_disable()


def test_trimming_masked_prompt_padding_does_not_change_flow_output(model):
    import dataclasses
    actions, noise, time = flow_batch(model)
    x_t, _ = flow_terms(actions, noise, time)
    obs = observation(seed=0)
    tok = obs.tokenized_prompt
    mask = obs.tokenized_prompt_mask
    padded_tokens = torch.zeros((tok.shape[0], 200), dtype=tok.dtype, device=tok.device)
    padded_mask = torch.zeros((mask.shape[0], 200), dtype=mask.dtype, device=mask.device)
    padded_tokens[:, : tok.shape[1]] = tok
    padded_mask[:, : mask.shape[1]] = mask
    long = dataclasses.replace(obs, tokenized_prompt=padded_tokens, tokenized_prompt_mask=padded_mask)
    short = dataclasses.replace(obs, tokenized_prompt=padded_tokens[:, :48],
                                tokenized_prompt_mask=padded_mask[:, :48])
    with torch.no_grad():
        v_long = flow_pass(model, long, x_t, time)
        v_short = flow_pass(model, short, x_t, time)
    torch.testing.assert_close(v_short, v_long, rtol=1e-3, atol=1e-3)

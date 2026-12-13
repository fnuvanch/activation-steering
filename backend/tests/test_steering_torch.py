"""Tensor-level tests: delta math, signed readouts and hook lifecycle on a toy model."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

import torch.nn as nn  # noqa: E402

import config  # noqa: E402
from steering_engine import SteeringEngine  # noqa: E402
from steering_math import layer_weight  # noqa: E402
from steering_ops import compute_delta, project_readout  # noqa: E402

HIDDEN = 8


def unit(i: int) -> torch.Tensor:
    v = torch.zeros(HIDDEN)
    v[i] = 1.0
    return v


def test_compute_delta_is_weighted_sum_of_alpha_times_vector():
    vectors = {"tension": {3: unit(0)}, "action": {3: unit(1)}}
    like = torch.zeros(1, 4, HIDDEN)
    delta = compute_delta({"tension": 2.0, "action": -1.0}, vectors, 3, 0.5, like)
    assert delta is not None
    expected = 0.5 * (2.0 * unit(0) - 1.0 * unit(1))
    assert torch.allclose(delta, expected)


def test_compute_delta_none_when_inactive():
    vectors = {"tension": {3: unit(0)}}
    like = torch.zeros(1, 1, HIDDEN)
    assert compute_delta({"tension": 0.0}, vectors, 3, 1.0, like) is None
    assert compute_delta({"tension": 5.0}, vectors, 3, 0.0, like) is None
    assert compute_delta({"tension": 5.0}, vectors, 4, 1.0, like) is None  # no vec at layer
    assert compute_delta({"mystery": 5.0}, vectors, 3, 1.0, like) is None  # no vec for concept


def test_project_readout_is_signed_projection_onto_delta():
    last = torch.zeros(1, HIDDEN)
    last[0, 0] = 3.0
    assert project_readout(last, 2 * unit(0)) == pytest.approx(3.0)
    assert project_readout(last, -2 * unit(0)) == pytest.approx(-3.0)
    assert project_readout(last, None) == 0.0
    assert project_readout(last, torch.zeros(HIDDEN)) == 0.0


class Block(nn.Module):
    def forward(self, x):
        return x


class Toy(nn.Module):
    def __init__(self, n_layers: int = 18):
        super().__init__()
        self.layers = nn.ModuleList(Block() for _ in range(n_layers))
        self.config = type("Cfg", (), {"num_hidden_layers": n_layers, "hidden_size": HIDDEN})()

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class Model(nn.Module):
    """Exposes the toy under .model.layers like HF causal LMs."""

    def __init__(self):
        super().__init__()
        self.model = Toy()
        self.config = self.model.config

    def forward(self, x):
        return self.model(x)


@pytest.fixture()
def engine(tmp_path):
    eng = SteeringEngine(model_id="toy", vectors_dir=tmp_path)
    eng.install(Model(), tokenizer=object(), allow_missing_vectors=True)
    # Replace zero stubs with a known direction on every hooked layer.
    for concept in config.CONCEPTS:
        for li in eng._layers:
            eng._vectors[concept][li] = unit(0) if concept == "tension" else unit(1)
    yield eng
    eng.shutdown()


def test_hooks_registered_for_window_and_removed_on_shutdown(engine):
    assert engine.hook_count == len(engine._layers) == 2 * config.LAYER_SPREAD + 1
    engine.shutdown()
    assert engine.hook_count == 0
    x = torch.zeros(1, 3, HIDDEN)
    assert torch.equal(Model()(x), x)  # fresh model: sanity


def test_reinstall_does_not_stack_hooks(engine):
    n = engine.hook_count
    engine.install(engine.model, engine.tokenizer)
    assert engine.hook_count == n


def test_hook_injects_weighted_delta_on_last_token_only(engine):
    engine.set_alphas({"tension": 4.0})
    x = torch.zeros(1, 5, HIDDEN)
    out = engine.model(x)
    # Every windowed layer adds w_l * 4 on dim 0 of the last token.
    total = sum(
        layer_weight(li, engine._target_layer, config.LAYER_SPREAD) * 4.0 for li in engine._layers
    )
    assert out[0, -1, 0].item() == pytest.approx(total, rel=1e-5)
    assert torch.count_nonzero(out[0, :-1]) == 0
    assert torch.count_nonzero(out[0, -1, 1:]) == 0


def test_no_alpha_leaves_activations_untouched_and_readouts_zero(engine):
    x = torch.randn(2, 4, HIDDEN)
    assert torch.equal(engine.model(x), x)
    assert all(v == 0.0 for v in engine.get_layer_readouts().values())


def test_readouts_signed_and_keyed_by_label(engine):
    engine.set_alphas({"tension": 5.0})
    engine.model(torch.full((1, 3, HIDDEN), 100.0))
    pos = engine.get_layer_readouts()
    assert set(pos) == {f"L{li:02d}" for li in engine._layers}
    assert all(v > 0 for v in pos.values())

    engine.set_alphas({"tension": -5.0})
    engine.model(torch.full((1, 3, HIDDEN), 100.0))
    assert all(v < 0 for v in engine.get_layer_readouts().values())


def test_reset_zeroes_alphas_and_readouts(engine):
    engine.set_alphas({"tension": 5.0, "action": 2.0})
    engine.model(torch.ones(1, 2, HIDDEN))
    engine.reset_alphas()
    assert all(v == 0.0 for v in engine.get_alphas().values())
    assert all(v == 0.0 for v in engine.get_layer_readouts().values())


def test_vectors_missing_reported_for_stubbed_concepts(engine):
    status = engine.get_status()
    assert sorted(status["vectors_missing"]) == sorted(config.CONCEPTS)

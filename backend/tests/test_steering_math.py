import math

import pytest

from config import CONCEPTS, LAYER_SPREAD, MAX_ALPHA, layer_window, resolve_target_layer
from steering_math import (
    clamp_alpha,
    intensity,
    layer_label,
    layer_sigma,
    layer_weight,
    layer_weights,
)


def test_gaussian_peak_is_one_at_target():
    assert layer_weight(11, 11, 3) == 1.0


def test_gaussian_matches_formula_with_sigma_half_spread():
    sigma = layer_sigma(LAYER_SPREAD)
    assert sigma == LAYER_SPREAD / 2
    for dist in range(0, LAYER_SPREAD + 1):
        expected = math.exp(-(dist**2) / (2 * sigma**2))
        assert layer_weight(11 + dist, 11, LAYER_SPREAD) == pytest.approx(expected)


def test_gaussian_is_symmetric_and_monotonic():
    w = [layer_weight(11 + d, 11, 3) for d in range(0, 4)]
    assert w == sorted(w, reverse=True)
    for d in range(1, 4):
        assert layer_weight(11 - d, 11, 3) == pytest.approx(layer_weight(11 + d, 11, 3))


def test_gaussian_edge_layers_stay_active_and_outside_is_zero():
    assert layer_weight(14, 11, 3) == pytest.approx(math.exp(-2.0))  # exp(-9 / 4.5)
    assert layer_weight(15, 11, 3) == 0.0
    assert layer_weight(7, 11, 3) == 0.0


def test_zero_spread_is_a_delta_at_target():
    assert layer_weight(5, 5, 0) == 1.0
    assert layer_weight(6, 5, 0) == 0.0


def test_layer_weights_cover_window():
    layers = layer_window(18, resolve_target_layer(18))
    weights = layer_weights(layers, resolve_target_layer(18), LAYER_SPREAD)
    assert set(weights) == set(layers)
    assert all(0.0 < v <= 1.0 for v in weights.values())
    assert max(weights.values()) == 1.0


def test_target_layer_clamped_to_65_percent():
    assert resolve_target_layer(18) == 11
    assert resolve_target_layer(10) == 6
    assert resolve_target_layer(100) == 12  # TARGET_LAYER cap


def test_layer_window_in_bounds():
    w = layer_window(18, 11)
    assert w == list(range(8, 15))
    assert layer_window(4, 1) == [0, 1, 2, 3]


def test_layer_label():
    assert layer_label(8) == "L08"
    assert layer_label(12) == "L12"


@pytest.mark.parametrize(
    "value,expected",
    [(5, 5), (99, MAX_ALPHA), (-99, -MAX_ALPHA), (float("nan"), 0.0), (float("inf"), 0.0)],
)
def test_clamp_alpha(value, expected):
    assert clamp_alpha(value) == expected


def test_intensity_bounds_and_scaling():
    assert intensity({}) == 0.0
    assert intensity({c: 0.0 for c in CONCEPTS}) == 0.0
    assert intensity({c: MAX_ALPHA for c in CONCEPTS}) == 1.0
    assert intensity({c: -MAX_ALPHA for c in CONCEPTS}) == 1.0
    one = {c: 0.0 for c in CONCEPTS} | {"tension": MAX_ALPHA}
    assert intensity(one) == pytest.approx(1 / len(CONCEPTS))

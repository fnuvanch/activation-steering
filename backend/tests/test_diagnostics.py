from diagnostics import build_warnings, explain_error
from generation import GenerationController


def status(**kw):
    base = {
        "mock": False,
        "ready": True,
        "loading": False,
        "model_id": "google/gemma-3-270m-it",
        "load_error": None,
        "vectors_missing": [],
        "vectors_stub": False,
    }
    return base | kw


def codes(s, token):
    return [w["code"] for w in build_warnings(s, token)]


def test_missing_token_is_flagged_for_gemma():
    assert "hf_token_missing" in codes(status(), token=False)
    assert "hf_token_missing" not in codes(status(), token=True)
    assert "hf_token_missing" not in codes(status(model_id="meta/other"), token=False)


def test_load_error_gets_token_hint():
    msg = explain_error("401 Client Error: gated repo", False, "google/gemma-3-270m-it")
    assert "HF_TOKEN is missing" in msg and "STEERING_MOCK=1" in msg
    assert "rejected" in explain_error("403 forbidden", True, "google/gemma-3-270m-it")
    assert explain_error("CUDA exploded", False, "x") == "CUDA exploded"
    w = build_warnings(status(ready=False, load_error="401 gated"), False)
    assert w[0]["level"] == "error" and w[0]["code"] == "load_failed"


def test_vectors_warnings():
    assert "vectors_missing" in codes(status(vectors_missing=["tension"]), True)
    assert "vectors_stub" in codes(status(vectors_stub=True), True)
    assert "vectors_stub" not in codes(status(), True)


def test_loading_and_idle_states():
    assert "model_loading" in codes(status(ready=False, loading=True), True)
    assert "model_not_loaded" in codes(status(ready=False), True)


def test_mock_short_circuits():
    assert codes(status(mock=True), False) == ["mock_mode"]


def test_generation_controller_single_flight_and_stale_finish():
    c = GenerationController()
    a = c.try_start()
    assert a is not None and c.active
    assert c.try_start() is None
    assert c.request_stop() is True and a.is_set()
    c.finish(a)
    assert not c.active and c.request_stop() is False
    b = c.try_start()
    assert b is not None and b is not a and not b.is_set()
    c.finish(a)  # a stale worker must not release the new run
    assert c.active

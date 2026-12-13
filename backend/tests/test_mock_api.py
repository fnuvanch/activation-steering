import json
import time

import pytest

from config import MAX_ALPHA


def read_events(client, **params):
    params.setdefault("prompt", "Write a scene")
    events = []
    with client.stream("GET", "/api/stream", params=params) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        for line in r.iter_lines():
            if line.startswith("data:"):
                events.append(json.loads(line[5:]))
    return events


def tokens_text(events):
    return "".join(e["token"] for e in events if e["type"] == "token")


def test_health_and_status_report_mock(client):
    h = client.get("/api/health").json()
    assert h["ok"] and h["ready"] and h["mock"]
    s = client.get("/api/status").json()
    assert s["mock"] is True and s["ready"] is True
    assert s["concepts"] == ["tension", "surprise", "action", "mystery"]
    assert s["layers"] == list(range(8, 15)) and s["target_layer"] == 11
    assert set(s["layer_readouts"]) == {f"L{i:02d}" for i in s["layers"]}
    assert [w["code"] for w in s["warnings"]] == ["mock_mode"]
    assert s["generating"] is False


def test_steer_clamps_validates_and_updates_readouts(client):
    r = client.post("/api/steer", json={"tension": 6, "surprise": -3, "action": 0, "mystery": 1})
    body = r.json()
    assert r.status_code == 200
    assert body["alphas"] == {"tension": 6, "surprise": -3, "action": 0, "mystery": 1}
    assert body["max_alpha"] == MAX_ALPHA
    assert any(abs(v) > 0 for v in body["layer_readouts"].values())

    assert client.post("/api/steer", json={"tension": MAX_ALPHA + 1}).status_code == 422
    assert client.post("/api/steer", json={"tension": "x"}).status_code == 422
    # partial payload keeps defaults (0)
    assert client.post("/api/steer", json={"action": 2}).json()["alphas"]["tension"] == 0


def test_readouts_peak_at_target_layer_and_flip_with_sign(client):
    pos = client.post("/api/steer", json={"tension": 8}).json()["layer_readouts"]
    neg = client.post("/api/steer", json={"tension": -8}).json()["layer_readouts"]
    assert max(pos, key=lambda k: abs(pos[k])) in {"L10", "L11", "L12"}
    for k in pos:
        assert pos[k] == pytest.approx(-neg[k])
    assert abs(pos["L11"]) > abs(pos["L14"]) > 0


def test_reset_zeroes_everything(client):
    client.post("/api/steer", json={"tension": 5, "mystery": -4})
    r = client.post("/api/reset").json()
    assert all(v == 0 for v in r["alphas"].values())
    assert all(v == 0 for v in r["layer_readouts"].values())


def test_stream_emits_tokens_then_done(client):
    events = read_events(client, max_new_tokens=20)
    kinds = [e["type"] for e in events]
    assert kinds[-1] == "done" and kinds.count("done") == 1
    toks = [e for e in events if e["type"] == "token"]
    assert len(toks) == 20
    assert [e["index"] for e in toks] == list(range(20))
    done = events[-1]
    assert done["done"] is True and done["stopped"] is False and done["tokens"] == 20
    for e in toks:
        assert set(e["alphas"]) == {"tension", "surprise", "action", "mystery"}
        assert 0.0 <= e["intensity"] <= 1.0
        assert e["layer_readouts"]


def test_stream_validates_params(client):
    assert client.get("/api/stream").status_code == 422
    assert client.get("/api/stream", params={"prompt": ""}).status_code == 422
    assert client.get("/api/stream", params={"prompt": "x", "max_new_tokens": 0}).status_code == 422
    assert client.get("/api/stream", params={"prompt": "x", "temperature": 9}).status_code == 422


def test_same_prompt_and_alphas_is_deterministic(client):
    client.post("/api/steer", json={"mystery": 7})
    a = tokens_text(read_events(client, prompt="p", max_new_tokens=30))
    b = tokens_text(read_events(client, prompt="p", max_new_tokens=30))
    assert a == b


KEYWORDS = {
    "tension": ("tense", "taut", "brittle", "ominous", "airless", "strained", "dread", "wire"),
    "action": ("sprinted", "lunged", "slammed", "leapt", "frantic", "chase", "scattered"),
    "mystery": ("strange", "hidden", "cryptic", "uncanny", "secret", "riddle", "shadow"),
    "surprise": ("sudden", "unexpected", "startling", "burst", "twist", "suddenly", "gasped"),
}


@pytest.mark.parametrize("concept", list(KEYWORDS))
def test_text_reacts_to_alphas(client, concept):
    def hits(alpha):
        client.post("/api/steer", json={concept: alpha})
        text = tokens_text(read_events(client, prompt="story", max_new_tokens=80)).lower()
        return sum(text.count(w) for w in KEYWORDS[concept])

    assert hits(MAX_ALPHA) >= 3
    assert hits(0) == 0


def test_negative_alpha_uses_opposite_pole(client):
    client.post("/api/steer", json={"tension": -MAX_ALPHA})
    text = tokens_text(read_events(client, max_new_tokens=80)).lower()
    assert any(w in text for w in ("calm", "gentle", "soothing", "relaxed", "restful", "ease"))
    assert not any(w in text for w in ("ominous", "brittle", "dread"))


def test_alpha_changes_mid_stream_are_picked_up(client):
    seen = []
    with client.stream("GET", "/api/stream", params={"prompt": "x", "max_new_tokens": 60}) as r:
        for line in r.iter_lines():
            if not line.startswith("data:"):
                continue
            evt = json.loads(line[5:])
            if evt["type"] == "token":
                seen.append(evt["alphas"]["tension"])
                if len(seen) == 5:
                    client.post("/api/steer", json={"tension": 9})
    assert seen[0] == 0 and seen[-1] == 9


def test_concurrent_stream_rejected_with_409_and_stop_works(client, monkeypatch):
    monkeypatch.setenv("STEERING_MOCK_DELAY_MS", "30")
    with client.stream("GET", "/api/stream", params={"prompt": "a", "max_new_tokens": 400}) as r:
        lines = r.iter_lines()
        for line in lines:
            if line.startswith("data:"):
                break
        assert client.get("/api/status").json()["generating"] is True
        assert client.get("/api/stream", params={"prompt": "b"}).status_code == 409
        assert client.post("/api/stop").json() == {"stopping": True}
        tail = [json.loads(ln[5:]) for ln in lines if ln.startswith("data:")]
    assert tail[-1]["type"] == "done" and tail[-1]["stopped"] is True

    deadline = time.time() + 3
    while client.get("/api/status").json()["generating"] and time.time() < deadline:
        time.sleep(0.02)
    assert client.get("/api/status").json()["generating"] is False
    assert client.post("/api/stop").json() == {"stopping": False}
    # A new generation can start right after a stop.
    assert read_events(client, max_new_tokens=3)[-1]["type"] == "done"


def test_client_disconnect_releases_generation_slot(client, monkeypatch):
    monkeypatch.setenv("STEERING_MOCK_DELAY_MS", "20")
    with client.stream("GET", "/api/stream", params={"prompt": "z", "max_new_tokens": 500}) as r:
        for line in r.iter_lines():
            if line.startswith("data:"):
                break  # leave the context early => connection closed
    deadline = time.time() + 3
    while client.get("/api/status").json()["generating"] and time.time() < deadline:
        time.sleep(0.02)
    assert client.get("/api/status").json()["generating"] is False


def test_load_endpoint_in_mock_mode(client):
    r = client.post("/api/load")
    assert r.status_code == 200 and r.json()["ready"] is True

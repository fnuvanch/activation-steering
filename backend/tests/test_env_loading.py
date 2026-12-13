import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import config

BACKEND = Path(config.__file__).resolve().parent
KEYS = ("MODEL_ID", "HF_TOKEN", "STEERING_MOCK", "STEERING_MOCK_DELAY_MS")


def clean_env(**extra: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in KEYS}
    env.update(extra)
    return env


def import_config_in(root: Path, env: dict[str, str]) -> dict[str, str]:
    """Import a copy of config.py placed at <root>/backend/ in a fresh interpreter."""
    backend = root / "backend"
    backend.mkdir(exist_ok=True)
    shutil.copy(BACKEND / "config.py", backend / "config.py")
    code = (
        "import json, os, config;"
        "print(json.dumps({'MODEL_ID': config.MODEL_ID, 'HF_TOKEN': os.getenv('HF_TOKEN'),"
        " 'STEERING_MOCK': os.getenv('STEERING_MOCK'), 'mock': config.is_mock()}))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        cwd=backend,
        env={**env, "PYTHONPATH": str(backend)},
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return json.loads(out.strip().splitlines()[-1])


def test_root_env_is_honored_at_import(tmp_path):
    (tmp_path / ".env").write_text("MODEL_ID=org/from-root\nHF_TOKEN=hf_root\nSTEERING_MOCK=1\n")
    got = import_config_in(tmp_path, clean_env())
    assert got["MODEL_ID"] == "org/from-root"
    assert got["HF_TOKEN"] == "hf_root"
    assert got["mock"] is True


def test_backend_env_beats_root_env(tmp_path):
    (tmp_path / ".env").write_text("MODEL_ID=org/root\nHF_TOKEN=hf_root\n")
    (tmp_path / "backend").mkdir()
    (tmp_path / "backend" / ".env").write_text("MODEL_ID=org/backend\n")
    got = import_config_in(tmp_path, clean_env())
    assert got["MODEL_ID"] == "org/backend"
    assert got["HF_TOKEN"] == "hf_root"


def test_real_environment_beats_dotenv(tmp_path):
    (tmp_path / ".env").write_text("MODEL_ID=org/from-file\nHF_TOKEN=hf_file\n")
    got = import_config_in(tmp_path, clean_env(MODEL_ID="org/from-env"))
    assert got["MODEL_ID"] == "org/from-env"
    assert got["HF_TOKEN"] == "hf_file"


def test_no_env_files_uses_defaults(tmp_path):
    got = import_config_in(tmp_path, clean_env())
    assert got["MODEL_ID"] == "google/gemma-3-270m-it"
    assert got["HF_TOKEN"] is None
    assert got["mock"] is False


def test_load_env_files_never_overrides(tmp_path, monkeypatch):
    first, second = tmp_path / "a.env", tmp_path / "b.env"
    first.write_text("ENVTEST_A=first\n")
    second.write_text("ENVTEST_A=second\nENVTEST_B=second\n")
    monkeypatch.delenv("ENVTEST_A", raising=False)
    monkeypatch.delenv("ENVTEST_B", raising=False)
    config.load_env_files([first, second, tmp_path / "missing.env"])
    assert os.environ["ENVTEST_A"] == "first"
    assert os.environ["ENVTEST_B"] == "second"
    monkeypatch.setenv("ENVTEST_A", "real")
    config.load_env_files([second])
    assert os.environ["ENVTEST_A"] == "real"
    monkeypatch.delenv("ENVTEST_A")
    monkeypatch.delenv("ENVTEST_B")


def test_entry_points_do_not_load_dotenv_themselves():
    for name in ("main.py", "extract_vectors.py", "steering_engine.py"):
        assert "load_dotenv" not in (BACKEND / name).read_text(), name


@pytest.mark.parametrize("key", ["MODEL_ID", "HF_TOKEN"])
def test_env_example_documents_key(key):
    text = (BACKEND.parent / ".env.example").read_text()
    assert key in text

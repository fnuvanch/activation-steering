import os

# Must be set before `main` / `config` are imported anywhere in the test session.
os.environ["STEERING_MOCK"] = "1"
os.environ["STEERING_MOCK_DELAY_MS"] = "1"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import engine_factory  # noqa: E402


@pytest.fixture()
def client():
    engine_factory.reset_engine()
    import main

    with TestClient(main.app) as c:
        yield c
    main.controller.request_stop()
    engine_factory.reset_engine()

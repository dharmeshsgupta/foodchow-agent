import copy
import pytest

import app.config as app_config
from app.rag import DATA
from app.tools import FAIL


@pytest.fixture(autouse=True)
def isolated_state(tmp_path, monkeypatch):
    saved_data = copy.deepcopy(DATA)
    saved_fail = FAIL["mode"]
    monkeypatch.setattr(app_config, "TICKET_DB_PATH", tmp_path / "test_tickets.db")
    monkeypatch.setattr(app_config, "RETRY_BASE_DELAY", 0.001)
    FAIL["mode"] = None
    yield tmp_path
    FAIL["mode"] = saved_fail
    for key in list(DATA.keys()):
        DATA[key] = saved_data[key]


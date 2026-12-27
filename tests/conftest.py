import copy
import httpx
import pytest
from fastapi.testclient import TestClient

import app.config as app_config
import mock_api.main as mock_api_main
from app.rag import DATA
from app.tools import FAIL, set_http_client


class _TimeoutAwareTestClient(TestClient):
    """TestClient subclass that raises httpx.ReadTimeout when mock_api fail mode is 'timeout'."""

    def request(self, method, url, **kwargs):
        if mock_api_main.FAIL["mode"] == "timeout" and not str(url).startswith("/test/"):
            raise httpx.ReadTimeout("API timeout")
        return super().request(method, url, **kwargs)


@pytest.fixture(autouse=True)
def isolated_state(tmp_path, monkeypatch):
    saved_data = copy.deepcopy(DATA)
    saved_fail = FAIL["mode"]
    monkeypatch.setattr(app_config, "TICKET_DB_PATH", tmp_path / "test_tickets.db")
    monkeypatch.setattr(app_config, "RETRY_BASE_DELAY", 0.001)
    FAIL["mode"] = None
    mock_api_main.DATA = DATA
    mock_api_main.FAIL = FAIL
    with _TimeoutAwareTestClient(mock_api_main.app) as client:
        set_http_client(client)
        yield tmp_path
    set_http_client(None)
    FAIL["mode"] = saved_fail
    for key in list(DATA.keys()):
        DATA[key] = saved_data[key]

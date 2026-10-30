import pytest
import sys
import os

workspace_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
if workspace_root not in sys.path:
    sys.path.insert(0, workspace_root)

ai_engine_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
if ai_engine_root not in sys.path:
    sys.path.insert(0, ai_engine_root)

@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from main import app
    yield TestClient(app, raise_server_exceptions=False)

import pytest
from fastapi.testclient import TestClient
from main import app

@pytest.fixture
def client():
    return TestClient(app)

def test_health_check(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "online"
    assert response.json()["engine"] == "KroneForge Enterprise Council"

def test_capabilities(client):
    response = client.get("/api/capabilities")
    assert response.status_code == 200
    data = response.json()
    assert "capabilities" in data
    assert "event_bus" in data

def test_deliberation_council_mock_pipeline():
    """
    Integration test for the DeliberationCouncil pipeline using a mock LLM.
    Ensures CI/CD automatically catches regressions in the agent debate loop.
    """
    from krone.orchestrator.council import DeliberationCouncil
    from unittest.mock import patch, MagicMock
    
    with patch('krone.orchestrator.council.SwarmFactory') as mock_factory, \
         patch('krone.orchestrator.council.TreeOfThoughts') as mock_tot, \
         patch('krone.orchestrator.council.ReflexionEngine') as mock_reflexion, \
         patch('krone.orchestrator.council.SelfConsistencyVerifier') as mock_consistency, \
         patch('krone.orchestrator.council.CleanRoomSandbox') as mock_sandbox, \
         patch('krone.orchestrator.council.ComplianceAuditor') as mock_compliance, \
         patch('krone.orchestrator.council.ContinuousLearningDaemon') as mock_daemon:
         
        mock_architect = mock_factory.create_architect.return_value
        mock_coder = mock_factory.create_coder.return_value
        mock_critic = mock_factory.create_critic.return_value
        
        mock_tot_inst = mock_tot.return_value
        mock_tot_inst.generate_and_select_best_path.return_value = "Mock Architectural Plan: Use lists."
        
        mock_coder.invoke.return_value = "def mock_implementation(): return []"
        mock_critic.invoke.return_value = "APPROVED: The code perfectly matches the plan."
        
        mock_sandbox_inst = mock_sandbox.return_value
        mock_sandbox_inst.execute_python.return_value = "Execution Trace: SUCCESS"
        
        mock_compliance_inst = mock_compliance.return_value
        mock_compliance_inst.audit_code.return_value = (True, "MOCK_HASH_123")
        
        council = DeliberationCouncil(max_rounds=1)
        result = council.resolve_task("Implement a mock sorting function")
        
        assert "def mock_implementation" in result
        mock_tot_inst.generate_and_select_best_path.assert_called_once()
        mock_coder.invoke.assert_called_once()
        mock_critic.invoke.assert_called_once()
        mock_sandbox_inst.execute_python.assert_called_once()
        mock_compliance_inst.audit_code.assert_called_once()

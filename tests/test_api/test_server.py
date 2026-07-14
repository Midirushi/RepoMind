from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock
from agent.api.server import app

client = TestClient(app)


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


@patch("agent.api.server.router.route")
@patch("agent.api.server.AgentHarness.execute")
def test_create_task(mock_execute, mock_route):
    mock_route.return_value = MagicMock(value="CODE_GEN")
    mock_execute.return_value = "Task completed successfully"
    
    response = client.post("/api/v1/tasks", json={"user_input": "write hello world"})
    assert response.status_code == 200
    data = response.json()
    assert data["intent"] == "CODE_GEN"
    assert data["result"] == "Task completed successfully"
    assert data["steps"] >= 0


def test_get_session_not_found():
    response = client.get("/api/v1/sessions/nonexistent")
    assert response.status_code == 404


def test_list_sessions():
    response = client.get("/api/v1/sessions?limit=10")
    assert response.status_code == 200
    assert isinstance(response.json(), list)
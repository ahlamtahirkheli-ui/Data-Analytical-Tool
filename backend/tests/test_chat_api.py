from fastapi.testclient import TestClient

from main import app

client = TestClient(app)


def test_chat_endpoint_returns_an_answer():
    r = client.post("/chat", json={"question": "Which country had the largest increase?"})
    body = r.json()
    assert r.status_code == 200 and set(body) == {"answer", "topic", "sources", "suggestions", "has_more"}
    assert "Hungary" in body["answer"]


def test_empty_blank_missing_and_overlong_questions_are_refused():
    assert client.post("/chat", json={"question": ""}).status_code == 422
    assert client.post("/chat", json={"question": "   "}).status_code == 400
    assert client.post("/chat", json={}).status_code == 422
    assert client.post("/chat", json={"question": "x" * 501}).status_code == 422
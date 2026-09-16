import app as flask_module


def test_health_endpoint():
    client = flask_module.app.test_client()
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.get_json() == {"status": "ok"}


def test_generate_success(monkeypatch):
    captured = {}

    def fake_ask_dongyi(question, thread_id=None, custom_prompt=None):
        captured["question"] = question
        captured["thread_id"] = thread_id
        captured["custom_prompt"] = custom_prompt
        return {
            "answer": "Gừng giúp làm ấm bụng.",
            "sources": [{"bệnh": ["Cảm lạnh"]}],
            "cypher": "MATCH (c:CÂY_THUỐC) RETURN c",
            "used_fallback": False,
            "retries": 0,
            "route": "dongyi",
            "thread_id": thread_id or "auto-id",
        }

    monkeypatch.setattr(flask_module, "ask_dongyi", fake_ask_dongyi)
    client = flask_module.app.test_client()
    resp = client.post(
        "/generate",
        json={"question": "Gừng chữa bệnh gì?", "thread_id": "abc", "prompt": "Ngắn gọn"},
    )

    assert resp.status_code == 200
    body = resp.get_json()
    assert body["answer"] == "Gừng giúp làm ấm bụng."
    assert body["sources"] == [{"bệnh": ["Cảm lạnh"]}]
    assert body["thread_id"] == "abc"
    assert body["used_fallback"] is False
    assert captured == {
        "question": "Gừng chữa bệnh gì?",
        "thread_id": "abc",
        "custom_prompt": "Ngắn gọn",
    }


def test_generate_missing_or_blank_question_returns_400():
    client = flask_module.app.test_client()

    for payload in [{}, {"question": ""}, {"question": "   "}, {"question": 123}]:
        resp = client.post("/generate", json=payload)
        assert resp.status_code == 400
        assert "error" in resp.get_json()


def test_generate_internal_error_returns_500_json(monkeypatch):
    def broken_ask_dongyi(question, thread_id=None, custom_prompt=None):
        raise RuntimeError("boom")

    monkeypatch.setattr(flask_module, "ask_dongyi", broken_ask_dongyi)
    client = flask_module.app.test_client()
    resp = client.post("/generate", json={"question": "Gừng chữa bệnh gì?"})

    assert resp.status_code == 500
    body = resp.get_json()
    assert "error" in body
    assert "boom" not in body["error"]

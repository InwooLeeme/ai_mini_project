"""새로고침 뒤에도 답변의 검증 상태와 대상 선택지를 복원하는지 확인한다."""
import re
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import web_demo_server
from agent.session_store import SqliteSessionStore
from agent.targets import KNOWN_SYSTEMS
from test_app_runtime import make_test_app
from test_target_confirmation import send


def restored(client, thread="targets"):
    return client.get("/history", params={"thread_id": thread}).json()


@pytest.mark.parametrize("stream", [False, True])
def test_validation_status_is_restored_but_not_sent_to_models(stream):
    app, store, _ = make_test_app()
    with TestClient(app) as client:
        async def unusable_review(*args):
            return "{", {"usd": 0}

        send(client, "web-01 장애 진단", stream=stream)
        app.state.deps.quality_llm.review = unusable_review
        send(client, "web-01 장애 진단", stream=stream)
        send(client, "안녕하세요", stream=stream)
        history = restored(client)
        assert [m.get("validation_status") for m in history["messages"]] == [
            None, "passed", None, "limited", None, None]
        assert "confirmation" not in history
        assert all(set(m) == {"role", "content"} for m in store.load("targets"))


def test_pending_choices_are_restored_until_answered():
    app, _, _ = make_test_app()
    with TestClient(app) as client:
        send(client, "결제 서비스 장애 진단")
        assert restored(client)["confirmation"] == {
            "choices": sorted(KNOWN_SYSTEMS), "suggestions": ["payments-service"]}
        assert "confirmation" not in restored(client, "other")
        send(client, "payments-service")
        assert "confirmation" not in restored(client)
        # 이전 진단에서 이어진 추천도 같은 방식으로 복원하고, 다시 물을 때도 유지한다.
        for message in ("조치 방법 더 알려줘", "네"):
            asked = send(client, message)
            event = next(e for e in asked["events"] if e["type"] == "TargetConfirmationRequired")
            assert event["suggestions"] == ["payments-service"]
            assert restored(client)["confirmation"]["suggestions"] == ["payments-service"]


def test_existing_database_keeps_messages_when_status_column_is_added(tmp_path):
    path = tmp_path / "session.db"
    connection = sqlite3.connect(path)
    connection.execute("CREATE TABLE messages (thread_id TEXT, role TEXT, content TEXT, created TEXT)")
    connection.execute("INSERT INTO messages VALUES ('t', 'assistant', '이전 답변', '2026-01-01')")
    connection.commit()
    connection.close()
    for _ in range(2):  # 다시 열어도 이관을 반복하지 않는다.
        store = SqliteSessionStore(path)
        store.append("t", "assistant", "새 답변", "limited")
        store.close()
    store = SqliteSessionStore(path)
    assert store.transcript("t") == [
        {"role": "assistant", "content": "이전 답변"},
        *[{"role": "assistant", "content": "새 답변", "validation_status": "limited"}] * 2]
    store.close()


def test_chat_screen_uses_only_bundled_libraries():
    client = TestClient(web_demo_server.app)
    html = Path(web_demo_server.HERE / "web_chat.html").read_text()
    scripts = re.findall(r'<script src="([^"]+)"', html)
    assert len(scripts) == 3
    for script in scripts:
        assert script.startswith("/vendor/")
        response = client.get(script)
        assert response.status_code == 200 and "javascript" in response.headers["content-type"]

from fastapi.testclient import TestClient
import pytest

from src.task1_sdk_cost import (
    ask_gemini,
    calculate_cost,
    count_tokens,
    get_todays_usage,
)

from src.task2_reliability_async import (
    MockGeminiHTTPError,
    make_retrying_caller,
    run_parallel_questions,
)

from src.task3_tools_memory import (
    Conversation,
    run_tool_loop,
)

from src.task4_secured_api import (
    GeminiChatClient,
    InMemoryStore,
    Settings,
    app,
    get_llm_client,
    get_settings,
    get_store,
)


# ---------------- FIXTURE ----------------

@pytest.fixture()
def api_client():

    test_settings = Settings(
        api_key="test-secret-key",
        max_message_chars=2000,
        allowed_origins=["http://localhost:3000"],
    )

    test_store = InMemoryStore()

    class FakeGemini(GeminiChatClient):

        async def reply(self, history, user_message):
            return f"Mocked Gemini reply: {user_message}"

    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_store] = lambda: test_store
    app.dependency_overrides[get_llm_client] = lambda: FakeGemini()

    with TestClient(app) as client:
        yield client, test_store

    app.dependency_overrides.clear()


# ---------------- TEST 1: HEALTH CHECK ----------------

def test_health_is_public(api_client):

    client, _ = api_client

    res = client.get("/health")

    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


# ---------------- TEST 2: AUTHENTICATION ----------------

def test_auth_missing_401_and_invalid_403(api_client):

    client, _ = api_client

    assert client.get(
        "/sessions/s1/messages"
    ).status_code == 401

    assert client.get(
        "/sessions/s1/messages",
        headers={"x-api-key": "wrong-key"}
    ).status_code == 403


# ---------------- TEST 3: CREATE SESSION AND CHAT ----------------

def test_create_session_chat_and_messages(api_client):

    client, _ = api_client

    headers = {"x-api-key": "test-secret-key"}

    assert client.post(
        "/sessions",
        json={"session_id": "s1"},
        headers=headers
    ).status_code == 201

    r_chat = client.post(
        "/sessions/s1/chat",
        json={"message": "Hello Gemini"},
        headers=headers
    )

    assert r_chat.status_code == 200

    assert (
        "Mocked Gemini reply: Hello Gemini"
        in r_chat.json()["reply"]
    )

    r_msgs = client.get(
        "/sessions/s1/messages",
        headers=headers
    )

    assert r_msgs.status_code == 200
    assert len(r_msgs.json()["messages"]) == 2


# ---------------- TEST 4: EMPTY MESSAGE AND MISSING SESSION ----------------

def test_empty_message_422_and_missing_session_404(api_client):

    client, _ = api_client

    headers = {"x-api-key": "test-secret-key"}

    client.post(
        "/sessions",
        json={"session_id": "s1"},
        headers=headers
    )

    assert client.post(
        "/sessions/s1/chat",
        json={"message": ""},
        headers=headers
    ).status_code == 422

    assert client.post(
        "/sessions/missing/chat",
        json={"message": "hi"},
        headers=headers
    ).status_code == 404


# ---------------- TEST 5: MESSAGE LENGTH 413 AND LLM FAILURE 502 ----------------

def test_message_too_long_413_and_llm_failure_502(api_client):

    client, _ = api_client

    headers = {"x-api-key": "test-secret-key"}

    # FIX: Create session s1 before testing chat requests.
    create_res = client.post(
        "/sessions",
        json={"session_id": "s1"},
        headers=headers
    )

    assert create_res.status_code == 201

    # Test HTTP 413 for oversized message.
    app.dependency_overrides[get_settings] = lambda: Settings(
        api_key="test-secret-key",
        max_message_chars=5
    )

    res = client.post(
        "/sessions/s1/chat",
        json={"message": "too long text"},
        headers=headers
    )

    assert res.status_code == 413

    # Restore message limit.
    app.dependency_overrides[get_settings] = lambda: Settings(
        api_key="test-secret-key",
        max_message_chars=2000
    )

    # Create a Gemini client that simulates failure.
    class FailingGemini(GeminiChatClient):

        async def reply(self, history, user_message):
            raise RuntimeError("gemini 503")

    app.dependency_overrides[get_llm_client] = lambda: FailingGemini()

    # Test HTTP 502 for Gemini failure.
    res = client.post(
        "/sessions/s1/chat",
        json={"message": "ok"},
        headers=headers
    )

    assert res.status_code == 502
    assert res.json()["error"]["code"] == 502


# ---------------- TEST 6: RETRY 429 AND NO RETRY 401 ----------------

@pytest.mark.asyncio
async def test_retry_429_twice_and_no_retry_401():

    counts = {"c429": 0, "c401": 0}

    async def fn_429(_p):

        counts["c429"] += 1

        if counts["c429"] < 3:
            raise MockGeminiHTTPError(429)

        return "recovered"

    retry_fn = make_retrying_caller(fn_429)

    assert await retry_fn("p") == "recovered"
    assert counts["c429"] == 3

    async def fn_401(_p):

        counts["c401"] += 1

        raise MockGeminiHTTPError(401)

    retry_401 = make_retrying_caller(fn_401)

    with pytest.raises(MockGeminiHTTPError):
        await retry_401("p")

    assert counts["c401"] == 1


# ---------------- TEST 7: PARALLEL SEMAPHORE AND TOOL LOOP ----------------

@pytest.mark.asyncio
async def test_parallel_semaphore_and_tool_loop():

    async def worker(q):

        if "err" in q:
            raise ValueError("partial fail")

        return q

    out, _ = await run_parallel_questions(
        ["q1", "err_q2", "q3", "q4"],
        worker,
        concurrency_limit=3
    )

    assert sum(
        1 for x in out if isinstance(x, str)
    ) == 3

    assert sum(
        1 for x in out if isinstance(x, Exception)
    ) == 1

    async def planner(msgs, r):

        if r == 1:
            return {
                "tool_calls": [
                    {
                        "id": "t1",
                        "name": "calculate_discount",
                        "arguments": {
                            "amount": 100,
                            "discount_percent": 10
                        }
                    }
                ]
            }

        return {"content": "Discounted total: 90.0"}

    final_txt, rounds, _ = await run_tool_loop(
        "10% off 100",
        planner
    )

    assert rounds == 2
    assert "90.0" in final_txt


# ---------------- TEST 8: TASK 1 AND CONVERSATION BUDGET ----------------

def test_task1_and_conversation_budget(tmp_path, monkeypatch):

    log_path = tmp_path / "usage.jsonl"

    monkeypatch.setattr(
        "src.task1_sdk_cost.LOG_FILE",
        log_path
    )

    assert count_tokens(
        [{"role": "user", "content": "Hello"}]
    ) > 0

    assert calculate_cost(
        1_000_000, 0
    ) == pytest.approx(0.30)

    r = ask_gemini("ping")

    assert r["answer"]

    assert get_todays_usage(log_path)["requests"] == 1

    conv = Conversation(window_turns=4)

    for i in range(1, 16):

        conv.add_turn(
            "user",
            "Code-7788" if i == 1 else f"turn {i}"
        )

        conv.add_turn(
            "assistant",
            f"ack {i}"
        )

    msgs = conv.payload_for_model()

    assert any(
        "Code-7788" in m["content"]
        for m in msgs
    )
from dataclasses import dataclass, field
import os
import secrets
from typing import Any

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from google import genai
from pydantic import BaseModel, Field

load_dotenv()


# ---------------- SETTINGS ----------------

@dataclass
class Settings:
    api_key: str = os.getenv("APP_API_KEY", "secret-company-key-123")
    gemini_model: str = os.getenv(
        "GEMINI_MODEL", "gemini-3.5-flash-lite"
    ).strip()
    max_message_chars: int = 2000

    allowed_origins: list[str] = field(
        default_factory=lambda: [
            o.strip()
            for o in os.getenv(
                "ALLOWED_ORIGINS",
                "http://localhost:3000,http://127.0.0.1:8000"
            ).split(",")
            if o.strip()
        ][:2]
    )


# ---------------- IN-MEMORY STORE ----------------

class InMemoryStore:
    def __init__(self) -> None:
        self.sessions: dict[str, dict[str, Any]] = {}
        self.messages: dict[str, list[dict[str, str]]] = {}


# ---------------- GEMINI CLIENT ----------------

class GeminiChatClient:
    def __init__(
        self,
        model: str = "gemini-3.5-flash-lite"
    ) -> None:
        self.model = model

    async def reply(
        self,
        history: list[dict[str, str]],
        user_message: str
    ) -> str:

        key = os.getenv("GEMINI_API_KEY", "").strip()

        if key and not key.startswith("your_"):
            client = genai.Client(api_key=key)

            resp = await client.aio.models.generate_content(
                model=self.model,
                contents=user_message,
            )

            return resp.text or ""

        return f"Gemini reply ({len(history)} msgs): {user_message}"


# ---------------- DEPENDENCIES ----------------

_default_settings = Settings()
_default_store = InMemoryStore()

_default_llm = GeminiChatClient(
    model=_default_settings.gemini_model
)


def get_settings() -> Settings:
    return _default_settings


def get_store() -> InMemoryStore:
    return _default_store


def get_llm_client() -> GeminiChatClient:
    return _default_llm


# ---------------- API KEY AUTHENTICATION ----------------

def verify_api_key(
    x_api_key: str | None = Header(
        default=None,
        alias="x-api-key"
    ),
    settings: Settings = Depends(get_settings),
) -> str:

    if x_api_key is None or x_api_key == "":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing x-api-key"
        )

    if not secrets.compare_digest(
        x_api_key, settings.api_key
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid x-api-key"
        )

    return x_api_key


# ---------------- FASTAPI APP ----------------

app = FastAPI(
    title="Secured Gemini Chat Backend"
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=_default_settings.allowed_origins[:2],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------- EXCEPTION HANDLERS ----------------

@app.exception_handler(HTTPException)
async def http_exception_handler(
    request: Request,
    exc: HTTPException
):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "code": exc.status_code,
                "message": exc.detail,
                "path": str(request.url.path)
            }
        },
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError
):
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "error": {
                "code": 422,
                "message": "Validation error",
                "details": exc.errors()
            }
        },
    )


# ---------------- REQUEST MODELS ----------------

class CreateSessionIn(BaseModel):
    session_id: str = Field(
        min_length=1,
        max_length=100
    )


class ChatIn(BaseModel):
    # Length validation is handled inside send_chat()
    message: str = Field(min_length=1)


# ---------------- HEALTH CHECK ----------------

@app.get("/health")
async def health():
    return {"status": "ok"}


# ---------------- CREATE SESSION ----------------

@app.post(
    "/sessions",
    status_code=status.HTTP_201_CREATED
)
async def create_session(
    payload: CreateSessionIn,
    _key: str = Depends(verify_api_key),
    store: InMemoryStore = Depends(get_store),
):

    store.sessions[payload.session_id] = {
        "id": payload.session_id
    }

    store.messages.setdefault(
        payload.session_id, []
    )

    return {
        "session_id": payload.session_id,
        "status": "created"
    }


# ---------------- SEND CHAT ----------------

@app.post("/sessions/{session_id}/chat")
async def send_chat(
    session_id: str,
    payload: ChatIn,
    _key: str = Depends(verify_api_key),
    settings: Settings = Depends(get_settings),
    store: InMemoryStore = Depends(get_store),
    llm_client: GeminiChatClient = Depends(get_llm_client),
):

    # 1. Check message length FIRST
    if len(payload.message) > settings.max_message_chars:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Message too long"
        )

    # 2. Check whether session exists
    if session_id not in store.sessions:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found"
        )

    # 3. Get conversation history
    history = store.messages[session_id]

    history.append({
        "role": "user",
        "content": payload.message
    })

    # 4. Call Gemini and handle failures
    try:
        bot_reply = await llm_client.reply(
            history,
            payload.message
        )

    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc)
        )

    # 5. Save assistant response
    history.append({
        "role": "assistant",
        "content": bot_reply
    })

    return {
        "session_id": session_id,
        "reply": bot_reply,
        "messages_count": len(history)
    }


# ---------------- LIST MESSAGES ----------------

@app.get("/sessions/{session_id}/messages")
async def list_messages(
    session_id: str,
    _key: str = Depends(verify_api_key),
    store: InMemoryStore = Depends(get_store),
):

    if session_id not in store.sessions:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found"
        )

    return {
        "session_id": session_id,
        "messages": store.messages[session_id]
    }
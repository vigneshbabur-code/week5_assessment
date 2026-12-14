from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from google import genai
from google.genai import types
from pydantic import BaseModel

load_dotenv()

LOG_FILE = Path(os.getenv("USAGE_LOG_FILE", "usage_log.jsonl"))
MAX_REQUEST_TOKENS = int(os.getenv("MAX_REQUEST_TOKENS", "8000"))
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()

# Per-1M token pricing rates (USD)
INPUT_COST_PER_1M = float(os.getenv("INPUT_COST_PER_1M", "0.30"))
OUTPUT_COST_PER_1M = float(os.getenv("OUTPUT_COST_PER_1M", "2.50"))


def _has_real_key() -> bool:
    val = os.getenv("GEMINI_API_KEY", "").strip()
    return bool(val) and not val.startswith("your_")


def get_client() -> genai.Client:
    return genai.Client(api_key=os.getenv("GEMINI_API_KEY", "").strip())


def _to_contents(messages: list[dict[str, str]]) -> list[types.Content]:
    out: list[types.Content] = []
    for m in messages:
        role = m.get("role", "user")
        if role == "system":
            out.append(types.Content(role="user", parts=[types.Part.from_text(text=f"[System]: {m['content']}")]))
        elif role == "assistant":
            out.append(types.Content(role="model", parts=[types.Part.from_text(text=m["content"])]))
        else:
            out.append(types.Content(role="user", parts=[types.Part.from_text(text=m["content"])]))
    return out


def count_tokens(messages: list[dict[str, str]], model: str = GEMINI_MODEL) -> int:
    contents = _to_contents(messages)
    if not contents:
        contents = [types.Content(role="user", parts=[types.Part.from_text(text="")])]
    if _has_real_key():
        try:
            client = get_client()
            res = client.models.count_tokens(model=model, contents=contents)
            if res.total_tokens is not None:
                return int(res.total_tokens)
        except Exception:
            pass
    total_chars = sum(len(m.get("content", "")) + len(m.get("role", "")) for m in messages)
    return max(1, total_chars // 4)


def calculate_cost(input_tokens: int, output_tokens: int) -> float:
    cost = (input_tokens / 1_000_000) * INPUT_COST_PER_1M + (output_tokens / 1_000_000) * OUTPUT_COST_PER_1M
    return round(cost, 8)


def log_usage_event(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cost_usd: float,
    endpoint: str = "gemini_sdk",
) -> dict:
    now = datetime.now(timezone.utc)
    entry = {
        "timestamp": now.isoformat(),
        "date": now.strftime("%Y-%m-%d"),
        "provider": "gemini",
        "model": model,
        "endpoint": endpoint,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "cost_usd": cost_usd,
    }
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def get_todays_usage(log_path: Path = LOG_FILE) -> dict:
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    total_tokens = 0
    total_cost_usd = 0.0
    requests_today = 0
    if log_path.exists():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("date") == today:
                requests_today += 1
                total_tokens += int(row.get("total_tokens", 0))
                total_cost_usd += float(row.get("cost_usd", 0.0))
    return {
        "date": today,
        "requests": requests_today,
        "total_tokens": total_tokens,
        "total_cost_usd": round(total_cost_usd, 8),
    }


def ask_gemini(prompt: str, system: str = "You are a helpful assistant.") -> dict:
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    in_tok = count_tokens(msgs, GEMINI_MODEL)
    if in_tok > MAX_REQUEST_TOKENS:
        raise ValueError(f"Request exceeds token limit ({in_tok} > {MAX_REQUEST_TOKENS})")

    if _has_real_key():
        client = get_client()
        resp = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(system_instruction=system),
        )
        answer = resp.text or ""
        usage = resp.usage_metadata
        if usage and usage.prompt_token_count is not None:
            in_tok = int(usage.prompt_token_count)
        if usage and usage.candidates_token_count is not None:
            out_tok = int(usage.candidates_token_count)
        else:
            out_tok = count_tokens([{"role": "assistant", "content": answer}], GEMINI_MODEL)
    else:
        answer = f"[Mock Gemini ({system[:20]})] {prompt[:80]}"
        out_tok = count_tokens([{"role": "assistant", "content": answer}], GEMINI_MODEL)

    cost = calculate_cost(in_tok, out_tok)
    log_usage_event(GEMINI_MODEL, in_tok, out_tok, cost, endpoint="ask_gemini")
    return {
        "answer": answer,
        "model": GEMINI_MODEL,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "cost_usd": cost,
    }


def measure_streaming_vs_non_streaming(prompt: str, system: str = "You are concise.") -> dict:
    t0 = time.perf_counter()
    non_stream = ask_gemini(prompt, system=system)
    non_stream_s = round(time.perf_counter() - t0, 3)

    t1 = time.perf_counter()
    ttft_s = None
    chunks: list[str] = []

    if _has_real_key():
        client = get_client()
        for chunk in client.models.generate_content_stream(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(system_instruction=system),
        ):
            piece = getattr(chunk, "text", None)
            if piece:
                if ttft_s is None:
                    ttft_s = round(time.perf_counter() - t1, 3)
                chunks.append(piece)
    else:
        for word in ["Streaming ", "Gemini ", "chunks ", "progressively."]:
            time.sleep(0.05)
            if ttft_s is None:
                ttft_s = round(time.perf_counter() - t1, 3)
            chunks.append(word)

    streamed_text = "".join(chunks)
    in_tok = count_tokens([{"role": "system", "content": system}, {"role": "user", "content": prompt}], GEMINI_MODEL)
    out_tok = count_tokens([{"role": "assistant", "content": streamed_text}], GEMINI_MODEL)
    log_usage_event(GEMINI_MODEL, in_tok, out_tok, calculate_cost(in_tok, out_tok), endpoint="stream_bench")

    return {
        "non_streaming_total_s": non_stream_s,
        "streaming_ttft_s": ttft_s if ttft_s is not None else non_stream_s,
        "sample_answer": non_stream["answer"],
    }


stream_app = FastAPI(title="Task 1 Gemini Streaming & Usage API")


class StreamChatRequest(BaseModel):
    prompt: str
    system: str = "You are a helpful assistant."


@stream_app.post("/chat/stream")
def chat_stream(req: StreamChatRequest):
    msgs = [{"role": "system", "content": req.system}, {"role": "user", "content": req.prompt}]
    in_tok = count_tokens(msgs, GEMINI_MODEL)
    if in_tok > MAX_REQUEST_TOKENS:
        raise HTTPException(status_code=400, detail="Prompt exceeds token budget")

    def sse_generator():
        collected: list[str] = []
        if _has_real_key():
            client = get_client()
            for chunk in client.models.generate_content_stream(
                model=GEMINI_MODEL,
                contents=req.prompt,
                config=types.GenerateContentConfig(system_instruction=req.system),
            ):
                piece = getattr(chunk, "text", None)
                if piece:
                    collected.append(piece)
                    yield f"data: {json.dumps({'token': piece})}\n\n"
        else:
            for token in ["Hello ", "from ", "Gemini ", "SSE!"]:
                time.sleep(0.05)
                collected.append(token)
                yield f"data: {json.dumps({'token': token})}\n\n"

        full_text = "".join(collected)
        out_tok = count_tokens([{"role": "assistant", "content": full_text}], GEMINI_MODEL)
        log_usage_event(GEMINI_MODEL, in_tok, out_tok, calculate_cost(in_tok, out_tok), endpoint="/chat/stream")
        yield f"data: {json.dumps({'done': True, 'tokens': in_tok + out_tok})}\n\n"

    return StreamingResponse(sse_generator(), media_type="text/event-stream")


@stream_app.get("/usage")
def usage_today():
    return get_todays_usage()


if __name__ == "__main__":
    res = ask_gemini("Give a one-line benefit of async I/O in Python.", system="Be concise.")
    print("Gemini:", res["model"], "| tokens:", res["input_tokens"] + res["output_tokens"], "| cost:", res["cost_usd"])
    bench = measure_streaming_vs_non_streaming("Explain rate limiting in two sentences.")
    print("Timing benchmark:", bench)
    print("Today's usage:", get_todays_usage())
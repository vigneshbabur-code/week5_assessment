import asyncio
import os
import random
import time
from typing import Awaitable, Callable
from dotenv import load_dotenv
from google import genai
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

load_dotenv()

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()

BACKOFF_AND_JITTER_EXPLANATION = (
    "Exponential backoff increases wait times (1s, 2s, 4s...) after consecutive failures so an overloaded API "
    "is not overwhelmed immediately. Adding jitter introduces small random variation to each retry delay so "
    "concurrent clients do not retry simultaneously (thundering herd). Together, they smooth recovery spikes "
    "and improve throughput under transient 429 or 5xx responses."
)


class MockGeminiHTTPError(Exception):
    def __init__(self, status_code: int, message: str = "Gemini API error"):
        super().__init__(f"{status_code}: {message}")
        self.status_code = status_code


def _is_retryable_error(exc: BaseException) -> bool:
    code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if isinstance(code, int) and (code == 429 or 500 <= code <= 599):
        return True
    return False


def _log_retry(retry_state) -> None:
    attempt_num = retry_state.attempt_number
    wait_s = round(retry_state.next_action.sleep, 2) if retry_state.next_action else 0.0
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    code = getattr(exc, "status_code", "err")
    print(f"Attempt {attempt_num} failed ({code}) -> wait {wait_s} s")


def make_retrying_caller(coro_fn: Callable[[str], Awaitable[str]]):
    @retry(
        reraise=True,
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        retry=retry_if_exception(_is_retryable_error),
        before_sleep=_log_retry,
    )
    async def _call(prompt: str) -> str:
        return await coro_fn(prompt)

    return _call


async def run_sequential_questions(
    questions: list[str],
    handler: Callable[[str], Awaitable[str]],
) -> tuple[list[str], float]:
    start = time.perf_counter()
    results: list[str] = []
    for q in questions:
        results.append(await handler(q))
    return results, round(time.perf_counter() - start, 3)


async def run_parallel_questions(
    questions: list[str],
    handler: Callable[[str], Awaitable[str]],
    concurrency_limit: int = 3,
) -> tuple[list[str | Exception], float]:
    sem = asyncio.Semaphore(concurrency_limit)
    start = time.perf_counter()

    async def _guarded(q: str) -> str | Exception:
        async with sem:
            try:
                return await handler(q)
            except Exception as exc:
                return exc

    results = await asyncio.gather(*(_guarded(q) for q in questions))
    return list(results), round(time.perf_counter() - start, 3)


async def _sample_async_gemini(prompt: str) -> str:
    if "fail_me" in prompt:
        raise MockGeminiHTTPError(503, "Simulated downstream 503")
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if key and not key.startswith("your_"):
        client = genai.Client(api_key=key)
        resp = await client.aio.models.generate_content(
            model=GEMINI_MODEL,
            contents=f"Reply in one short sentence: {prompt}",
        )
        return resp.text or ""
    await asyncio.sleep(0.25 + random.uniform(0.0, 0.05))
    return f"Gemini answer for: {prompt[:30]}"


async def demo_retries_and_async() -> None:
    print(BACKOFF_AND_JITTER_EXPLANATION)

    attempts_429 = {"n": 0}

    async def flaky_429(prompt: str) -> str:
        attempts_429["n"] += 1
        if attempts_429["n"] < 3:
            raise MockGeminiHTTPError(429, "Quota / rate limit exceeded")
        print(f"Attempt {attempts_429['n']} succeeded")
        return f"OK: {prompt}"

    retrying_429 = make_retrying_caller(flaky_429)
    await retrying_429("test 429")

    attempts_401 = {"n": 0}

    async def auth_401(prompt: str) -> str:
        attempts_401["n"] += 1
        raise MockGeminiHTTPError(401, "Invalid API key")

    retrying_401 = make_retrying_caller(auth_401)
    try:
        await retrying_401("test 401")
    except MockGeminiHTTPError as exc:
        print(f"401 not retried (attempts={attempts_401['n']}): {exc}")

    clean_questions = [f"Question #{i}" for i in range(1, 11)]
    mixed_questions = [f"Question #{i} (fail_me)" if i == 4 else f"Question #{i}" for i in range(1, 11)]
    _, seq_time = await run_sequential_questions(clean_questions, _sample_async_gemini)
    par_results, par_time = await run_parallel_questions(mixed_questions, _sample_async_gemini, concurrency_limit=3)
    ok_count = sum(1 for r in par_results if not isinstance(r, Exception))
    err_count = sum(1 for r in par_results if isinstance(r, Exception))
    print(f"Sequential 10 questions: {seq_time} s | Parallel (limit 3): {par_time} s | OK={ok_count}, Failed={err_count}")


if __name__ == "__main__":
    asyncio.run(demo_retries_and_async())
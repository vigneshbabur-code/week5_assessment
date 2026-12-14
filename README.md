Week 5 – Gemini LLM API Production Assessment

Project Overview

This project demonstrates production-oriented LLM API development using Python, Google's Gemini API, FastAPI, asynchronous programming, tool calling, conversation memory, and API security.

The project is divided into four tasks:

1. Gemini SDK Cost Tracking and Streaming
2. Reliability and Asynchronous Execution
3. Tool Calling and Conversation Memory
4. Secured Gemini API using FastAPI

Technologies Used

- Python 3.12
- Google Gemini API
- FastAPI
- Pydantic
- Pytest
- Pytest-Asyncio
- Tenacity
- Python-Dotenv
- Asyncio
- Git and GitHub

Project Structure

week5_gemini_assessment/
│
├── src/
│   ├── __init__.py
│   ├── task1_sdk_cost.py
│   ├── task2_reliability_async.py
│   ├── task3_tools_memory.py
│   └── task4_secured_api.py
│
├── tests/
│   ├── __init__.py
│   └── test_assessment.py
│
├── reports/
│
├── .venv/
├── .env
├── .gitignore
├── pytest.ini
├── pyvenv.cfg
└── README.md

Task 1 – Gemini SDK Cost Tracking and Streaming

Implemented Gemini API integration with token counting, cost calculation, usage tracking, and streaming responses.

Features

- Gemini API integration.
- Input and output token counting.
- API cost calculation.
- Usage logging in JSONL format.
- Daily usage tracking.
- Streaming and non-streaming response comparison.
- Server-Sent Events (SSE).
- Maximum request token validation.

Main Functions

- "count_tokens()"
- "calculate_cost()"
- "log_usage_event()"
- "get_todays_usage()"
- "ask_gemini()"
- "measure_streaming_vs_non_streaming()"

Task 2 – Reliability and Async Execution

Implemented asynchronous API calls with retry mechanisms and parallel execution.

Features

- Exponential backoff.
- Retry with jitter explanation.
- Retry handling for HTTP 429 and 5xx errors.
- No retry for HTTP 401 errors.
- Sequential question processing.
- Parallel question processing.
- Concurrency control using asyncio Semaphore.

Main Functions

- "make_retrying_caller()"
- "run_sequential_questions()"
- "run_parallel_questions()"
- "demo_retries_and_async()"

Task 3 – Tool Calling and Conversation Memory

Implemented tool calling and conversation memory management.

Features

- Tool calling workflow.
- Multi-round tool execution.
- Conversation history management.
- Conversation window management.
- Memory retention.
- Parallel tool execution demonstration.

Task 4 – Secured Gemini API

Developed a secured chat backend using FastAPI.

Features

- API key authentication.
- Session creation.
- Session-based chat.
- Conversation history storage.
- Gemini API integration.
- Message length validation.
- HTTP exception handling.
- CORS middleware.
- Health check endpoint.
- In-memory session storage.

API Endpoints

Method| Endpoint| Description
GET| "/health"| Health check
POST| "/sessions"| Create a session
POST| "/sessions/{session_id}/chat"| Send a chat message
GET| "/sessions/{session_id}/messages"| Retrieve messages

HTTP Status Codes

- 200 – Successful request
- 201 – Session created
- 401 – Missing API key
- 403 – Invalid API key
- 404 – Session not found
- 413 – Message too long
- 422 – Validation error
- 502 – Gemini service failure

Installation and Setup

1. Clone the Repository

git clone <your-github-repository-url>

2. Navigate to the Project

cd week5_gemini_assessment

3. Create a Virtual Environment

python -m venv .venv

4. Activate Virtual Environment

For Git Bash:

source .venv/Scripts/activate

5. Install Dependencies

pip install fastapi uvicorn google-genai python-dotenv pydantic tenacity pytest pytest-asyncio httpx

6. Configure Environment Variables

Create a ".env" file in the project root.

GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite

APP_API_KEY=your_app_api_key

MAX_REQUEST_TOKENS=8000

INPUT_COST_PER_1M=0.30
OUTPUT_COST_PER_1M=2.50

USAGE_LOG_FILE=usage_log.jsonl

ALLOWED_ORIGINS=http://localhost:3000,http://127.0.0.1:8000

Replace the placeholder API keys with your own credentials.

Running the Project

Run Task 1

python src/task1_sdk_cost.py

Run Task 2

python src/task2_reliability_async.py

Run Task 3

python src/task3_tools_memory.py

Run Task 4

uvicorn src.task4_secured_api:app --reload

Open the API documentation:

http://127.0.0.1:8000/docs

Running Tests

Run the complete assessment:

python -m pytest tests/test_assessment.py -vv

Run tests with coverage:

python -m pytest --cov=src --cov-report=term-missing

Expected Test Coverage

The assessment includes eight tests covering:

- Health endpoint.
- API authentication.
- Session creation and chat.
- Empty message validation.
- Message length and LLM failure handling.
- Retry mechanism.
- Parallel execution and tool loop.
- Token cost and conversation memory.

Learning Outcomes

Through this project, I gained practical experience in:

- Building LLM-powered applications.
- Integrating Google's Gemini API.
- Tracking token usage and API costs.
- Implementing asynchronous programming.
- Handling API failures and retries.
- Managing concurrency.
- Implementing tool calling and conversation memory.
- Building secure REST APIs using FastAPI.
- Writing automated tests using Pytest.

Author

Developed as part of the Week 5 LLM API Production Assessment.

---

Project: Gemini LLM API Production Assessment
Language: Python
Framework: FastAPI
LLM Provider: Google Gemini# week5_assessment

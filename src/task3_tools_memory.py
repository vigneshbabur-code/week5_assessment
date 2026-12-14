import asyncio
import json
import os
from typing import Any
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()

ORDERS_DB = {
    "1001": {"order_id": "1001", "status": "Delivered", "total": 120.0},
    "1002": {"order_id": "1002", "status": "In Transit", "total": 250.0},
}

CUSTOMERS_DB = {
    "C-1": {"customer_id": "C-1", "name": "Priya", "tier": "Gold"},
    "C-2": {"customer_id": "C-2", "name": "Karthik", "tier": "Standard"},
}

GEMINI_TOOLS = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="get_order_status",
            description="Retrieve order status and amount by order_id.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={"order_id": types.Schema(type=types.Type.STRING)},
                required=["order_id"],
            ),
        ),
        types.FunctionDeclaration(
            name="get_customer",
            description="Retrieve customer details by customer_id.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={"customer_id": types.Schema(type=types.Type.STRING)},
                required=["customer_id"],
            ),
        ),
        types.FunctionDeclaration(
            name="calculate_discount",
            description="Calculate discounted price given non-negative amount and discount_percent (0..100).",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "amount": types.Schema(type=types.Type.NUMBER),
                    "discount_percent": types.Schema(type=types.Type.NUMBER),
                },
                required=["amount", "discount_percent"],
            ),
        ),
    ]
)


async def get_order_status(order_id: str) -> dict[str, Any]:
    await asyncio.sleep(0.05)
    key = str(order_id).strip()
    if key not in ORDERS_DB:
        return {"error": f"Order {key} not found"}
    return ORDERS_DB[key]


async def get_customer(customer_id: str) -> dict[str, Any]:
    await asyncio.sleep(0.05)
    key = str(customer_id).strip()
    if key not in CUSTOMERS_DB:
        return {"error": f"Customer {key} not found"}
    return CUSTOMERS_DB[key]


async def calculate_discount(amount: float, discount_percent: float) -> dict[str, Any]:
    await asyncio.sleep(0.05)
    if not isinstance(amount, (int, float)) or isinstance(amount, bool) or amount < 0:
        return {"error": "Invalid amount: must be a non-negative number"}
    if not isinstance(discount_percent, (int, float)) or isinstance(discount_percent, bool) or not (0 <= discount_percent <= 100):
        return {"error": "Invalid discount_percent: must be between 0 and 100"}
    final_price = round(float(amount) * (1.0 - float(discount_percent) / 100.0), 2)
    return {"amount": amount, "discount_percent": discount_percent, "final_price": final_price}


TOOL_REGISTRY = {
    "get_order_status": get_order_status,
    "get_customer": get_customer,
    "calculate_discount": calculate_discount,
}


async def _run_one_tool_call(call: dict[str, Any]) -> dict[str, Any]:
    call_id = call["id"]
    name = call["name"]
    args = call.get("arguments", {})
    handler = TOOL_REGISTRY.get(name)
    if handler is None:
        result = {"error": f"Unknown tool '{name}'"}
    else:
        try:
            result = await handler(**args)
        except TypeError as exc:
            result = {"error": f"Invalid arguments for '{name}': {exc}"}
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "name": name,
        "content": json.dumps(result),
        "raw_result": result,
    }


async def run_tool_loop(
    user_prompt: str,
    planner_fn,
    max_rounds: int = 5,
) -> tuple[str, int, list[dict[str, Any]]]:
    messages: list[dict[str, Any]] = [{"role": "user", "content": user_prompt}]
    tool_results_log: list[dict[str, Any]] = []

    for round_num in range(1, max_rounds + 1):
        decision = await planner_fn(messages, round_num)
        tool_calls = decision.get("tool_calls") or []
        if not tool_calls:
            final_text = decision.get("content", "")
            messages.append({"role": "assistant", "content": final_text})
            return final_text, round_num, tool_results_log

        print(f"Tool calls in one round: {len(tool_calls)}")
        messages.append({"role": "assistant", "content": None, "tool_calls": tool_calls})
        tool_msgs = await asyncio.gather(*(_run_one_tool_call(tc) for tc in tool_calls))
        for tm in tool_msgs:
            parsed = tm["raw_result"]
            if "error" in parsed:
                print(f"Error result returned to model: {json.dumps(parsed)}")
            tool_results_log.append(parsed)
            messages.append(tm)

    return "Reached maximum tool rounds.", max_rounds, tool_results_log


class Conversation:
    TOKEN_BUDGET = {"system": 500, "history": 3000, "output": 1000}

    def __init__(self, system_prompt: str = "You are a helpful assistant.", window_turns: int = 6):
        self.system_prompt = system_prompt
        self.window_turns = window_turns
        self.messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]

    @staticmethod
    def approx_tokens(text: str) -> int:
        return max(1, len(text) // 4)

    def history_tokens(self) -> int:
        non_sys = [m for m in self.messages if m["role"] != "system"]
        return sum(self.approx_tokens(m["content"]) for m in non_sys)

    def add_turn(self, role: str, content: str) -> None:
        self.messages.append({"role": role, "content": content})

    def apply_budget_and_window(self) -> tuple[int, int]:
        before = self.history_tokens()
        non_sys = [m for m in self.messages if m["role"] != "system"]
        existing_summary = ""
        filtered: list[dict[str, str]] = []
        for m in non_sys:
            if m["role"] == "assistant" and m["content"].startswith("[Summary of earlier turns]:"):
                existing_summary = m["content"].removeprefix("[Summary of earlier turns]:").strip()
            else:
                filtered.append(m)

        if len(filtered) > self.window_turns:
            older = filtered[: -self.window_turns]
            recent = filtered[-self.window_turns :]
            older_facts = " | ".join(m["content"][:120] for m in older if m["role"] == "user")
            combined = " | ".join(part for part in [existing_summary, older_facts] if part)
            summary_msg = {"role": "assistant", "content": f"[Summary of earlier turns]: {combined[:1500]}"}
            self.messages = [{"role": "system", "content": self.system_prompt}, summary_msg, *recent]
        else:
            head = [{"role": "assistant", "content": f"[Summary of earlier turns]: {existing_summary}"}] if existing_summary else []
            self.messages = [{"role": "system", "content": self.system_prompt}, *head, *filtered]

        while self.history_tokens() > self.TOKEN_BUDGET["history"] and len(self.messages) > 2:
            self.messages.pop(1)

        after = self.history_tokens()
        return before, after

    def payload_for_model(self) -> list[dict[str, str]]:
        self.apply_budget_and_window()
        return list(self.messages)


async def demo_tools_and_memory() -> None:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if key and not key.startswith("your_"):
        client = genai.Client(api_key=key)
        r1 = client.models.generate_content(model=GEMINI_MODEL, contents="My name is Arun.")
        r2 = client.models.generate_content(model=GEMINI_MODEL, contents="What is my name?")
        print("Stateless check -> Call 1:", r1.text, "| Call 2:", r2.text)
    else:
        print("Stateless single call without history: no prior turn memory unless passed.")

    async def three_tool_planner(msgs, round_num):
        if round_num == 1:
            return {
                "tool_calls": [
                    {"id": "c1", "name": "get_order_status", "arguments": {"order_id": "1001"}},
                    {"id": "c2", "name": "get_customer", "arguments": {"customer_id": "C-1"}},
                    {"id": "c3", "name": "calculate_discount", "arguments": {"amount": 200, "discount_percent": 15}},
                ]
            }
        return {"content": "Order 1001 is Delivered, Priya is Gold, discounted total is 170.0."}

    ans, _, _ = await run_tool_loop("Check order 1001, customer C-1, and 15% discount on 200", three_tool_planner)
    print("Parallel 3-tool result:", ans)

    error_scenarios = [
        {"id": "e1", "name": "get_order_status", "arguments": {"order_id": "9999"}},
        {"id": "e2", "name": "get_customer", "arguments": {"customer_id": "C-999"}},
        {"id": "e3", "name": "calculate_discount", "arguments": {"amount": -10, "discount_percent": 20}},
        {"id": "e4", "name": "missing_tool_xyz", "arguments": {"x": 1}},
    ]
    for idx, err_call in enumerate(error_scenarios, start=1):
        async def err_planner(msgs, round_num, tc=err_call):
            if round_num == 1:
                return {"tool_calls": [tc]}
            return {"content": f"Recovered after error case {idx}."}

        await run_tool_loop(f"Error test {idx}", err_planner)

    conv = Conversation(system_prompt="Retain customer name and ticket ID.", window_turns=6)
    for turn in range(1, 16):
        if turn == 1:
            conv.add_turn("user", "My name is Meera and my reference code is REF-909.")
        else:
            extra = " context_note" * 90 if turn >= 13 else ""
            conv.add_turn("user", f"Turn {turn} check-in.{extra}")
        before_tok, after_tok = conv.apply_budget_and_window()
        conv.add_turn("assistant", f"Acknowledged turn {turn}.")
        if turn == 15:
            print(f"Turn 15: history {before_tok} tokens -> {after_tok} after summarising")

    conv.add_turn("user", "What is my name and reference code?")
    active_msgs = conv.payload_for_model()
    print("Early fact in active context:", any("Meera" in m["content"] and "REF-909" in m["content"] for m in active_msgs))


if __name__ == "__main__":
    asyncio.run(demo_tools_and_memory())
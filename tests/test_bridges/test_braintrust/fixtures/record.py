# pyright: reportArgumentType=false, reportCallIssue=false, reportAttributeAccessIssue=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportUnknownLambdaType=false, reportMissingParameterType=false, reportUnusedFunction=false, reportUnusedCallResult=false, reportMissingTypeArgument=false, reportRedeclaration=false, reportIndexIssue=false, reportIncompatibleMethodOverride=false
"""Record the rows the Braintrust SDK uploads to `/logs3` (what the bridge
taps in `_HTTPBackgroundLogger._submit_logs_request`) for each integration,
against mocked provider APIs and a local fake Braintrust API.

    uv run python tests/test_bridges/test_braintrust/fixtures/record.py \
        tests/test_bridges/test_braintrust/fixtures/python_sdk_rows.json

No keys needed: providers answer from `httpx.MockTransport` /
`httpx2.MockTransport`, and Braintrust logs in to a fake API started here.
"""

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, cast

import httpx
import httpx2


class _FakeBraintrust(BaseHTTPRequestHandler):
    def _handle(self) -> None:
        length = int(self.headers.get("content-length") or 0)
        _ = self.rfile.read(length) if length else b""
        port = self.server.server_address[1]
        if "apikey/login" in self.path:
            body: dict[str, Any] = {
                "org_info": [
                    {
                        "id": "org1",
                        "name": "org",
                        "api_url": f"http://127.0.0.1:{port}",
                        "proxy_url": f"http://127.0.0.1:{port}",
                        "git_metadata": None,
                    }
                ]
            }
        elif "experiment" in self.path:
            body = {
                "id": "22222222-2222-2222-2222-222222222222",
                "name": "e",
                "project_id": "11111111-1111-1111-1111-111111111111",
                "created": "2026-01-01T00:00:00Z",
                "project": {"id": "11111111-1111-1111-1111-111111111111", "name": "p"},
                "experiment": {
                    "id": "22222222-2222-2222-2222-222222222222",
                    "name": "e",
                    "project_id": "11111111-1111-1111-1111-111111111111",
                    "created": "2026-01-01T00:00:00Z",
                },
            }
        elif "project" in self.path:
            project = {"id": "11111111-1111-1111-1111-111111111111", "name": "p", "org_id": "org1"}
            body = {**project, "project": project}
        elif "version" in self.path:
            body = {"logs3_payload_max_bytes": None}
        else:
            body = {}
        out = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    do_GET = do_POST = do_PUT = do_PATCH = _handle

    def log_message(self, *args: Any) -> None:
        pass


server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeBraintrust)
threading.Thread(target=server.serve_forever, daemon=True).start()
APP_URL = f"http://127.0.0.1:{server.server_address[1]}"
os.environ.pop("BRAINTRUST_OTEL_COMPAT", None)

import braintrust
import braintrust.logger as bl

RECORDS: dict[str, list[dict[str, Any]]] = {}
CURRENT = ["none"]

orig_submit = bl._HTTPBackgroundLogger._submit_logs_request


def _submit(self, items, *args, **kwargs):
    for item in items:
        RECORDS.setdefault(CURRENT[0], []).append(json.loads(item.str_value))
    return orig_submit(self, items, *args, **kwargs)


bl._HTTPBackgroundLogger._submit_logs_request = _submit

logger = braintrust.init_logger(project="p", api_key="sk-test", app_url=APP_URL)

TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Weather in a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}


def chat_completion(body: dict[str, Any]) -> dict[str, Any]:
    has_tool_result = any(m.get("role") == "tool" for m in body.get("messages", []))
    if has_tool_result or not body.get("tools"):
        message: dict[str, Any] = {"role": "assistant", "content": "It is sunny in Paris."}
        finish = "stop"
    else:
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                }
            ],
        }
        finish = "tool_calls"
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-4o-mini-2024-07-18",
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {
            "prompt_tokens": 20,
            "completion_tokens": 5,
            "total_tokens": 25,
            "prompt_tokens_details": {"cached_tokens": 4},
            "completion_tokens_details": {"reasoning_tokens": 2},
        },
    }


def sse(chunks: list[dict[str, Any]]) -> str:
    return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"


def openai_response(request: Any) -> tuple[int, bytes, str]:
    body = json.loads(request.content or b"{}")
    if request.url.path.endswith("/responses"):
        items = body.get("input") if isinstance(body.get("input"), list) else []
        calls_tool = bool(body.get("tools")) and not any(
            isinstance(i, dict) and i.get("type") == "function_call_output" for i in items
        )
        output = (
            [
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_1",
                    "name": "get_weather",
                    "arguments": '{"city": "Paris"}',
                    "status": "completed",
                }
            ]
            if calls_tool
            else [
                {
                    "type": "message",
                    "id": "msg_1",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Hi!", "annotations": []}],
                }
            ]
        )
        return (
            200,
            json.dumps(
                {
                    "id": "resp_1",
                    "object": "response",
                    "created_at": 1,
                    "status": "completed",
                    "model": "gpt-4.1-mini",
                    "output": output,
                    "parallel_tool_calls": True,
                    "tool_choice": "auto",
                    "tools": [],
                    "usage": {
                        "input_tokens": 10,
                        "output_tokens": 3,
                        "total_tokens": 13,
                        "input_tokens_details": {"cached_tokens": 0},
                        "output_tokens_details": {"reasoning_tokens": 0},
                    },
                }
            ).encode(),
            "application/json",
        )
    if body.get("stream"):
        base = {
            "id": "chatcmpl-2",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o-mini",
        }
        chunks = [
            {**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hel"}}]},
            {**base, "choices": [{"index": 0, "delta": {"content": "lo"}}]},
            {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            {
                **base,
                "choices": [],
                "usage": {"prompt_tokens": 7, "completion_tokens": 2, "total_tokens": 9},
            },
        ]
        return 200, sse(chunks).encode(), "text/event-stream"
    return 200, json.dumps(chat_completion(body)).encode(), "application/json"


def openai_client() -> Any:
    from openai import OpenAI

    def handler(request: httpx2.Request) -> httpx2.Response:
        status, content, content_type = openai_response(request)
        return httpx2.Response(status, content=content, headers={"content-type": content_type})

    return OpenAI(api_key="x", http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))


def anthropic_client() -> Any:
    from anthropic import Anthropic

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content or b"{}")
        has_result = any(
            isinstance(m.get("content"), list)
            and any(b.get("type") == "tool_result" for b in m["content"])
            for m in body.get("messages", [])
        )
        content = (
            [{"type": "text", "text": "Sunny."}]
            if has_result
            else [
                {"type": "text", "text": "Let me check."},
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "get_weather",
                    "input": {"city": "Paris"},
                },
            ]
        )
        out = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-5",
            "content": content,
            "stop_reason": "end_turn" if has_result else "tool_use",
            "usage": {
                "input_tokens": 30,
                "output_tokens": 10,
                "cache_read_input_tokens": 5,
                "cache_creation_input_tokens": 2,
            },
        }
        return httpx2.Response(200, json=out)

    return Anthropic(
        api_key="x", http_client=httpx2.Client(transport=httpx2.MockTransport(handler))
    )


def scenario(name: str):
    def deco(fn):
        CURRENT[0] = name
        try:
            fn()
        except Exception as e:
            print(name, "raised", repr(e))
        logger.flush()
        CURRENT[0] = "none"
        return fn

    return deco


@scenario("logger_log")
def _():
    logger.log(input={"q": "x"}, output="y", metadata={"user_id": "u-2"}, tags=["direct"])


@scenario("traced")
def _():
    @braintrust.traced(type="tool")
    def search(query: str) -> list[str]:
        return ["a", "b"]

    @braintrust.traced(name="agent")
    def agent(q: str) -> str:
        braintrust.current_span().log(
            metadata={"session_id": "s-1", "user_id": "u-1", "env": "test"}, tags=["t1"]
        )
        search(q)
        with braintrust.start_span(name="llm-call", type="llm") as span:
            span.log(
                input=[{"role": "system", "content": "be brief"}, {"role": "user", "content": q}],
                output=[{"role": "assistant", "content": "hi"}],
                metadata={"model": "gpt-4o", "provider": "openai"},
                metrics={"prompt_tokens": 3, "completion_tokens": 2, "tokens": 5},
            )
        return "hi"

    agent("hello")


@scenario("traced_error")
def _():
    @braintrust.traced
    def boom(x: int) -> int:
        raise ValueError("bad input")

    boom(1)


@scenario("wrap_openai_tools")
def _():
    client = braintrust.wrap_openai(openai_client())

    @braintrust.traced(name="tool_loop")
    def loop() -> None:
        messages: list[Any] = [{"role": "user", "content": "Weather in Paris?"}]
        r1 = client.chat.completions.create(
            model="gpt-4o-mini", messages=messages, tools=[TOOL], temperature=0.2
        )
        messages.append(r1.choices[0].message.model_dump(exclude_none=True))
        messages.append({"role": "tool", "tool_call_id": "call_1", "content": "sunny"})
        client.chat.completions.create(model="gpt-4o-mini", messages=messages, tools=[TOOL])

    loop()


@scenario("wrap_openai_stream")
def _():
    client = braintrust.wrap_openai(openai_client())
    stream = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "Say hello"}],
        stream=True,
        stream_options={"include_usage": True},
    )
    for _chunk in stream:
        pass


@scenario("wrap_openai_responses")
def _():
    client = braintrust.wrap_openai(openai_client())
    client.responses.create(model="gpt-4.1-mini", input="Hi", instructions="Be nice")


@scenario("wrap_openai_responses_tools")
def _():
    client = braintrust.wrap_openai(openai_client())
    tool = {"type": "function", **cast(dict[str, Any], TOOL["function"])}

    @braintrust.traced(type="tool")
    def get_weather(city: str) -> str:
        return "sunny"

    @braintrust.traced(name="tool_loop")
    def loop() -> None:
        items: list[Any] = [{"role": "user", "content": "Weather in Paris?"}]
        r1 = client.responses.create(model="gpt-4.1-mini", input=items, tools=[tool])
        items += [item.model_dump(exclude_none=True) for item in r1.output]
        items.append(
            {"type": "function_call_output", "call_id": "call_1", "output": get_weather("Paris")}
        )
        client.responses.create(model="gpt-4.1-mini", input=items, tools=[tool])

    loop()


@scenario("wrap_anthropic_tools")
def _():
    client = braintrust.wrap_anthropic(anthropic_client())
    tools = [
        {
            "name": "get_weather",
            "description": "Weather",
            "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
        }
    ]
    messages: list[Any] = [{"role": "user", "content": "Weather in Paris?"}]
    r1 = client.messages.create(
        model="claude-sonnet-4-5", max_tokens=100, system="Be brief", messages=messages, tools=tools
    )
    messages.append({"role": "assistant", "content": [b.model_dump() for b in r1.content]})
    messages.append(
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "sunny"}],
        }
    )
    client.messages.create(
        model="claude-sonnet-4-5", max_tokens=100, messages=messages, tools=tools
    )


@scenario("split_flush")
def _():
    span = logger.start_span(name="long", input="question")
    logger.flush()
    span.log(output="answer", metadata={"step": 2})
    span.end()


@scenario("langchain_openai_tools")
def _():
    from braintrust.integrations.langchain import BraintrustCallbackHandler
    from langchain_core.messages import HumanMessage, ToolMessage
    from langchain_core.tools import tool
    from langchain_openai import ChatOpenAI

    @tool
    def get_weather(city: str) -> str:
        """Weather in a city"""
        return "sunny"

    def handler(request: httpx.Request) -> httpx.Response:
        status, content, content_type = openai_response(request)
        return httpx.Response(status, content=content, headers={"content-type": content_type})

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        api_key="x",
        temperature=0.1,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    ).bind_tools([get_weather])
    config = {"callbacks": [BraintrustCallbackHandler(logger=logger)]}
    messages: list[Any] = [HumanMessage("Weather in Paris?")]
    ai = llm.invoke(messages, config=config)
    messages.append(ai)
    for call in ai.tool_calls:
        messages.append(
            ToolMessage(get_weather.invoke(call["args"], config=config), tool_call_id=call["id"])
        )
    llm.invoke(messages, config=config)


@scenario("feedback")
def _():
    span = logger.start_span(name="answer", input="q")
    span.log(output="a")
    span.end()
    logger.log_feedback(id=span.id, scores={"correct": 1}, comment="good", metadata={"by": "me"})


@scenario("experiment")
def _():
    experiment = braintrust.init(project="p", experiment="e", api_key="sk-test", app_url=APP_URL)
    with experiment.start_span(name="eval-task", input={"q": 1}) as span:
        span.log(output=2, scores={"exact": 1})
    experiment.flush()


with open(sys.argv[1], "w") as out:
    json.dump(RECORDS, out, indent=1, sort_keys=True)
print({k: len(v) for k, v in RECORDS.items()})

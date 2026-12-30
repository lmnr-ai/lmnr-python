"""An async LLM call cancelled while in flight (`asyncio.wait_for`, a client disconnect)
still exports its span. No VCR: a cassette can't express a request that never answers."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

import anthropic
import cohere
import groq
import httpx
import httpx2
import openai
import openrouter
import pytest
import vertexai
from google.auth.credentials import AnonymousCredentials
from google.genai import Client as GoogleGenAI
from google.genai.types import HttpOptions
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from typesafe_sdk import AsyncTypeSafeClient, Noul
from vertexai.generative_models import GenerativeModel
from vertexai.generative_models._generative_models import _GenerativeModel

HI: Any = [{"role": "user", "content": "hi"}]


async def _hang(*_args: Any, **_kwargs: Any) -> Any:
    await asyncio.sleep(60)


def _httpx() -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(_hang))


def _httpx2() -> httpx2.AsyncClient:
    return httpx2.AsyncClient(transport=httpx2.MockTransport(_hang))


def _openai() -> openai.AsyncOpenAI:
    return openai.AsyncOpenAI(api_key="test", http_client=_httpx2())


def _vertexai() -> Awaitable[Any]:
    vertexai.init(project="test", location="us-central1", credentials=AnonymousCredentials())
    return GenerativeModel("gemini-2.5-flash").generate_content_async("hi")


CALLS: dict[str, Callable[[], Awaitable[Any]]] = {
    "anthropic.chat": lambda: anthropic.AsyncAnthropic(
        api_key="test", http_client=_httpx2()
    ).messages.create(model="claude-sonnet-4-5", max_tokens=5, messages=HI),
    "cohere.chat": lambda: cohere.AsyncClientV2(api_key="test", httpx_client=_httpx()).chat(
        model="command-a-03-2025", messages=HI
    ),
    "gemini.generate_content": lambda: GoogleGenAI(
        api_key="test", http_options=HttpOptions(httpx_async_client=_httpx())
    ).aio.models.generate_content(model="gemini-2.5-flash", contents="hi"),
    "groq.chat": lambda: groq.AsyncGroq(
        api_key="test", http_client=_httpx()
    ).chat.completions.create(model="llama-3.3-70b-versatile", messages=HI),
    "openai.chat": lambda: _openai().chat.completions.create(model="gpt-5-mini", messages=HI),
    "openai.completion": lambda: _openai().completions.create(
        model="gpt-3.5-turbo-instruct", prompt="hi"
    ),
    "openai.decision": lambda: _openai().decisions.create(
        model="gpt-6-luna",
        input="hi",
        questions=[{"type": "predicate", "name": "greeting", "instructions": "A greeting?"}],
    ),
    "openai.response": lambda: _openai().responses.create(model="gpt-5-mini", input="hi"),
    "openrouter.chat": lambda: openrouter.OpenRouter(
        api_key="test", async_client=_httpx()
    ).chat.send_async(model="openai/gpt-4o-mini", messages=HI),
    "typesafe.system_one": lambda: AsyncTypeSafeClient(
        api_key="test", transport=httpx2.MockTransport(_hang)
    ).system_one(state="hi", questions={"greeting": Noul(instructions="A greeting?")}, model="jev"),
    "vertexai.generate_content_async": _vertexai,
}


@pytest.mark.parametrize("span_name", CALLS)
@pytest.mark.asyncio
async def test_cancelled_call_exports_span(
    span_exporter: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch, span_name: str
):
    monkeypatch.setattr(_GenerativeModel, "_generate_content_async", _hang)

    with pytest.raises(TimeoutError):
        await asyncio.wait_for(CALLS[span_name](), timeout=0.05)

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == [span_name]
    # The caller gave up; the call itself didn't fail.
    assert spans[0].status.status_code == StatusCode.UNSET
    assert "gen_ai.input.messages" in (spans[0].attributes or {})

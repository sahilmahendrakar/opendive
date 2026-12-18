"""OpenAI models through OpenAI's own Responses API, for the hand-off (handoff.provider = "openai" or "chatgpt").

The same adapter idea as openai_bedrock.py: `ResponsesClient.messages.create(...)` takes and returns the loop's
Anthropic-shaped messages, so the loop's gates, limits, stop, ask_user and executor are shared unchanged. The tools
are the same plain functions (openai_bedrock.FUNCTIONS: click / type / key / scroll / wait / ask_user / done), the
screenshot goes after every acting turn (`screenshot_each_turn`), coordinates are mapped back with the same
`unstretch` (the same model family; measured on Bedrock, not yet on this API).

Two ways in, one client:
  * "openai": an OpenAI API key (Keychain or OPENAI_API_KEY), billed to that API account.
  * "chatgpt": a ChatGPT Plus / Pro sign-in (chatgpt_auth.py), billed to the person's plan ("Sign in with ChatGPT",
    plan usage for open-source local apps). Its rules (developers.openai.com/siwc, read 2026-12-16): `store: false`
    and `stream: true` on every request; no system items (we use `instructions`); no `max_output_tokens`,
    `temperature`, `previous_response_id`, ...; no native computer use (we never use it); function tools grouped in
    a namespace. NOT YET RUN against the real service: the first sign-in on the Mac is the test.

HTTP with urllib (no SDK dependency); the answer is read as server-sent events until `response.completed`.
"""
from __future__ import annotations

import base64
import itertools
import json
import urllib.error
import urllib.request

from .openai_bedrock import (COMPUTER, DONE_ALONE, FUNCTIONS, SYSTEM_EXTRA, ModelOutputError, _get, _member,
                             _result_text)
from ..live.macos import png_size

API = "https://api.openai.com/v1"
EFFORT = "low"
TIMEOUT = 90                      # seconds per request (the whole streamed answer)
NAMESPACE = "mac"                 # the plan-usage namespace the functions are grouped in


class ProviderError(RuntimeError):
    """An HTTP error from the provider: `status_code`, a short `message` and the provider's error `code`."""

    def __init__(self, status_code: int, message: str, code: str = ""):
        super().__init__(message)
        self.status_code, self.message, self.code = status_code, message, code


PLAN_ERRORS = {
    "subscription_sharing_usage_limit_exceeded": "your ChatGPT plan's limit for apps is used up for now (or the cap "
                                                 "you set for OpenDive in ChatGPT > Settings > Usage)",
    "subscription_sharing_user_not_eligible": "this ChatGPT account cannot share its plan with apps (Plus or Pro is "
                                              "needed, and the workspace must allow it)",
}


def describe(e: Exception) -> str:
    """A ProviderError in a few honest words ("" for anything else)."""
    if not isinstance(e, ProviderError):
        return ""
    if e.code in PLAN_ERRORS:
        return PLAN_ERRORS[e.code]
    if e.status_code == 401:
        return "the key or sign-in was refused (authentication failed)"
    if e.status_code == 403:
        return "this account may not use that model"
    if e.status_code == 404:
        return "the model was not found for this account"
    if e.status_code == 429:
        return "rate limited; try again later"
    if e.status_code >= 500:
        return "the model provider had an error; try again later"
    return f"the provider answered {e.status_code}: {e.message[:160]}"


def function_tools() -> list[dict]:
    """openai_bedrock.FUNCTIONS (Converse toolSpec) -> Responses function tools."""
    out = []
    for f in FUNCTIONS:
        spec = f["toolSpec"]
        out.append({"type": "function", "name": spec["name"], "description": spec["description"],
                    "parameters": spec["inputSchema"]["json"], "strict": False})
    return out


def tools_for(plan: bool) -> list[dict]:
    fns = function_tools()
    if not plan:
        return fns
    return [{"type": "namespace", "name": NAMESPACE, "description": "Act on this Mac's screen.", "tools": fns}]


def _image_url(block) -> str:
    src = _get(block, "source") or {}
    return f"data:{_get(src, 'media_type') or 'image/png'};base64,{_get(src, 'data') or ''}"


def to_responses(messages: list) -> list:
    """The loop's messages -> Responses `input` items (every function call gets exactly one output)."""
    items, pending = [], []
    for m in messages:
        role, content = _get(m, "role"), _get(m, "content")
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        if role == "assistant":
            raw = next((_get(b, "items") for b in content if _get(b, "type") == "responses_raw"), None)
            if raw is None:
                raw = [{"type": "message", "role": "assistant",
                        "content": [{"type": "output_text", "text": _get(b, "text")}]}
                       for b in content if _get(b, "type") == "text" and _get(b, "text")]
            for it in raw:
                if it.get("type") in ("message", "function_call"):     # reasoning items are not replayed (store: false)
                    items.append({k: v for k, v in it.items() if k not in ("id", "status")} | (
                        {"role": "assistant"} if it.get("type") == "message" else {}))
            pending = [it["call_id"] for it in raw if it.get("type") == "function_call"]
            continue
        answered, parts = set(), []
        for b in content:
            t = _get(b, "type")
            if t == "tool_result":
                cid = _get(b, "tool_use_id")
                inner = _get(b, "content")
                items.append({"type": "function_call_output", "call_id": cid, "output": _result_text(inner)})
                answered.add(cid)
                parts += [{"type": "input_image", "image_url": _image_url(c)}
                          for c in (inner if isinstance(inner, list) else []) if _get(c, "type") == "image"]
            elif t == "text" and (_get(b, "text") or "").strip():
                parts.append({"type": "input_text", "text": _get(b, "text")})
            elif t == "image":
                parts.append({"type": "input_image", "image_url": _image_url(b)})
        for cid in pending:
            if cid not in answered:
                items.append({"type": "function_call_output", "call_id": cid, "output": DONE_ALONE})
        pending = []
        if parts:
            items.append({"type": "message", "role": "user", "content": parts})
    return items


def last_image_size(items: list):
    for it in reversed(items):
        for c in reversed(it.get("content") or [] if isinstance(it.get("content"), list) else []):
            if c.get("type") == "input_image":
                url = c.get("image_url") or ""
                try:
                    return png_size(base64.b64decode(url.split(",", 1)[1]))
                except (IndexError, ValueError):
                    return None
    return None


def _fname(it: dict) -> str:
    name = it.get("name") or ""
    if "." in name:                                           # "mac.click" (namespaced)
        name = name.rsplit(".", 1)[1]
    return name


def from_responses(r: dict, size=None) -> dict:
    """A completed Response -> the loop's response shape."""
    out = r.get("output") or []
    content, uses, done = [], [], None
    for it in out:
        t = it.get("type")
        if t == "message":
            for c in it.get("content") or []:
                if c.get("type") == "output_text" and (c.get("text") or "").strip():
                    content.append({"type": "text", "text": c["text"]})
                elif c.get("type") == "refusal":
                    return {"content": content, "stop_reason": "refusal",
                            "stop_details": {"category": "refusal", "explanation": c.get("refusal") or ""},
                            "usage": _usage(r)}
        elif t == "function_call":
            try:
                inp = json.loads(it.get("arguments") or "{}")
            except ValueError:
                raise ModelOutputError("the model's tool call was not valid JSON") from None
            name = _fname(it)
            if name == "done":
                done = str((inp or {}).get("summary") or "Finished.")
                continue
            name, inp, computer = _member(name, dict(inp or {}), size)
            u = {"type": "tool_use", "id": it.get("call_id"), "name": name, "input": inp}
            if computer:
                u["toolset_name"] = COMPUTER
            uses.append(u)
    status = r.get("status") or "completed"
    if status == "incomplete":
        why = ((r.get("incomplete_details") or {}).get("reason") or "")
        if why == "content_filter":
            return {"content": content, "stop_reason": "refusal", "stop_details": {"category": why},
                    "usage": _usage(r)}
        return {"content": content, "stop_reason": "max_tokens", "usage": _usage(r)}
    if status not in ("completed",):
        raise ModelOutputError(f"the model's answer could not be used ({status})")
    if done is not None and not uses:
        return {"content": content + [{"type": "text", "text": done}], "stop_reason": "end_turn", "usage": _usage(r)}
    return {"content": content + uses + [{"type": "responses_raw", "items": out}],
            "stop_reason": "tool_use" if uses else "end_turn", "usage": _usage(r)}


def _usage(r: dict) -> dict:
    u = r.get("usage") or {}
    cached = int(((u.get("input_tokens_details") or {}).get("cached_tokens")) or 0)
    return {"input_tokens": int(u.get("input_tokens") or 0) - cached, "output_tokens": int(u.get("output_tokens") or 0),
            "cache_read_input_tokens": cached, "cache_creation_input_tokens": 0}


def read_events(lines) -> dict:
    """Server-sent events -> the final response object (from `response.completed`, else the last one seen)."""
    final, data = None, []
    for raw in itertools.chain(lines, [""]):              # a stream may end without the last blank line
        line = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
        line = line.rstrip("\r\n")
        if line.startswith("data:"):
            data.append(line[5:].strip())
            continue
        if line == "" and data:
            payload, data = "\n".join(data), []
            if payload == "[DONE]":
                break
            try:
                ev = json.loads(payload)
            except ValueError:
                continue
            kind = ev.get("type") or ""
            if kind in ("response.completed", "response.incomplete", "response.failed"):
                final = ev.get("response") or final
                if kind == "response.failed":
                    err = (final or {}).get("error") or {}
                    raise ProviderError(500, str(err.get("message") or "the response failed"), str(err.get("code") or ""))
            elif kind == "error":
                raise ProviderError(int(ev.get("status") or 400), str(ev.get("message") or "error"),
                                    str(ev.get("code") or ""))
    if final is None:
        raise ModelOutputError("the answer ended before it was complete")
    return final


class ResponsesClient:
    """`client.messages.create(model=, max_tokens=, system=, messages=, ...)` over POST /v1/responses.
    token() -> the bearer token (an API key, or a fresh ChatGPT access token). plan: the ChatGPT plan rules."""

    screenshot_each_turn = True

    def __init__(self, token, plan: bool = False, effort: str | None = EFFORT, base: str = API, opener=None):
        self.token, self.plan, self.effort, self.base = token, plan, effort, base
        self.open = opener or urllib.request.urlopen
        self.messages = self

    def _request(self, method: str, path: str, body: dict | None = None):
        req = urllib.request.Request(self.base + path, method=method,
                                     data=None if body is None else json.dumps(body).encode("utf-8"))
        req.add_header("Authorization", f"Bearer {self.token()}")
        if body is not None:
            req.add_header("Content-Type", "application/json")
            req.add_header("Accept", "text/event-stream" if body.get("stream") else "application/json")
        try:
            return self.open(req, timeout=TIMEOUT)
        except urllib.error.HTTPError as e:
            try:
                err = (json.loads(e.read() or b"{}").get("error") or {})
            except ValueError:
                err = {}
            raise ProviderError(e.code, str(err.get("message") or e.reason), str(err.get("code") or "")) from None

    def body(self, model: str, max_tokens: int, system: str, items: list, plain: bool = False) -> dict:
        """plain: a one-answer request (goal mode's step picker): no agent tools, no agent instructions."""
        b = {"model": model, "instructions": system if plain else system + SYSTEM_EXTRA, "input": items,
             "store": False, "stream": True}
        if self.effort is not None:
            b["reasoning"] = {"effort": self.effort}
        if not plain:
            b["tools"], b["tool_choice"] = tools_for(self.plan), "auto"
        if not self.plan:
            b["max_output_tokens"] = int(max_tokens)
        return b

    def create(self, *, model: str, max_tokens: int, system: str, messages: list, plain: bool = False,
               **_ignored) -> dict:
        items = to_responses(messages)
        with self._request("POST", "/responses", self.body(model, max_tokens, system, items, plain)) as resp:
            final = read_events(resp)
        return from_responses(final, last_image_size(items))

    def models(self) -> list[str]:
        """The model ids this key / sign-in can use (the settings window's list), GPT models first."""
        with self._request("GET", "/models") as resp:
            data = json.loads(resp.read() or b"{}").get("data") or []
        ids = [m.get("id") for m in data if m.get("id") and m.get("visibility", "list") == "list"]
        return sorted(ids, key=lambda i: (not i.startswith("gpt-"), i))

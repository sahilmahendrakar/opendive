import io
import json

import pytest

from fastcu import settings
from fastcu.agent import client
from fastcu.agent.openai_responses import ProviderError
from fastcu.agent.vercel_gateway import GatewayClient
from fastcu.ui.prefs import test_connection as check_connection


def test_gateway_only_keeps_local_models_and_requires_confirmation(tmp_path):
    path = tmp_path / "settings.toml"
    path.write_text('[privacy]\ngateway_only = true\n[actions]\nmodel = "jev"\n'
                    '[goal]\npicker = "jev"\n[handoff]\nprovider = "openai"\nmodel = "gpt-5"\n')
    values = settings.load(str(path), env={}).values
    assert values["actions.model"] == "kinglet"
    assert values["goal.picker"] == "auto"
    assert values["goal.kinglet_first"]
    assert values["handoff.provider"] == settings.GATEWAY
    assert values["handoff.model"] == settings.GATEWAY_MODEL
    assert values["handoff.ask_first"]
    assert not client.availability(values, {})[0]
    assert not check_connection("typesafe", values, {}, None)[0]
    assert not client.credentials({**values, "handoff.provider": "openai"}, {})[0]


def test_gateway_reuses_responses_tools_and_never_requests_without_key(tmp_path):
    env = {"FASTCU_SETTINGS": str(tmp_path / "settings.toml")}
    sent = []

    def opener(req, timeout):
        sent.append(req)
        response = {"status": "completed", "output": [
            {"type": "function_call", "name": "type", "call_id": "c1", "arguments": '{"text":"example"}'}
        ]}
        return io.BytesIO(("data: " + json.dumps({"type": "response.completed", "response": response})
                           + "\n\n").encode())

    gateway = GatewayClient(env, opener=opener)
    args = dict(model=settings.GATEWAY_MODEL, max_tokens=200, system="Test",
                messages=[{"role": "user", "content": "Type a sample"}])
    with pytest.raises(ProviderError):
        gateway.create(**args)
    assert not sent
    (tmp_path / ".env.local").write_text("AI_GATEWAY_API_KEY=fake-for-test\n")
    answer = gateway.create(**args)
    assert answer["content"][0]["input"] == {"text": "example"}
    assert sent[0].full_url == "https://ai-gateway.vercel.sh/v1/responses"
    assert sent[0].get_header("Authorization") == "Bearer fake-for-test"
    body = json.loads(sent[0].data)
    assert body["model"] == settings.GATEWAY_MODEL
    assert body["tools"] and body["store"] is False and "reasoning" not in body


def test_gateway_only_does_not_upload_in_show_me():
    from types import SimpleNamespace
    from fastcu.agent.handoff import Handoff

    handoff = Handoff({"privacy.gateway_only": True, "handoff.ask_first": True})
    messages = []
    assert not handoff.confirm("test", SimpleNamespace(dry_run=True, out=messages.append))
    assert messages and handoff.last.status == "declined"

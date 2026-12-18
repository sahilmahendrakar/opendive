"""Vercel AI Gateway uses the same Responses protocol as the hand-off loop."""

import os
import shlex
import urllib.request
from pathlib import Path

from .. import keychain as K
from ..settings import default_path
from .openai_responses import ProviderError, ResponsesClient

API = "https://ai-gateway.vercel.sh/v1"
KEY = "AI_GATEWAY_API_KEY"


def key_source(env, store=None) -> tuple[str, str]:
    value, source = K.key(K.GATEWAY_KEY, env, store)
    if value and value.strip():
        return value.strip(), source
    path = Path(default_path(env)).with_name(".env.local")
    try:
        with path.open(encoding="utf-8") as file:
            for line in file:
                name, sep, value = line.strip().removeprefix("export ").partition("=")
                if sep and name.strip() == KEY:
                    words = shlex.split(value, comments=True)
                    return (words[0], "dotenv") if len(words) == 1 and words[0] else ("", "")
    except (OSError, UnicodeError, ValueError):
        pass
    return "", ""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ProviderError(code, "Vercel AI Gateway redirected the request")


class GatewayClient(ResponsesClient):
    def __init__(self, env=None, opener=None, store=None):
        env = os.environ if env is None else env
        def token():
            key, _ = key_source(env, store)
            if not key:
                raise ProviderError(401, "add a Vercel AI Gateway key in Accounts")
            return key

        open_gateway = opener or urllib.request.build_opener(NoRedirect()).open
        super().__init__(token, effort=None, base=API, opener=open_gateway)

    def create(self, **kwargs):
        try:
            return super().create(**kwargs)
        except ProviderError as error:
            # Gateway/provider error bodies can echo sensitive request details.
            raise ProviderError(error.status_code, "Vercel AI Gateway rejected the request") from None

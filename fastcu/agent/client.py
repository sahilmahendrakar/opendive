"""The online model client: availability checks (no network) and the SDK client, imported lazily.

The Anthropic Python SDK is optional (`pip install -e ".[agent]"`, or ".[bedrock]" for Amazon Bedrock);
`import fastcu` works without it. Nothing here makes a request: `availability` only looks at installed
packages and the environment, and `make_client` only constructs the client.

SDK names (claude-api skill, Provider Clients; checked against anthropic 2.21.0):
    anthropic.Anthropic()                                  ANTHROPIC_API_KEY from the environment
    anthropic.AnthropicBedrockMantle(aws_region=...)       the AWS credential chain; model ids "anthropic.<id>"
OpenAI models on Amazon Bedrock ("openai-bedrock"): boto3's bedrock-runtime Converse API behind an adapter with
the same `messages.create` shape (fastcu/agent/openai_bedrock.py); the AWS credential chain; model ids are the
inference profile ids ("us.openai.gpt-6.1-sol").
"""
from __future__ import annotations

import importlib.util
import os

from .. import keychain as K
from ..settings import ANTHROPIC, BEDROCK, CHATGPT, GATEWAY, OPENAI, OPENAI_BEDROCK

AWS_PROVIDERS = (BEDROCK, OPENAI_BEDROCK)
INSTALL = {ANTHROPIC: "pip install -e '.[agent]'", BEDROCK: "pip install -e '.[bedrock]'",
           OPENAI_BEDROCK: "pip install -e '.[openai-bedrock]'", OPENAI: "", CHATGPT: ""}
NEEDS = {ANTHROPIC: ("anthropic",), BEDROCK: ("anthropic", "botocore"), OPENAI_BEDROCK: ("boto3",),
         OPENAI: (), CHATGPT: (), GATEWAY: ()}             # OpenAI's own API: the standard library only (openai_responses.py)
WHERE = {ANTHROPIC: "Anthropic API", BEDROCK: "Amazon Bedrock", OPENAI_BEDROCK: "Amazon Bedrock",
         OPENAI: "OpenAI API", CHATGPT: "ChatGPT plan", GATEWAY: "Vercel AI Gateway"}
KEY_VARS = ("ANTHROPIC_API_KEY",)
AWS_VARS = ("AWS_ACCESS_KEY_ID", "AWS_PROFILE", "AWS_BEARER_TOKEN_BEDROCK", "AWS_WEB_IDENTITY_TOKEN_FILE",
            "AWS_CONTAINER_CREDENTIALS_FULL_URI", "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI")


class AgentUnavailable(RuntimeError):
    """The online agent cannot be used (the message says what is missing, never a secret)."""


def _have(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def region(values: dict, env) -> str:
    return values.get("handoff.aws_region") or env.get("AWS_REGION") or env.get("AWS_DEFAULT_REGION") or ""


def credentials(values: dict, env, home: str | None = None) -> tuple[bool, str]:
    """Do credentials LOOK present (environment / files only: no request, no AWS call)? (ok, what is missing)"""
    if values.get("privacy.gateway_only") and values.get("handoff.provider") != GATEWAY:
        return False, "only Vercel AI Gateway is allowed by the privacy setting"
    if values.get("handoff.provider") == GATEWAY:
        from .vercel_gateway import key_source
        if not key_source(env)[0]:
            return False, "add a Vercel AI Gateway key in Settings > Accounts"
        return True, ""
    if values.get("handoff.provider") in AWS_PROVIDERS:
        home = home or os.path.expanduser("~")
        files = [os.path.join(home, ".aws", f) for f in ("credentials", "config")]
        if not (any(env.get(v) for v in AWS_VARS) or any(os.path.exists(f) for f in files)):
            return False, "no AWS credentials found, or the sign-in expired (aws login / aws sso login / aws configure, or AWS_PROFILE)"
        if not region(values, env):
            return False, "no AWS region (set handoff.aws_region or AWS_REGION)"
        return True, ""
    if values.get("handoff.provider") == OPENAI:
        if not K.key(K.OPENAI_KEY, env)[0]:
            return False, "no OpenAI API key (add one in Settings, or set OPENAI_API_KEY)"
        return True, ""
    if values.get("handoff.provider") == CHATGPT:
        st = K.chatgpt_session()
        if not st or not st.get("refresh_token"):
            return False, "not signed in to ChatGPT (Settings > Models > Sign in with ChatGPT)"
        if not st.get("plan"):
            return False, "this ChatGPT sign-in does not allow plan usage for apps"
        return True, ""
    if not K.key(K.ANTHROPIC_KEY, env)[0]:
        return False, "no Anthropic API key (add one in Settings, or set ANTHROPIC_API_KEY)"
    return True, ""


def package(values: dict) -> tuple[bool, str]:
    provider = values.get("handoff.provider", ANTHROPIC)
    missing = [m for m in NEEDS.get(provider, NEEDS[ANTHROPIC]) if not _have(m)]
    if missing:
        return False, f"the {' and '.join(missing)} package is not installed ({INSTALL.get(provider, '')})"
    return True, ""


def availability(values: dict, env=None) -> tuple[bool, str]:
    """Could the online agent run with these settings? (ok, plain reason when not). Ignores handoff.mode."""
    env = os.environ if env is None else env
    for ok, why in (package(values), credentials(values, env)):
        if not ok:
            return False, why
    return True, ""


def model_id(values: dict) -> str:
    m = values.get("handoff.model") or ""
    if values.get("handoff.provider") == BEDROCK and not m.startswith(("anthropic.", "global.", "us.", "eu.",
                                                                       "apac.", "jp.", "arn:")):
        return "anthropic." + m           # Bedrock model ids take the anthropic. prefix (claude-api skill)
    return m


def label(values: dict) -> str:
    """What the HUD shows: "claude-opus-5-5 · Anthropic API" / "... · Amazon Bedrock" / "... · ChatGPT plan"."""
    where = WHERE.get(values.get("handoff.provider"), "Anthropic API")
    return f"{values.get('handoff.model')} · {where}"


def make_client(values: dict, env=None):
    """The SDK client for these settings (raises AgentUnavailable). Constructs only; sends nothing."""
    env = os.environ if env is None else env
    ok, why = availability(values, env)
    if not ok:
        raise AgentUnavailable(why)
    provider = values.get("handoff.provider")
    if provider == GATEWAY:
        from .vercel_gateway import GatewayClient
        return GatewayClient(env)
    if provider == OPENAI_BEDROCK:
        from .openai_bedrock import ConverseClient
        return ConverseClient.connect(region(values, env))
    if provider == OPENAI:
        from .openai_responses import ResponsesClient
        return ResponsesClient(lambda: K.key(K.OPENAI_KEY, env)[0] or "")
    if provider == CHATGPT:
        from .chatgpt_auth import access_token
        from .openai_responses import ResponsesClient
        return ResponsesClient(access_token, plan=True)
    import anthropic
    if provider == BEDROCK:
        return anthropic.AnthropicBedrockMantle(aws_region=region(values, env))
    value, where = K.key(K.ANTHROPIC_KEY, env)
    return anthropic.Anthropic() if where == "env" else anthropic.Anthropic(api_key=value)


def describe_error(e: Exception, model: str = "") -> str:
    """A model call that failed, in a few honest words (never the request, never a key)."""
    try:
        import anthropic as A
    except ImportError:
        A = None
    if A is not None:
        chain = [(A.AuthenticationError, "the API key was refused (authentication failed)"),
                 (A.PermissionDeniedError, "this key may not use that model or feature"),
                 (A.NotFoundError, f"the model {model!r} was not found"),
                 (A.RateLimitError, "rate limited (after the SDK's own retries); try again later"),
                 (A.BadRequestError, None),
                 (A.APITimeoutError, "the request timed out"),
                 (A.APIConnectionError, "no connection to the model provider")]
        for cls, msg in chain:
            if isinstance(e, cls):
                return msg or f"the request was rejected: {str(getattr(e, 'message', e))[:200]}"
        if isinstance(e, A.APIStatusError):
            return f"the provider answered {e.status_code}: {str(getattr(e, 'message', e))[:160]}"
    aws = _describe_aws(e, model)
    if aws:
        return aws
    from .openai_responses import describe as describe_openai
    from .chatgpt_auth import SignInError
    if isinstance(e, SignInError):
        return str(e)
    oa = describe_openai(e)
    if oa:
        return oa
    status = getattr(e, "status_code", None)
    if status is not None:
        return f"the provider answered {status}: {str(getattr(e, 'message', e))[:160]}"
    return f"{type(e).__name__}: {str(e)[:200]}"


AWS_ERRORS = {
    "AccessDeniedException": "AWS refused access to the model {model!r} (IAM permissions or model access / "
                             "AWS Marketplace subscription in the Bedrock console)",
    "UnrecognizedClientException": "the AWS credentials were refused",
    "ExpiredTokenException": "the AWS sign-in has expired (aws login or aws sso login)",
    "ResourceNotFoundException": "the model {model!r} was not found in this AWS region",
    "ThrottlingException": "rate limited by Bedrock; try again later",
    "ServiceQuotaExceededException": "a Bedrock quota was exceeded; try again later",
    "ModelTimeoutException": "the model took too long to answer",
    "ServiceUnavailableException": "Bedrock is unavailable right now; try again later",
    "InternalServerException": "Bedrock had an internal error; try again later",
    "ModelNotReadyException": "the model is not ready; try again in a moment",
}


def _describe_aws(e: Exception, model: str) -> str:
    """botocore errors (the openai-bedrock provider), by class / error code only; never the request."""
    name = type(e).__name__
    if name in ("EndpointConnectionError", "ConnectionClosedError", "ProxyConnectionError", "SSLError"):
        return "no connection to the model provider"
    if name in ("ReadTimeoutError", "ConnectTimeoutError"):
        return "the request timed out"
    if name in ("NoCredentialsError", "PartialCredentialsError", "CredentialRetrievalError"):
        return "no usable AWS credentials"
    resp = getattr(e, "response", None)
    if not isinstance(resp, dict):
        return ""
    code = (resp.get("Error") or {}).get("Code", "") or name
    if code in AWS_ERRORS:
        return AWS_ERRORS[code].format(model=model)
    if code == "ValidationException":
        return f"the request was rejected: {str((resp.get('Error') or {}).get('Message', ''))[:200]}"
    return f"the provider answered {code}"

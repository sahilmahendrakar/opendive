"""fastcu's user settings: one small TOML file, merged as defaults < file < environment < CLI flags.

    python -m fastcu.settings show                       # every key, its value and where it came from
    python -m fastcu.settings set handoff.mode online    # writes the settings file
    python -m fastcu.settings path                       # where the file is

The file (default ~/.config/fastcu/settings.toml, or $XDG_CONFIG_HOME/fastcu/settings.toml; the environment
variable FASTCU_SETTINGS or the CLI flag `--settings` of `python -m fastcu.live` names another one):

    [handoff]
    mode = "local"            # "local" (default): nothing is ever sent to an online model
                              # "online": hand-offs go to the online agent (needs credentials, docs/handoff.md)
    provider = "anthropic"    # default. "anthropic" (API key) | "chatgpt" (ChatGPT plan sign-in) | "openai" (API key)
    model = "claude-sonnet-5-5"  # when not set: the provider's default (DEFAULT_MODELS)
    max_steps = 20            # hard limit: tool calls the agent may make per hand-off
    max_seconds = 180         # hard limit: wall-clock seconds per hand-off

    ask_first = false         # true: every hand-off asks first ("Hand this off to ...?"), nothing is sent before a yes

    [speech]
    model = "earlybird"       # "earlybird" (default: 29M, words while you speak) | "parakeet" (0.6B, more accurate,
                              # words a little later; MLX on Apple Silicon, downloaded once, ~1.2 GB)
    parakeet = "mlx-community/parakeet-tdt-0.6b-v2"   # the Parakeet weights (Hugging Face repo or local folder)

    [ui]
    mode = "act"              # the interface (`python -m fastcu.live --ui`) starts in "act" (default: it really
                              # does things; risky actions still always ask) or "show" (Show me: a dry run)
    shortcut = "ctrl-opt-space"   # listen on / off (the CLI flag --ui-shortcut wins)
    type_shortcut = "ctrl-opt-t"  # the capsule's text field ("none": no such shortcut)
    hold = "ctrl-opt"         # hold these alone to talk ("none": off)

The settings window (menu bar > Settings..., Command-comma) writes this same file.

The file NEVER holds a secret: a key that looks like one is refused. API keys come from the macOS Keychain
(the settings window saves them there, fastcu/keychain.py) or the environment (ANTHROPIC_API_KEY,
OPENAI_API_KEY); a ChatGPT sign-in is kept in the Keychain too. Nothing here prints a secret.

Environment overrides: FASTCU_HANDOFF_MODE, FASTCU_HANDOFF_PROVIDER, FASTCU_HANDOFF_MODEL,
FASTCU_HANDOFF_MAX_STEPS, FASTCU_HANDOFF_MAX_SECONDS, FASTCU_HANDOFF_AWS_REGION, FASTCU_UI_MODE.
"""
from __future__ import annotations

import os
import sys
import tomllib
from dataclasses import dataclass, field

ENV_PATH = "FASTCU_SETTINGS"
LOCAL, ONLINE = "local", "online"
ANTHROPIC, BEDROCK, OPENAI_BEDROCK = "anthropic", "bedrock", "openai-bedrock"
OPENAI, CHATGPT = "openai", "chatgpt"          # the OpenAI API with a key | a ChatGPT Plus / Pro sign-in (plan usage)
# Amazon Bedrock is not offered (owner 12-18: untested in the app; launch with Anthropic and OpenAI). The ids stay
# for the dev tools (fastcu.goal's teacher); a settings file naming one falls back to the default.
GATEWAY = "vercel-gateway"
GATEWAY_MODEL = "moonshotai/kimi-k3.1-pro"
PROVIDERS = (ANTHROPIC, OPENAI, CHATGPT, GATEWAY)
RETIRED_PROVIDERS = (BEDROCK, OPENAI_BEDROCK)
EARLYBIRD, PARAKEET = "earlybird", "parakeet"
SPEECH_MODELS = (EARLYBIRD, PARAKEET)
KINGLET, JEV = "kinglet", "jev"                # computer use: OpenDive's own model on this Mac | TypeSafe's Jev (cloud)
ACTION_MODELS = (KINGLET, JEV)
JEV_MODEL = "jev-latest"
PARAKEET_WEIGHTS = "mlx-community/parakeet-tdt-0.6b-v2"   # English; the one measured on one speaker's recordings (12-15)
ACT, SHOW = "act", "show"
DEFAULT_PROVIDER = ANTHROPIC             # the provider when the user turns online on without choosing one
DEFAULT_MODEL = "claude-opus-5-5"        # the claude-api skill's default model (2026-12-15)
# handoff.model when the user did not set it, per provider. OpenAI on Bedrock: the strongest OpenAI vision model
# this account could keep invoking on 2026-12-15 (results/handoff-openai-v1/README.md); others (gpt-6.1-terra,
# the Astra line) need an AWS Marketplace subscription first.
DEFAULT_MODELS = {ANTHROPIC: "claude-sonnet-5-5", BEDROCK: "claude-sonnet-5-5", OPENAI_BEDROCK: "us.openai.gpt-6.1-sol",
                  OPENAI: "gpt-6-luna", CHATGPT: "gpt-6-luna", GATEWAY: GATEWAY_MODEL}   # Sonnet and Luna by default
SHORTCUT, TYPE_SHORTCUT, HOLD = "ctrl-opt-space", "ctrl-opt-t", "ctrl-opt"   # fastcu.ui.mac's defaults

# key -> (default, kind, check). kind: str | int | float
SCHEMA: dict[str, tuple] = {
    "handoff.mode": (LOCAL, str, (LOCAL, ONLINE)),
    "privacy.gateway_only": (False, bool, None),
    "handoff.provider": (DEFAULT_PROVIDER, str, PROVIDERS),
    "handoff.model": (DEFAULT_MODEL, str, None),
    "handoff.max_steps": (20, int, (1, 200)),
    "handoff.max_seconds": (180, float, (5, 3600)),
    "handoff.aws_region": ("", str, None),
    "handoff.ask_first": (False, bool, None),
    "speech.model": (EARLYBIRD, str, SPEECH_MODELS),
    "speech.parakeet": (PARAKEET_WEIGHTS, str, None),
    "actions.model": (KINGLET, str, ACTION_MODELS),  # who picks the action (Jev: the "which" step, fastcu.live.jev)
    "actions.jev_model": (JEV_MODEL, str, None),
    "goal.on": (True, bool, None),                     # multi-step goal mode, on by default ("it should just be default"; --no-goal turns it off)
    "goal.kinglet_first": (False, bool, None),         # Reasoning on: Kinglet picks steps first, the reasoning model from its first @stuck / unsure step
    "goal.escalate_below": (0.5, float, (0.0, 1.0)),   # "unsure": Kinglet's probability of its answer below this
    "goal.picker": ("auto", str, ("auto", KINGLET, JEV, "handoff")),  # who picks goal-mode steps (fastcu.goal.pickers)
    "ui.mode": (ACT, str, (ACT, SHOW)),
    "ui.shortcut": (SHORTCUT, str, None),
    "ui.type_shortcut": (TYPE_SHORTCUT, str, None),
    "ui.hold": (HOLD, str, None),
    "ui.welcomed": (False, bool, None),            # the first-run welcome was seen (Settings > Welcome)
    "ui.onboarding_step": (0, int, (0, 3)),          # where the first-run welcome was left (a restart resumes it)
}
SECRET_WORDS = ("key", "secret", "token", "password", "credential")


class SettingsError(ValueError):
    """A settings file, variable or flag that is not valid (the message says which and why)."""


def env_name(key: str) -> str:
    return "FASTCU_" + key.replace(".", "_").upper()


def default_path(env=None) -> str:
    env = os.environ if env is None else env
    if env.get(ENV_PATH):
        return os.path.expanduser(env[ENV_PATH])
    base = env.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(base, "fastcu", "settings.toml")


def parse_value(key: str, value, where: str):
    """A value for `key` from a file / variable / flag (strings are converted), checked against SCHEMA."""
    if key not in SCHEMA:
        if any(w in key.lower() for w in SECRET_WORDS):
            raise SettingsError(f"{where}: {key!r} looks like a secret; settings never hold secrets "
                                "(set ANTHROPIC_API_KEY in the environment, or use the AWS credential chain)")
        raise SettingsError(f"{where}: unknown setting {key!r} (known: {', '.join(SCHEMA)})")
    _, kind, check = SCHEMA[key]
    try:
        if kind is bool:
            if isinstance(value, str) and value.strip().lower() in ("true", "1", "yes", "on"):
                v = True
            elif isinstance(value, str) and value.strip().lower() in ("false", "0", "no", "off"):
                v = False
            elif isinstance(value, bool):
                v = value
            else:
                raise ValueError
        elif kind is int:
            if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
                raise ValueError
            v = int(value)
        elif kind is float:
            if isinstance(value, bool):
                raise ValueError
            v = float(value)
        else:
            if not isinstance(value, str):
                raise ValueError
            v = value.strip()
    except (TypeError, ValueError):
        raise SettingsError(f"{where}: {key} must be {kind.__name__}, got {value!r}") from None
    if isinstance(check, tuple) and kind is str and v not in check:
        raise SettingsError(f"{where}: {key} must be one of {', '.join(check)}, got {v!r}")
    if isinstance(check, tuple) and kind in (int, float) and not (check[0] <= v <= check[1]):
        raise SettingsError(f"{where}: {key} must be between {check[0]} and {check[1]}, got {v!r}")
    if key in ("handoff.model", "speech.parakeet", "actions.jev_model", "ui.shortcut") and not v:
        raise SettingsError(f"{where}: {key} must not be empty")
    return v


def _flatten(d: dict, where: str, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        name = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, where, name + "."))
        else:
            out[name] = v
    return out


def read_file(path: str, unknown: dict | None = None) -> dict:
    """The file's settings, flat and checked ({} when there is no file).
    A setting this version does not know (written by a newer or a development version, which share the file)
    is left out and put in `unknown` instead of stopping the start; a secret-looking one is still refused."""
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "rb") as f:
            raw = tomllib.load(f)
    except tomllib.TOMLDecodeError as e:
        raise SettingsError(f"{path}: not valid TOML ({e})") from None
    out = {}
    for k, v in _flatten(raw, path).items():
        if k == "handoff.provider" and v in RETIRED_PROVIDERS:
            if unknown is not None:          # a Bedrock choice from a development build: the default instead
                unknown[f"{k} = {v!r}"] = v
            continue
        if k not in SCHEMA and not any(w in k.lower() for w in SECRET_WORDS):
            if unknown is not None:
                unknown[k] = v
            continue
        out[k] = parse_value(k, v, path)
    return out


@dataclass
class Settings:
    values: dict
    sources: dict                       # key -> "default" | "file" | "env" | "cli"
    path: str
    notes: list = field(default_factory=list)

    def __getitem__(self, key: str):
        return self.values[key]

    def get(self, key: str, default=None):
        return self.values.get(key, default)


def load(path: str | None = None, env=None, cli: dict | None = None) -> Settings:
    """defaults < file < environment < cli (a {key: value} dict, e.g. from `--set KEY=VALUE`)."""
    env = os.environ if env is None else env
    path = os.path.expanduser(path) if path else default_path(env)
    values = {k: spec[0] for k, spec in SCHEMA.items()}
    sources = {k: "default" for k in SCHEMA}
    unknown: dict = {}
    for k, v in read_file(path, unknown).items():
        values[k], sources[k] = v, "file"
    notes = [f"{path}: {k} is not a setting of this version (left as it is, not used)" for k in sorted(unknown)]
    for n in notes:
        print(f"settings: {n}", file=sys.stderr)
    for k in SCHEMA:
        if env.get(env_name(k)) not in (None, ""):
            values[k], sources[k] = parse_value(k, env[env_name(k)], f"${env_name(k)}"), "env"
    for k, v in (cli or {}).items():
        values[k], sources[k] = parse_value(k, v, "command line"), "cli"
    if values["privacy.gateway_only"]:
        restricted = {"actions.model": KINGLET, "handoff.provider": GATEWAY,
                      "handoff.ask_first": True, "goal.kinglet_first": True}
        if values["goal.picker"] == JEV:
            restricted["goal.picker"] = "auto"
        for key, value in restricted.items():
            values[key], sources[key] = value, "privacy.gateway_only"
    if sources["handoff.model"] == "default":         # a model nobody chose follows the provider
        values["handoff.model"] = DEFAULT_MODELS[values["handoff.provider"]]
    elif not model_fits(values["handoff.provider"], values["handoff.model"]):
        values["handoff.model"] = DEFAULT_MODELS[values["handoff.provider"]]   # e.g. a Claude model left behind
        sources["handoff.model"] = "default"                                   # after switching to ChatGPT
    return Settings(values, sources, path, notes)


def model_fits(provider: str, model: str) -> bool:
    """Can `provider` serve `model` at all (by its name)? Keeps a model chosen for one provider from being sent to
    another after the provider changes. Unknown shapes pass (a custom id, an ARN)."""
    m = (model or "").lower()
    claude = "claude" in m or m.startswith("anthropic.")
    openai_like = m.startswith(("gpt-", "o1", "o3", "o4", "o5", "us.openai.", "openai."))
    if provider == GATEWAY:
        return "/" in m
    if provider in (ANTHROPIC, BEDROCK):
        return not openai_like
    if provider in (OPENAI, CHATGPT, OPENAI_BEDROCK):
        return not claude
    return True


def parse_assignments(items: list[str]) -> dict:
    """["handoff.mode=online", ...] (the --set flag) -> {key: value as given}."""
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SettingsError(f"--set {it!r}: expected KEY=VALUE")
        k, v = it.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, str):
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


def dumps(values: dict) -> str:
    """Flat {key: value} -> TOML, one table per prefix (only the keys given)."""
    tables: dict[str, list[str]] = {}
    for k in sorted(values):
        t, name = k.rsplit(".", 1)
        tables.setdefault(t, []).append(f"{name} = {_toml_value(values[k])}")
    return "# fastcu settings (python -m fastcu.settings). Never put a secret here.\n" + "".join(
        f"\n[{t}]\n" + "\n".join(lines) + "\n" for t, lines in tables.items())


def set_value(key: str, value, path: str | None = None, env=None) -> str:
    """Write one setting to the file (other keys in it kept). Returns the path."""
    return set_values({key: value}, path, env)


def set_values(changes: dict, path: str | None = None, env=None, unset: tuple = ()) -> str:
    """Write several settings at once (one file write; the settings window). Keys in `unset` are removed from the
    file (back to their default). Every value is checked before anything is written. Returns the path."""
    path = os.path.expanduser(path) if path else default_path(env)
    checked = {k: parse_value(k, v, "set") for k, v in changes.items()}
    current = read_file(path, keep := {})
    current.update(keep)                                # other versions' settings stay in the file
    current.update(checked)
    for k in unset:
        current.pop(k, None)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(dumps(current))
    os.replace(tmp, path)
    return path


def describe(s: Settings, env=None) -> list[str]:
    """`show`: every key with its value and source, and what the online hand-off would need (never a secret)."""
    env = os.environ if env is None else env
    lines = [f"settings file: {s.path}" + ("" if os.path.exists(s.path) else " (not there: defaults)")]
    for k in SCHEMA:
        lines.append(f"  {k} = {_toml_value(s.values[k])}    ({s.sources[k]})")
    from .agent.client import availability
    ok, why = availability(s.values, env)
    if s.values["handoff.mode"] == LOCAL:
        lines.append("hand-off: local only (nothing is sent to an online model)")
    else:
        lines.append("hand-off: online, ready" if ok else f"hand-off: online is set but cannot be used: {why} "
                     "(fastcu behaves as local)")
    return lines


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    path = None
    if argv[:1] == ["--settings"] and len(argv) >= 2:
        path, argv = argv[1], argv[2:]
    cmd = argv[0] if argv else "show"
    try:
        if cmd == "show" and len(argv) <= 1:
            print("\n".join(describe(load(path))))
        elif cmd == "path" and len(argv) == 1:
            print(os.path.expanduser(path) if path else default_path())
        elif cmd == "set" and len(argv) == 3:
            p = set_value(argv[1], argv[2], path)
            print(f"{argv[1]} = {_toml_value(parse_value(argv[1], argv[2], 'set'))}  (written to {p})")
        else:
            print("usage: python -m fastcu.settings [--settings FILE] [show | path | set KEY VALUE]", file=sys.stderr)
            return 2
    except SettingsError as e:
        print(f"settings: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

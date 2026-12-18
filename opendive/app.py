"""What OpenDive.app runs: packaging/macos/launcher.c starts the Python inside the bundle on this module.

The same OpenDive as `python -m opendive` in a terminal, with what an app needs on top:

- the models, traces and anything else OpenDive writes go to ~/Library/Application Support/OpenDive
  (the working folder, and $FASTCU_HOME for the weight files), never into the signed bundle;
- its output goes to ~/Library/Logs/OpenDive/opendive.log (Console.app shows it too);
- the first start downloads every model in a "Setting up OpenDive" window with progress
  (opendive/setup_window.py), before the interface starts;
- while a permission it needs is missing, a window says which and opens System Settings at the right
  place (opendive/permissions_window.py); it goes on by itself once they are on;
- if OpenDive cannot start, a dialog says why in one line (Show Log opens the details).

Started from a terminal (`OpenDive.app/Contents/MacOS/OpenDive`), output stays in the terminal and there
are no dialogs; OPENDIVE_NO_DIALOGS=1 turns the dialogs off too.

Flags given to the app are passed on (`open -a OpenDive --args --no-voice`).
"""
from __future__ import annotations

import collections
import io
import os
import sys
import traceback

APP_NAME = "OpenDive"
LOG_MAX_BYTES = 5 * 1024 * 1024


def data_dir(env=None) -> str:
    """Where OpenDive keeps its models and traces: $FASTCU_HOME, else ~/Library/Application Support/OpenDive."""
    env = os.environ if env is None else env
    if env.get("FASTCU_HOME"):
        return os.path.expanduser(env["FASTCU_HOME"])
    return os.path.join(os.path.expanduser("~"), "Library", "Application Support", APP_NAME)


def log_path(env=None) -> str:
    env = os.environ if env is None else env
    if env.get("OPENDIVE_LOG"):
        return os.path.expanduser(env["OPENDIVE_LOG"])
    return os.path.join(os.path.expanduser("~"), "Library", "Logs", APP_NAME, "opendive.log")


class TailLog(io.TextIOBase):
    """A line-buffered log file that also keeps its last lines, for the dialog when OpenDive cannot start."""

    def __init__(self, path: str, keep: int = 40, max_bytes: int = LOG_MAX_BYTES):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if os.path.exists(path) and os.path.getsize(path) > max_bytes:
            os.replace(path, path + ".1")             # one old log is kept
        self.path = path
        self._f = open(path, "a", buffering=1, encoding="utf-8", errors="replace")
        self._tail: collections.deque[str] = collections.deque(maxlen=keep)
        self._partial = ""

    def writable(self) -> bool:
        return True

    def write(self, s: str) -> int:
        self._f.write(s)
        lines = (self._partial + s).split("\n")
        self._partial = lines.pop()
        self._tail.extend(line for line in lines if line.strip())
        return len(s)

    def flush(self) -> None:
        self._f.flush()

    def forget(self) -> None:
        self._tail.clear()

    def tail(self) -> list[str]:
        return list(self._tail) + ([self._partial] if self._partial.strip() else [])


NEEDS_ACCESSIBILITY = "Accessibility permission is missing"


def why_not_started(tail: list[str]) -> str:
    """The dialog text when OpenDive stopped at start: one short line, never the log itself
    (the dialog's Show Log button opens that)."""
    text = "\n".join(tail)
    if "cannot fetch the models" in text or "cannot fetch the slot filler" in text:
        return "Couldn't download the models. Check your connection, or sign in with `hf auth login` in Terminal."
    if "cannot load the models" in text:
        return "Couldn't load the models. Try opening OpenDive again."
    if NEEDS_ACCESSIBILITY in text:
        return ("OpenDive needs Accessibility to click and type for you. If it's already on in System Settings, "
                "turn it off and on again.")
    if "\nvoice: " in "\n" + text:
        return "Couldn't use the microphone. Check that one is connected, then open OpenDive again."
    return "Something went wrong while starting. Try opening it again."


def alert(title: str, text: str, critical: bool = False, buttons: tuple[str, ...] = ("OK",)) -> int:
    """A native dialog (NSAlert); the index of the button pressed (the first is the default),
    -1 when there is no AppKit (not on a Mac)."""
    try:
        import AppKit  # noqa: PLC0415  (PyObjC, macOS only)
    except Exception:  # noqa: BLE001
        return -1
    try:
        app = AppKit.NSApplication.sharedApplication()
        app.activateIgnoringOtherApps_(True)
        a = AppKit.NSAlert.alloc().init()
        a.setMessageText_(title)
        a.setInformativeText_(text)
        a.setAlertStyle_(AppKit.NSAlertStyleCritical if critical else AppKit.NSAlertStyleInformational)
        for b in buttons:
            a.addButtonWithTitle_(b)
        return int(a.runModal()) - AppKit.NSAlertFirstButtonReturn
    except Exception:  # noqa: BLE001
        return -1


def show_log(path: str) -> None:
    import subprocess  # noqa: PLC0415
    subprocess.run(["/usr/bin/open", "-a", "Console", path], check=False)


def permissions_ok(args: list[str]) -> bool:
    """The permissions window while one is missing (opendive/permissions_window.py). False when the
    person quit there; True also when there is no AppKit (OpenDive then says what is missing itself)."""
    from opendive import permissions as P
    try:
        from opendive import permissions_window
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return True
    ok = permissions_window.run(P.needed(args))
    print(f"permissions window: {'all on' if ok else 'quit'}", file=sys.stderr)
    return ok


def first_start(home: str) -> bool:
    """Make sure every model is downloaded, in the setup window when something is missing.
    False when the person quit there. OPENDIVE_SETUP_DEMO=1: the window with simulated progress, then quit."""
    from opendive import setup as S
    items = S.plan(home)
    demo = bool(os.environ.get("OPENDIVE_SETUP_DEMO"))
    if S.is_ready(home, items) and not demo:
        return True
    try:
        from opendive import setup_window
    except Exception:  # noqa: BLE001  (no AppKit: let `opendive` fetch the models itself, as from a terminal)
        traceback.print_exc()
        return True
    ok = setup_window.run(items, home)
    print(f"setup window: {'ready' if ok else 'quit'}", file=sys.stderr)
    return ok and not demo


def prepare(env=None) -> str:
    """Set up the process like the app needs it; returns the data folder (also the working folder)."""
    env = os.environ if env is None else env
    home = data_dir(env)
    os.makedirs(home, exist_ok=True)
    env["FASTCU_HOME"] = home                   # fastcu.live.weights puts the weight files here
    env["OPENDIVE_APP"] = "1"                   # permission messages name OpenDive, not a terminal
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    if "SSL_CERT_FILE" not in env:              # the bundled Python's OpenSSL with an up-to-date CA list
        try:
            import certifi  # noqa: PLC0415
            env["SSL_CERT_FILE"] = certifi.where()
        except Exception:  # noqa: BLE001
            pass
    os.chdir(home)                              # relative model paths (runs/..., live_traces/) resolve here
    return home


def main(argv: list[str] | None = None) -> int:
    args = [a for a in (sys.argv[1:] if argv is None else argv) if not a.startswith("-psn_")]
    if any(a in ("-h", "--help") for a in args):         # prints the help and exits: no windows, no log
        from opendive.__main__ import run
        return int(run(args) or 0)
    home = prepare()
    log = None
    if not sys.stderr or not sys.stderr.isatty():        # started from Finder / the Dock: no terminal
        log = TailLog(log_path())
        sys.stdout = sys.stderr = log
    # dialogs only for a start from Finder / the Dock (a terminal shows the same as text);
    # OPENDIVE_NO_DIALOGS=1 turns them off for scripted checks of a built app
    dialogs = log is not None and not os.environ.get("OPENDIVE_NO_DIALOGS")
    from opendive import __version__
    print(f"OpenDive {__version__} starting, data in {home}", file=sys.stderr)

    if dialogs:
        try:
            if not permissions_ok(args):
                return 0                                  # the person quit in the permissions window
            if not first_start(home):
                return 0                                  # the person quit in the setup window
        except Exception:  # noqa: BLE001  (opendive then fetches the models itself, as from a terminal)
            traceback.print_exc()

    from opendive.__main__ import run
    for attempt in range(3):
        if log:
            log.forget()                                  # the dialog goes by this attempt's lines only
        try:
            code = run(args)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException:  # noqa: BLE001  (the dialog says what went wrong, the log has the traceback)
            traceback.print_exc()
            code = 1
        if not (code and dialogs):
            return int(code or 0)
        tail = log.tail()
        if NEEDS_ACCESSIBILITY in "\n".join(tail) and attempt < 2:
            # turned off again, or the switch did not take: the permissions window, then start again
            if permissions_ok(args):
                continue
            return 0
        break
    if alert("OpenDive couldn't start", why_not_started(tail), critical=True, buttons=("Quit", "Show Log")) == 1:
        show_log(log.path)
    return int(code or 0)


if __name__ == "__main__":
    sys.exit(main())

<h1 align="center">OpenDive</h1>

<p align="center"><b>Talk to your Mac. It acts while you're still talking.</b><br>
Open source, fully local voice control for macOS.</p>

<p align="center"><img src="assets/demo.gif" width="720" alt="Saying 'open spotify and play kind of blue': Spotify opens at the word 'spotify' and Kind of Blue starts playing"></p>

You say what you want and OpenDive does it on your screen. It doesn't wait for you to finish the
sentence: in *"open Spotify and play Kind of Blue"*, Spotify is already opening when you say
"Spotify". Speech and actions run on your Mac, on two small models we trained for this:
**Earlybird** (speech) and **Kinglet** (computer use).

## Things to say

| Say | What happens |
|---|---|
| *open spotify and play kind of blue* | Spotify opens, finds the album and plays it |
| *turn the volume down* · *mute* | done, no window needed |
| *open my browser and go to gmail* | your default browser, straight to Gmail |
| *write a draft to Sam and type running five minutes late* | a Gmail draft to Sam, never sent without you |
| *open notes and type this is a new note* | the text appears as you say it |
| *open the downloads folder and switch to list view* | Finder, in list view |
| *remember that Sam's email is sam@example.com* | saved on your Mac for next time (addresses are easiest typed: ⌃⌥T) |

Anything final, like sending, deleting or running a command in Terminal, asks you first.

## How it works

```
your voice ──► Earlybird ──► Kinglet ──► your Mac
              words as you     what to do,    clicks, keys and app actions
              speak them       and when       through macOS Accessibility
```

- **[Earlybird](https://huggingface.co/sahilmahendrakar/Earlybird-29M)** is a 29M-parameter
  streaming speech recognizer that writes each word as it's being said
  ([paper](https://arxiv.org/abs/2611.14421)).
- **[Kinglet](https://huggingface.co/sahilmahendrakar/Kinglet-2B)** reads the screen and picks the action. It is two post-trained models: a 23M model
  that decides *when* there is enough to act on, and a 2B model that decides *which* action.
  On 356 commands over screens it never trained on, it got 87% right end to end.

Nothing leaves your Mac. For open-ended tasks you can turn on a hand-off to a stronger online
model; it is off by default.

## Get started

**[Download OpenDive](https://github.com/sahilmahendrakar/opendive/releases/latest)** (also at
[tryopendive.com](https://tryopendive.com)). It needs an Apple Silicon Mac with macOS 14 or later;
16 GB of memory is recommended (it uses about 6 GB).

Or run it from source, with Python 3.11 or newer:

```bash
git clone https://github.com/sahilmahendrakar/opendive && cd opendive
uv venv --python 3.12 && uv pip install -r requirements.txt
.venv/bin/python -m opendive
```

To build **OpenDive.app** yourself (its own Python inside, signed and notarized for release),
run `packaging/macos/build.sh`; see [packaging/macos](packaging/macos/README.md).

Earlybird, Kinglet and the base models (about 4 GB) download on first start. macOS will ask for **Microphone**,
**Accessibility** and **Screen Recording** access.

| Key | |
|---|---|
| hold **⌃⌥** | talk while held |
| **⌃⌥ Space** | listen on / off |
| **⌃⌥ T** | type a command instead |
| **Esc Esc** | stop |

## Status

A research preview, tested on an M4 Pro with macOS 26. Works best with Spotify, Finder, Notes,
Calendar, System Settings and the browser. How it was built: [OpenDive](https://sahilmahendrakar.com/writings/opendive).

## License

MIT

## Optional Vercel AI Gateway hand-off

Kinglet and speech recognition run on the Mac. The optional reasoning hand-off can use Vercel AI Gateway
when the local model needs help. For a Gateway-only cloud configuration, add to
`~/.config/fastcu/settings.toml`:

```toml
[privacy]
gateway_only = true

[handoff]
mode = "online"
model = "moonshotai/kimi-k3.1-pro"
```

In **Settings → Accounts → Vercel AI Gateway**, choose **Add Key**. OpenDive saves it in macOS
Keychain and tests the model with a short prompt that contains no screen or speech data. You can
also set `AI_GATEWAY_API_KEY` in the environment or in `~/.config/fastcu/.env.local`. With this profile, Kinglet stays the action model, other cloud providers cannot be used
for reasoning, and OpenDive asks before a Gateway hand-off. Approved hand-offs can send the command and
screenshots through Vercel to the selected model. Speech recognition and microphone audio stay local.
With no Gateway key, hand-offs stay local. In this profile, Show Me does not send hand-offs. Downloads of model weights and actions you request in other
apps, such as opening a website or sending a message, can still use the network.

For the AI SDK sample, create a Git-ignored `.env.local` in the checkout root with the same environment
variable or link it to the config file above. With Node.js 24, run:

```sh
npm ci --prefix examples/ai-gateway
npm start --prefix examples/ai-gateway
```

The sample uses Gemini 2.5 Flash Lite. For a Token Pass key without Gemini access, run
`AI_GATEWAY_MODEL=moonshotai/kimi-k3.1-pro npm start --prefix examples/ai-gateway`.

## Spoken shortcuts

Open **Settings → Shortcuts → Spoken shortcuts → Edit File**, or edit
`~/.config/fastcu/spoken-shortcuts.toml` directly. Restart OpenDive after saving:

```toml
[shortcuts]
"shiv on" = "Siobhan"
"my sign off" = "Thanks, Jay"
```

Use the words the recognizer actually hears on the left and the exact replacement on the right.
The longest complete match wins. A partial match waits for the rest of the phrase or for you to finish
speaking. The file is local and applies only to speech. As with other speech text, a replacement can be
included in a command you explicitly hand off to the cloud.

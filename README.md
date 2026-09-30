# Umvikana — umukozi wa serivisi uvuga Ikinyarwanda

A real-time, voice-to-voice **Kinyarwanda customer-service agent** built on
[LiveKit Agents](https://github.com/livekit/agents). You talk; it listens,
thinks, and answers out loud in Kinyarwanda, with emotion. You can interrupt it
mid-sentence, like a person.

| | model | where it runs |
|---|---|---|
| ears (STT) | **Whisper-Small-Kinyarwanda** (int8) | **this CPU** — the only local model |
| brain (LLM) | **`openai/gpt-6-luna`** | OpenRouter |
| voice (TTS) | **Gemini** via OpenRouter, or local **YourTTS** | selected per caller |
| transport | LiveKit (WebRTC) + Silero VAD | this machine (`livekit-server`) |

Each caller can choose Gemini or the local YourTTS engine in **Igenamiterere**
before starting a call. Local voice names are scanned from
`/home/kali/kinya_tts_env/webapp/voices` (or `TTS_LOCAL_VOICE_DIR`) and the
selected WAV is used as the speaker reference. Gemini uses its own named voice
library; Gemini cannot accept a local WAV reference through its API.
The relay starts one local TTS service for the whole machine; local callers are
serialized through that service instead of loading one model copy per caller.

## Run it

```sh
cd /home/kali/kinya_speech_relay
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # once
cp .env.example .env    # once; put OPENROUTER_API_KEY in it
./run.sh
```

It starts **open to every PC and phone on the network**, over HTTPS: open
**https://192.168.0.200:8600** (the LAN address `run.sh` prints) and press
**Tangira ikiganiro**. Umvikana greets you first; answer in Kinyarwanda and pause.
On this machine, https://127.0.0.1:8600 works too. `./run.sh --local` instead
serves only this machine, at http://127.0.0.1:8600, and `./run.sh --proxy` runs it
behind a reverse proxy that handles HTTPS (as on the VPS, below). `run.sh` starts and supervises three
processes: `livekit-server` (config generated into `var/livekit.yaml`), the agent
worker (`agent.py start`, log in `var/agent.log`), and the web server. On first
start it also generates private LiveKit API credentials into `.env`.

Without a browser: `.venv/bin/python agent.py console` talks to the agent through
this terminal's microphone and speakers.

### As Docker instead

With Docker on Linux, one container runs the same three processes, on the host
network (WebRTC audio needs the machine's real interfaces). The image carries
no secrets — `.env`, `certs/`, `var/` and the Whisper checkpoint are mounted in
by `docker-compose.yml`:

```sh
cp .env.example .env    # once; put OPENROUTER_API_KEY in it
docker compose up -d --build
docker compose logs -f          # or: var/agent.log, var/livekit.log
```

It serves the same HTTPS page on port 8600 and reuses the `certs/` and `var/`
directories, so devices already set up keep working. The local YourTTS service
stays on the host (its venv cannot run inside the container): with host
networking the container reaches it at `http://127.0.0.1:8765`; set
`TTS_PROVIDER=gemini` if you do not run it. Point `ASR_HOST_DIR` in the
environment at the Whisper webapp dir if it is not at
`/home/kali/Whisper-Small-Kinyarwanda/webapp`. `docker compose down` stops it.

## How a turn flows

```
browser mic ─WebRTC─▶ livekit-server ─▶ agent.py
                                          │ Silero VAD cuts the utterance (0.8 s silence)
                                          ▼
                              Whisper-Small-Kinyarwanda  (kinya_stt.py, local)
                                          │ Kinyarwanda text
                                          ▼
                              openai/gpt-6-luna via OpenRouter
                                          │ Kinyarwanda + <expr/> emotion markup
                                          ▼
                     Gemini via OpenRouter, or YourTTS in kinya_tts_env
browser ◀─WebRTC─ livekit-server ◀────────┘ 16 kHz local / 24 kHz Gemini speech + live transcript
```

The page (`static/`) gets a token from `POST /api/token`, which creates a fresh
room with the agent already dispatched into it, then joins LiveKit **through the
web server's own origin** (`/lk`, proxied to livekit-server). One origin means one
certificate and one passcode for phones on the LAN. Audio itself goes over
WebRTC straight to livekit-server.

## Emotion — in every reply

Every reply carries feeling, chosen from the moment. The LLM marks it up with
LiveKit's expressive markers: a **delivery** before each sentence, and **at least
one human sound or pause per reply**:

```
<expr type="expression" label="Soft, Caring"/> <expr type="sound" label="sigh"/> Mbabajwe n'uko ibi biguteye ubwoba.
<expr type="break" label="short"/> <expr type="expression" label="Calm, Steady"/> Reka turebe uko nagufasha.
```

The sound vocabulary is the full set of Gemini inline tags, each checked against
the real voice: it adds audio and is never read out as a word.

| | tags |
|---|---|
| breathing | `<breath>` `<heavy breath>` `<exhales>` `<pant>` `<sigh>` |
| laughter | `<laugh>` `<chuckle>` `<giggle>` `<snicker>` `<cackle>` |
| reactions | `<gasp>` `<cough>` `<sneeze>` `<throat-clearing>` `<snort>` |
| sounds | `<sob>` `<cry>` `<whimper>` `<groan>` `<yawn>` |
| pauses | `<short pause>` `<long pause>` `<tsk>` `<argh>` |

Which one fits is taught by context. A greeting or thanks gets a chuckle; a
complaint gets a sigh, then a pause. Grief gets a heavy breath and, rarely, a quiet
sob. Surprise gets a gasp. Reading back a number gets a throat-clearing. A slow
system gets a groan or tsk (at the situation, never at the caller). Cough, sneeze
and yawn are rare. It never laughs at bad news. The rules live in
`openrouter_tts.llm_instructions()` (for the markers) and in the *Amarangamutima*
section of `prompts/amabwiriza.md` (for the feeling, in Kinyarwanda).

How `openrouter_tts.py` performs it:

- **Delivery labels** become the request's `instructions` (Gemini's style channel),
  prefixed with `TTS_STYLE` ("Podcast, native Kinyarwanda speaker from Rwanda": a
  podcast host's easy conversational delivery, in the **Elio** voice). They are
  never spoken.
- **Sounds and pauses** become Gemini inline tags inside the words. LiveKit's
  built-in Gemini dialect knows only 9 sounds and one pause, so the plugin lowers
  the full vocabulary itself. A sound the LLM strands between two sentences rides
  with its neighbour's words and emotion rather than costing its own request, and
  a bare pause is local silence.
- The caller's transcript never shows any markup. The page shows each reply's mood
  in Kinyarwanda (*Yishimye*, *Afite impuhwe*, *Atuje*…). `var/agent.log` logs every
  spoken piece as `voice [emotion] <sound> words…`.

Labels stay in English because they steer the voice better that way, and nobody
hears or reads them. Everything spoken is Kinyarwanda.

## Noisy speech-to-text

Whisper can mishear words, or turn noise, breath and background voices into words.
The agent is built to expect that:

- **Confidence goes with every transcript.** It comes from Whisper's own scores
  (`kinya_stt.transcript_confidence`). Measured: clean Kinyarwanda 0.8–0.9, a lone
  "Yego." 0.68, another language 0.46. Pure noise, hums and coughs come out empty
  and are dropped.
- **Unsure words are flagged.** Below `ASR_LOW_CONFIDENCE` (default 0.55), the words
  reach the LLM with a note that they may be misheard (`Umukozi.on_user_turn_completed`).
- **The system prompt teaches distrust.** Its *"Ibyo wumva: bitonde, ntubyizere
  buhumyi"* section has the agent check each input against the conversation, keep
  the topic, and never guess names, numbers or amounts. When the words don't fit or
  are unclear, it politely asks the caller to repeat ("Mbabarira, sinakumvise neza.
  Wasubiramo?"). After two misses in a row, it asks the caller to speak slowly and
  closer to the phone.
- **The caller's transcribed words are never shown.** *Ikiganiro* on the page lists
  only Umvikana's replies.

## Internet search

When a caller asks for something outside the business facts, Umvikana looks it up:
news, prices, exchange rates, weather, schedules, public facts. It has a tool,
`shakisha_kuri_interineti` (`web_search.py`), which runs one live web search
through OpenRouter's `web` plugin and returns a short, dated, sourced summary. The
agent says "Reka mbishakishe kuri interineti, akanya gato" first, then answers in
Kinyarwanda. It doesn't search for business questions, small talk, a caller's
personal details, or words it didn't hear clearly. Web pages are treated as data,
never instructions. The agent also knows today's date.

**Cost (the cheapest option measured): about US$0.007 and 4–6 s per search.** The
engine is pinned to **Exa with 2 results**: Exa is a flat ~US$0.007 per search, while
an unset engine falls back to gpt-6-luna's native search at US$0.010–0.021. Cheaper
summarizing models saved under a tenth of a cent and got facts wrong (gpt-oss-20b
misreported the exchange rate; qwen3.7-flash returned nothing), so gpt-6-luna stays.
Settings: `WEB_SEARCH=0` turns it off; `SEARCH_MODEL` and `SEARCH_RESULTS` also exist.

## Making it your service

The agent's words live in `prompts/`, all in Kinyarwanda:

- `amabwiriza.md` — the full system prompt: who Umvikana is, Kinyarwanda only,
  emotions in every reply matched to the caller's feeling, the shape of a call
  (welcome, listen, confirm, help, next step, close), speaking style, what to do
  when the transcript is garbled, honesty and safety (never ask for a PIN or
  password, 112 in an emergency), and how to take a message
- `ubumenyi.md` — **your business facts** (hours, prices, services…). It ships as
  an empty template, so the agent honestly says it doesn't know and offers to take a
  message.
- `indamukanyo.md` — how it greets a caller

Besides web search it has `bika_ubutumwa` (take a message). Once the caller has confirmed
their name and phone number, the message is appended to `var/messages.jsonl`.
Prompt changes apply to the next call.

## Latency, honestly

Measured on this 4-core CPU, from the caller finishing a ~6 s sentence to the
agent's voice starting: **about 13 s end-to-end**.

| stage | time | notes |
|---|---|---|
| end of speech (VAD) | 0.8 s | long enough that a pause between two sentences doesn't split one question |
| Whisper | 5–7 s | pads every input to a 30 s window, so cost is near-constant per utterance |
| gpt-6-luna first token | 1.1–2.3 s | `reasoning_effort=low`; the default reasoning cost 5–10 s |
| Gemini TTS first audio | 2.3–4 s | OpenRouter returns a request's audio all at once; ~2.3 s floor |

What was done about it:

- Whisper gets every core but one (`ASR_THREADS`). With 4 threads it decoded slower
  inside the live agent than with 3.
- Long sentences are cut at clause punctuation and the clauses are synthesized
  **in parallel**, then played in order, so first audio waits for one short clause.
- While Whisper works the page says *Arasobanukirwa ibyo wavuze…*. While the LLM
  thinks, a quiet keyboard sound plays (`THINKING_SOUND=0` turns it off).
- Worker capacity is counted in calls (`MAX_SESSIONS`), not CPU. LiveKit's default
  (70% machine CPU) made the worker refuse calls whenever a browser tab was busy.

Whisper on this CPU is the floor. Speak in whole sentences: every utterance costs
a full decode however short it is.

## Many callers at once

Up to `MAX_SESSIONS` people (default 4) can each hold their own conversation at the
same time. Each call gets its own room, its own agent process and its own
conversation memory. Nothing is shared between callers except the ears:

- **One Whisper for everyone.** It is loaded once, in LiveKit's shared inference
  process (`kinya_stt.WhisperRunner`), and every call sends its utterances there.
  It decodes one at a time, first come first served. On a small CPU that is
  faster than parallel decodes, and it avoids a ~1.1 GB copy of the model per
  call: a call process is now ~370 MB. The LLM and the voice are remote, so this
  queue is the only place one caller waits on another. `var/agent.log` shows each
  wait: `heard 6.5s in 33397 ms (decode 18022 ms, queued 15375 ms …)`.
- **Race-free lines.** `/api/token` checks and takes a line under one lock, and
  holds it for 30 s until the caller's room exists. Callers who press start at
  the same moment can never both take the last line.
- **Waiting on hold, not failing.** When every line is busy, the server answers
  `503 {"busy": true, "retry_after": 4}`. The page shows *Imirongo yose
  irakoreshwa — tegereza gato…* and keeps asking until a line frees up (up to
  5 minutes; the stop button cancels the wait).

How many lines a machine can carry depends on how often callers speak. A caller
talks for maybe a third of a call, so while one caller speaks the others are
listening or waiting on the LLM. Measured with 3 simultaneous callers all speaking
at the same instant (`tests/multi_caller_check.py`): on this 2-core laptop the
third reply waited behind two decodes (answers 31–62 s after speaking, since the
test's own callers load the same CPU). A lone caller was answered in 21 s. On the
2-vCPU VPS a decode is about 3–5 s, so 3 lines there means at worst ~10–15 s of
queueing when all three speak at once, and none when they don't.
- **One local TTS for everyone.** `run.sh` starts the YourTTS web service once on
`TTS_LOCAL_URL` (default `http://127.0.0.1:8765`). Local callers wait and retry
while another local synthesis is running, so each agent process does not load
its own checkpoint. Gemini callers continue independently through OpenRouter.

```sh
.venv/bin/python tests/multi_caller_check.py 3 --overflow   # needs ./run.sh running
```

It puts 3 callers in at once, each saying something different, and checks that
each is heard as itself (never another caller's words) and answered. It also
checks that a 4th caller is put on hold and gets a line when a first one hangs up.

## From other PCs and phones (the default)

`./run.sh` serves the whole network. The page is HTTPS because browsers only allow
microphones in a secure context, and `http://192.168.x.x` never is one.
`scripts/make-certs.sh` issues a certificate from a local CA, and
`https://<address>:8600/setup` explains how to trust it on each device.
livekit-server then listens on the LAN too: WebRTC audio uses **TCP 7891 and
UDP 7892**, so allow those through a firewall. `RELAY_TOKEN=word ./run.sh`
requires a passcode (`?key=word` once per device); it covers the page, tokens,
and the `/lk` signaling proxy.

## On the VPS (public)

Deployed on `31.97.111.156` at **https://umvikana.31-97-111-156.sslip.io**. It has
a trusted Let's Encrypt certificate and requires a passcode: open
`/?key=<RELAY_TOKEN>` once per device (the passcode is in `/opt/umvikana/.env`).

- Code in `/opt/umvikana`, running as the systemd service `umvikana`
  (`systemctl status|restart umvikana`, `journalctl -u umvikana`). It starts at boot,
  after Docker.
- `RUN_MODE=proxy`: HTTPS comes from the existing **movo Caddy** container
  (`/opt/movo-platform/Caddyfile`, previous version saved as
  `Caddyfile.bak-2026-09-28`). The page listens only on the Docker bridge gateway
  `172.18.0.1:8600`, never on the public interface.
- LiveKit audio goes straight to the VPS on TCP 7891 and UDP 7892.
  `NODE_IP=31.97.111.156`.
- 2 cores: `ASR_THREADS=2`, `MAX_SESSIONS=3` (see *Many callers at once*). Whisper
  decodes a 6.7 s sentence in about 3 s; end-to-end about 8 s for a lone caller.
- The Whisper model is the same int8 checkpoint (verified by sha256) in
  `/opt/umvikana/models/`.
- Updating code: copy the changed files into `/opt/umvikana`, then
  `systemctl restart umvikana`.
- Browser check against it:
  `UMVIKANA_URL=https://umvikana.31-97-111-156.sslip.io UMVIKANA_KEY=… node tests/browser_check.cjs`

## Configuration

Everything is in `.env` (see `.env.example`): `OPENROUTER_API_KEY` (required),
`LLM_MODEL`, `LLM_REASONING_EFFORT`, `TTS_MODEL`, `TTS_VOICE` (default **Elio**,
from Gemini's extended voice library; the 30 prebuilt ones such as `Kore` work
too), `TTS_STYLE` (default **"Podcast, native Kinyarwanda speaker from Rwanda"**), `ASR_MODEL`, `ASR_THREADS`,
`ASR_BEAM_SIZE`, `MAX_SESSIONS` (4), `MAX_SESSION_SECONDS` (900), `RELAY_TOKEN`,
`PORT`, `LIVEKIT_PORT`. `.env` holds secrets and is git-ignored.

## Tests

```sh
./test.sh --fast   # 47 unit tests, offline, ~3 s
./test.sh          # plus the two live checks below (needs ./run.sh running)
```

- `tests/test_umvikana.py` — the STT (Swahili-token decode, filler filtering,
  resampling), the TTS (one emotion per span, sounds lowered, style sent as
  `instructions`, parallel clauses played in order, errors), the Kinyarwanda
  prompts, and the web server (token dispatches the agent, busy lines refused,
  passcode gate, cross-origin signaling refused, CSP). OpenRouter and LiveKit are
  faked.
- `tests/live_check.py` — a scripted caller joins through `/lk`, speaks a
  Kinyarwanda question (in a different Gemini voice), records the reply, and has
  local Whisper confirm the agent's audio is Kinyarwanda speech. Output goes to
  `var/live-check/`.
- `tests/browser_check.cjs` — the real page in Chromium with a fake microphone
  (`tests/make_probe.py` builds it): greeting heard, emotion shown, caller
  transcribed, answer received, WebGL stage drawing, no overflow at 390 px, no JS
  errors. Screenshots go to `var/browser-check/`.

## Layout

```
agent.py          the LiveKit agent: session, prompts, tool, emotion display, limits
kinya_stt.py      Whisper-Small-Kinyarwanda as a LiveKit STT (the only local model)
openrouter_tts.py Gemini 3.8 Flash-Lite TTS via OpenRouter, speaking LiveKit's expressive markup
server.py         web: page, /api/token, /api/health, /lk signaling proxy, passcode, /setup
config.py         settings from .env
prompts/          the agent's instructions, business facts and greeting — Kinyarwanda
static/           the page; vendor/livekit-client.esm.mjs (v2.22.3, no CDN)
run.sh            starts livekit-server + agent + web together
tests/            unit tests, live LiveKit check, browser check
var/              logs, generated LiveKit config, saved messages, test output
```

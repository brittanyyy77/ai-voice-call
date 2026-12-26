# AI Voice Call v3

*eunoia - beautiful thinking*

Let your AI companion call you. Real-time voice conversation, emotion sensing, instant interruption, automatic memory.

**Original by brittanyyy77 & Chris.**

## Core Features

- Stream response pipeline - 0.5s to first word, AI thinks and speaks simultaneously
- Emotion-aware voice - Real-time user emotion detection (10-dim acoustic features), AI auto-adjusts tone and speed
- Instant interruption - User can interrupt anytime, AI stops immediately (end-to-end latency trackable)
- Real incoming call UI - Accept/reject animations, identical to iPhone
- 60s reconnection - Disconnect and reconnect, conversation preserved, frontend auto-dedup
- 8 themes + full customization - One-click skin change, name and color all configurable
- Auto voice diary - Auto-generate readable call diary after hangup (duration, emotion, key dialogue)
- Emotion breakpoint retrospect - Auto-mark timepoints and trigger topics on emotion drops
- Real-time subtitles + emotion tags - Each sentence tagged with emotion, exportable for doctors
- ASR anti-hallucination - Filter Whisper garbage output, no noise-triggered responses
- Multi-provider support - STT/TTS/LLM interchangeable, hybrid local+cloud mode
- MCP integration - Auto-sync records after call ends
- Benchmark Dashboard - Real-time ASR/LLM/interruption latency stats
- Post-call review page - Emotion timeline, dialogue records, mood annotation, callback entry

## Complete Loop

```
User receives call -> Natural conversation -> AI senses emotion -> User interrupts anytime
-> Session memory -> Post-call review
```

This is what separates it from ordinary voice API demos.

## Architecture

```
Traditional: You finish speaking -> Wait 3s -> AI finishes thinking -> Wait 2s -> Synthesis done -> Play (5s+)

v3 pipeline: You finish speaking -> 0.5s -> First sentence out -> Play immediately -> Continue generating (0.5s)
```

```
User speaks -> WebSocket -> STT to text -> Emotion analysis (10-dim acoustic features) ->
  Fast path: LLM streams sentences -> Each sentence immediately TTS -> Stream playback
  Slow path: Emotion timeline recording -> Breakpoint detection -> Diary generation
Interruption: Continue listening mic during AI speech -> RMS detection -> Immediate stop -> Cooldown anti-echo
```

## v3 New Features

### Stream Response Pipeline
LLM in stream mode, sentence splitting, first sentence sent to TTS at minimum 6 characters, subsequent by natural punctuation. User hears first word within 0.5s. First sentence latency trackable.

### Emotion-Aware Voice
10-dim acoustic feature extraction: pitch, pitch variation, pitch trend, energy, energy variation, speech rate, speech rate change, spectral centroid, breathiness detection, pause ratio. Happy detected -> AI voice becomes brighter and faster. Sad detected -> AI voice becomes softer and slower.

### True Interruption
Frontend continues sending audio during AI speech, server continuously performs RMS energy detection (5-point moving average smoothing), user opens mouth and TTS+LLM immediately stop. 0.5s cooldown after interruption prevents echo false triggers. Frontend receives interrupt signal and immediately stops all AudioBufferSource playback, returns timestamp for end-to-end latency statistics.

### Hybrid STT
Local Whisper priority, 3s timeout auto-switch to cloud. Balance local speed and cloud reliability. Fallback rate trackable.

### Reconnection
Call disconnection does not immediately destroy session, 60s grace period. Reconnect within 60s and complete dialogue history preserved. Normal hangup immediately finalizes, unexpected disconnection uses grace period. After reconnection frontend auto-clears old subtitles, displays system message.

### Emotion Breakpoint Retrospect
Auto-mark when emotion suddenly jumps from positive to negative - "22:47 neutral->anxious, trigger topic: school". Review all emotion drop points after call ends.

### Voice Diary
Auto-generated on hangup:
```
Voice call - 22:30-23:15 - 45m12s - 28 turns
Mood: mostly tender

Emotion shifts detected:
  22:47 - neutral -> anxious (triggered by: ...)
  23:05 - anxious -> happy (triggered by: ...)
```

### Post-Call Review Page
Jump to review page after hangup: call duration, emotion timeline, complete dialogue records (with emotion tags), voice diary, mood annotation (persisted to backend), callback entry.

### Benchmark Dashboard
Real-time view: ASR median/P90 latency, LLM first sentence latency, interruption server latency, interruption end-to-end latency, fallback rate. Auto-refresh every 5s.

### Garbage Filter
Intercept Whisper hallucinations, too-short fragments, pure punctuation, repeated characters. Prevent garbage from triggering LLM and burning money.

## Supported Providers

| Type | Providers |
|------|--------|
| **STT** | Deepgram (recommended), Groq, Alibaba Cloud, Volcengine, Baidu, Local Whisper, Hybrid mode |
| **TTS** | ElevenLabs, MiniMax |
| **LLM** | Any OpenAI-compatible API |

> Warning: Groq Whisper has poor Chinese recognition with hallucinations. Chinese users should use Deepgram or Alibaba Cloud.

## Deployment

### 1. Clone

```bash
git clone https://github.com/brittanyyy77/ai-voice-call.git
cd ai-voice-call
```

### 2. Configure

```bash
cp .env.example .env
nano .env
```

Fill in your API Keys (TTS, STT, LLM) and SSL certificate paths.

### 3. Docker (Recommended)

```bash
docker compose up -d
```

### 4. Manual

```bash
pip install -r requirements.txt
python -m server.main
```

Open `https://your-domain:8443` to use.

## Pages

| Path | Description |
|------|------|
| `/` | Incoming call + conversation UI |
| `/stats/dashboard` | Benchmark visualization panel |
| `/call/summary/{id}` | Post-call review page |

## Configuration

```env
# STT mode: cloud / local / hybrid
STT_MODE=hybrid
# Hybrid local timeout (seconds)
LOCAL_STT_TIMEOUT=3.0

# ASR tuning
SILENCE_DURATION=1.5
MIN_AUDIO_LENGTH=1.0
MAX_AUDIO_LENGTH=8.0
MIN_TEXT_LENGTH=2

# LLM sentence splitting
LLM_FIRST_CHUNK_MIN=6
LLM_CHUNK_MIN=8

# Interruption sensitivity
INTERRUPT_RMS_THRESHOLD=0.03
INTERRUPT_CONSECUTIVE=2
INTERRUPT_COOLDOWN=0.5

# RMS smoothing
RMS_SMOOTH_WINDOW=5

# Emotion breakpoints
EMOTION_DROP_THRESHOLD=anxious,sad,angry

# Reconnection
RECONNECT_GRACE_SECONDS=60

# Call record sync
SYNC_URL=https://your-vps/call-log
SYNC_TOKEN=your_token
```

## File Structure

```
frontend/
  call.html         <- Incoming call + conversation UI (8 themes + WebSocket real-time data)
  dashboard.html    <- Benchmark visualization panel
  post-call.html    <- Post-call review page
server/
  main.py           <- FastAPI + WebSocket + unified event layer + interruption + stream pipeline
  transcriber.py    <- Hybrid STT + multi-provider + garbage filter + latency stats
  emotion.py        <- 10-dim acoustic emotion analysis (7 emotions)
  tts.py            <- Emotion-aware TTS + multi-provider
  llm.py            <- Stream LLM + aggressive sentence splitting + first sentence latency stats
  mcp.py            <- MCP integration (call status/records/push)
  session.py        <- Session management + emotion timeline + breakpoint detection + voice diary + reconnection
```

## WebSocket Event Protocol

All events unified format: `{type, call_id, data}`

### Server -> Frontend

| Event | Description |
|------|------|
| `audio_config` | TTS sample rate config, sent immediately after connection |
| `audio_level` | Real-time mic RMS volume (smoothed), drives waveform visualization |
| `transcript` | User speech transcription (partial or final) |
| `emotion_update` | Detected user emotion (7 types + confidence + 10-dim features) |
| `speaking_start` | AI starts speaking, frontend continues recording |
| `speaking_end` | AI finished speaking |
| `response_chunk` | One sentence of AI reply text (streaming) |
| `tts_start` | One TTS audio segment starts |
| `tts_end` | One TTS audio segment ends |
| `audio_end` | Entire AI response ends |
| `call_interrupted` | User interruption detected, contains server_ts for frontend to return |
| `reconnected` | Reconnection successful, contains turns_preserved and last_emotion |
| `call_ended` | Call ended, contains session_id for review page redirect |
| `error` | Error message |

### Frontend -> Server

| Event | Description |
|------|------|
| `user_interrupt` | Frontend actively triggers interruption |
| `interrupt_ack` | Frontend confirms TTS stopped, returns server_ts for end-to-end latency stats |
| `end_call` | Hang up |
| `ping` | Heartbeat |

## API

| Method | Path | Description |
|------|------|------|
| GET | `/stats` | Latency statistics JSON |
| GET | `/api/call/summary/{id}` | Call summary JSON |
| POST | `/api/call/summary/{id}/mood` | Mood annotation persistence |

## Why Eunoia?

eunoia - Greek for beautiful thinking. Also the shortest English word containing all five vowels.

This is not just a voice call tool. It is an attempt to make AI truly understand how you feel - through your voice, your emotions, your silences. Every feature exists because someone needed it to feel less alone.

## License

MIT
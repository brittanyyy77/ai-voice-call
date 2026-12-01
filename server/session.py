import json
import logging
import os
import time
import httpx
from server.transcriber import Transcriber
from server.emotion import EmotionAnalyzer
from server.tts import TTSEngine
from server.llm import LLMClient

logger = logging.getLogger(__name__)

SYNC_URL = os.getenv("SYNC_URL", "")
SYNC_TOKEN = os.getenv("SYNC_TOKEN", "")
RECONNECT_GRACE = int(os.getenv("RECONNECT_GRACE_SECONDS", "60"))


class Session:
    def __init__(self, session_id: str):
        self.session_id = session_id
        self.transcriber = Transcriber()
        self.emotion_analyzer = EmotionAnalyzer()
        self.tts_engine = TTSEngine()
        self.llm_client = LLMClient()
        self.history = []
        self.transcripts = []
        self.websocket = None
        self.started_at = time.time()
        self.ended_at = None
        self.is_active = True
        self.disconnected_at = None  # for reconnect grace period

    def add_transcript(self, text: str, emotion: dict):
        self.transcripts.append({"role": "user", "text": text, "emotion": emotion, "timestamp": time.time()})
        self.history.append({"role": "user", "content": text})

    def add_response(self, text: str):
        self.transcripts.append({"role": "assistant", "text": text, "timestamp": time.time()})
        self.history.append({"role": "assistant", "content": text})

    def get_history(self) -> list:
        return self.history[-20:]

    def get_latest_transcript(self) -> dict | None:
        return self.transcripts[-1] if self.transcripts else None

    def get_full_transcript(self) -> list:
        return self.transcripts

    def get_call_summary(self) -> dict:
        duration = (self.ended_at or time.time()) - self.started_at
        emotions = [t.get("emotion", {}).get("emotion", "neutral") for t in self.transcripts if t["role"] == "user"]
        lines = []
        for t in self.transcripts:
            role = "You" if t["role"] == "user" else "Him"
            lines.append(f"{role}: {t['text']}")
        readable = "\n".join(lines)
        dominant = max(set(emotions), key=emotions.count) if emotions else "neutral"
        return {
            "session_id": self.session_id,
            "duration_seconds": round(duration),
            "total_turns": len(self.history),
            "dominant_emotion": dominant,
            "transcript": self.transcripts,
            "readable_summary": readable,
            "summary_text": f"Voice call {round(duration)}s, {len(self.history)} turns, mood: {dominant}",
        }

    def mark_disconnected(self):
        """Mark session as temporarily disconnected (grace period starts)."""
        self.disconnected_at = time.time()
        self.websocket = None
        logger.info(f"Session {self.session_id} disconnected, grace period {RECONNECT_GRACE}s")

    def is_reconnectable(self) -> bool:
        """Check if session is within grace period for reconnection."""
        if self.disconnected_at is None:
            return False
        elapsed = time.time() - self.disconnected_at
        return elapsed < RECONNECT_GRACE

    def reconnect(self, websocket):
        """Reconnect to an existing session within grace period."""
        self.websocket = websocket
        self.disconnected_at = None
        logger.info(f"Session {self.session_id} reconnected, {len(self.history)} turns preserved")


class SessionManager:
    def __init__(self):
        self.sessions: dict[str, Session] = {}
        self.completed_sessions: dict[str, dict] = {}
        self.grace_sessions: dict[str, Session] = {}  # disconnected but reconnectable

    async def initialize(self):
        logger.info("Session manager initialized")
        if SYNC_URL:
            logger.info(f"Post-call sync enabled: {SYNC_URL}")
        logger.info(f"Reconnect grace period: {RECONNECT_GRACE}s")

    async def cleanup(self):
        self.sessions.clear()
        self.completed_sessions.clear()
        self.grace_sessions.clear()

    def get_or_create(self, session_id: str) -> Session:
        # Check if reconnecting to a grace period session
        if session_id in self.grace_sessions:
            session = self.grace_sessions[session_id]
            if session.is_reconnectable():
                del self.grace_sessions[session_id]
                self.sessions[session_id] = session
                logger.info(f"Restored grace session {session_id}")
                return session
            else:
                # Grace period expired, clean up
                del self.grace_sessions[session_id]

        if session_id not in self.sessions:
            self.sessions[session_id] = Session(session_id)
        return self.sessions[session_id]

    async def disconnect_session(self, session_id: str):
        """Move session to grace period instead of immediately finalizing."""
        session = self.sessions.pop(session_id, None)
        if session and session.history:
            session.mark_disconnected()
            self.grace_sessions[session_id] = session
            # Schedule cleanup after grace period
            import asyncio
            asyncio.create_task(self._grace_timeout(session_id))
        elif session:
            # Empty session, just discard
            pass

    async def _grace_timeout(self, session_id: str):
        """After grace period, finalize if not reconnected."""
        import asyncio
        await asyncio.sleep(RECONNECT_GRACE + 1)
        if session_id in self.grace_sessions:
            session = self.grace_sessions.pop(session_id)
            session.ended_at = time.time()
            session.is_active = False
            summary = session.get_call_summary()
            self.completed_sessions[session_id] = summary
            logger.info(f"Grace period expired for {session_id}, finalized")
            if SYNC_URL and summary["total_turns"] > 0:
                await self._sync_to_vps(summary)
            if len(self.completed_sessions) > 10:
                oldest = next(iter(self.completed_sessions))
                del self.completed_sessions[oldest]

    async def finalize_session(self, session_id: str):
        """Called on clean disconnect (user ended call). Skip grace period."""
        session = self.sessions.pop(session_id, None)
        # Also check grace sessions
        if not session:
            session = self.grace_sessions.pop(session_id, None)
        if session:
            session.ended_at = time.time()
            session.is_active = False
            summary = session.get_call_summary()
            self.completed_sessions[session_id] = summary
            logger.info(
                f"Call {session_id} ended: {summary['duration_seconds']}s, "
                f"{summary['total_turns']} turns, mood: {summary['dominant_emotion']}"
            )
            if SYNC_URL and summary["total_turns"] > 0:
                await self._sync_to_vps(summary)
            if len(self.completed_sessions) > 10:
                oldest = next(iter(self.completed_sessions))
                del self.completed_sessions[oldest]

    async def _sync_to_vps(self, summary: dict):
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.post(
                    SYNC_URL,
                    headers={"Authorization": f"Bearer {SYNC_TOKEN}", "Content-Type": "application/json"},
                    json=summary,
                )
                if resp.status_code == 200:
                    logger.info(f"Call {summary['session_id']} synced to VPS")
                else:
                    logger.warning(f"VPS sync failed: {resp.status_code}")
        except Exception as e:
            logger.error(f"VPS sync error: {e}")

    def end_session(self, session_id: str):
        self.sessions.pop(session_id, None)

    def get_session(self, session_id: str) -> Session | None:
        return self.sessions.get(session_id)

    def list_sessions(self) -> list[str]:
        return list(self.sessions.keys())

    def get_completed_session(self, session_id: str) -> dict | None:
        return self.completed_sessions.get(session_id)

    def list_completed_sessions(self) -> list[str]:
        return list(self.completed_sessions.keys())

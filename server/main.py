import os
import json
import asyncio
import logging
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from dotenv import load_dotenv

from server.transcriber import Transcriber
from server.emotion import EmotionAnalyzer
from server.tts import TTSEngine
from server.llm import LLMClient
from server.mcp import setup_mcp_routes
from server.session import SessionManager

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

session_manager = SessionManager()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting ai-voice-call server...")
    await session_manager.initialize()
    yield
    logger.info("Shutting down...")
    await session_manager.cleanup()


app = FastAPI(title="ai-voice-call", lifespan=lifespan)

app.mount("/static", StaticFiles(directory="frontend"), name="static")

if os.getenv("MCP_ENABLED", "true").lower() == "true":
    setup_mcp_routes(app, session_manager)


@app.get("/")
async def index():
    return FileResponse("frontend/index.html")


@app.websocket("/ws/call/{session_id}")
async def voice_call(websocket: WebSocket, session_id: str):
    """Streaming pipeline voice call with echo prevention.
    
    Echo problem: TTS audio plays through speaker -> mic picks it up ->
    ASR transcribes AI's own words -> LLM responds to itself -> infinite loop.
    
    Fix: Send mute_mic/unmute_mic signals to frontend during TTS playback.
    Frontend must stop sending audio chunks while muted.
    Server also discards any audio received during TTS playback as a safety net.
    """
    await websocket.accept()
    logger.info(f"Voice call connected: {session_id}")

    session = session_manager.get_or_create(session_id)
    transcriber = session.transcriber
    emotion_analyzer = session.emotion_analyzer
    tts_engine = session.tts_engine
    llm_client = session.llm_client
    is_speaking = False  # True while TTS is playing, ignore mic input

    session.websocket = websocket

    # Send audio config
    try:
        await websocket.send_json({
            "type": "audio_config",
            **tts_engine.get_audio_config(),
        })
    except Exception as e:
        logger.error(f"Failed to send audio config: {e}")

    try:
        while True:
            data = await websocket.receive()

            if "bytes" in data:
                # ECHO PREVENTION: discard mic input while AI is speaking
                if is_speaking:
                    continue

                audio_chunk = data["bytes"]
                result = await transcriber.process_chunk(audio_chunk)

                if result and result.get("text"):
                    emotion = await emotion_analyzer.analyze(
                        transcriber.get_audio_buffer()
                    )

                    transcript_msg = {
                        "type": "transcript",
                        "text": result["text"],
                        "is_final": result.get("is_final", False),
                        "emotion": emotion,
                    }
                    await websocket.send_json(transcript_msg)

                    if result.get("is_final"):
                        session.add_transcript(result["text"], emotion)

                        # === START SPEAKING: mute mic ===
                        is_speaking = True
                        transcriber.clear_buffer()  # discard any buffered audio
                        await websocket.send_json({"type": "mute_mic"})

                        full_response = ""
                        sentence_index = 0

                        async for sentence in llm_client.chat_stream(
                            result["text"],
                            emotion=emotion,
                            history=session.get_history(),
                        ):
                            full_response += sentence
                            sentence_index += 1

                            await websocket.send_json({
                                "type": "response_chunk",
                                "text": sentence,
                                "index": sentence_index,
                            })

                            await websocket.send_json({"type": "tts_start"})

                            async for tts_chunk in tts_engine.synthesize_stream(sentence):
                                await websocket.send_bytes(tts_chunk)

                            await websocket.send_json({"type": "tts_chunk_end"})

                        session.add_response(full_response)
                        await websocket.send_json({
                            "type": "response",
                            "text": full_response,
                        })
                        await websocket.send_json({"type": "audio_end"})

                        # === DONE SPEAKING: unmute mic ===
                        is_speaking = False
                        transcriber.clear_buffer()  # clear any leaked audio
                        await websocket.send_json({"type": "unmute_mic"})

            elif "text" in data:
                msg = json.loads(data["text"])
                if msg.get("type") == "end_call":
                    break
                elif msg.get("type") == "ping":
                    await websocket.send_json({"type": "pong"})

    except WebSocketDisconnect:
        logger.info(f"Voice call disconnected: {session_id}")
    except Exception as e:
        logger.error(f"Error in voice call: {e}")
        try:
            await websocket.send_json({"type": "error", "message": str(e)})
        except Exception:
            pass
    finally:
        session.websocket = None
        await session_manager.finalize_session(session_id)


if __name__ == "__main__":
    ssl_cert = os.getenv("SSL_CERT")
    ssl_key = os.getenv("SSL_KEY")
    port = int(os.getenv("PORT", 8443))
    host = os.getenv("HOST", "0.0.0.0")

    ssl_kwargs = {}
    if ssl_cert and ssl_key and os.path.exists(ssl_cert):
        ssl_kwargs = {"ssl_certfile": ssl_cert, "ssl_keyfile": ssl_key}

    uvicorn.run(
        "server.main:app",
        host=host,
        port=port,
        **ssl_kwargs,
    )

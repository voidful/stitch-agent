from __future__ import annotations

import asyncio
import contextlib
import json
import threading
import traceback
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from webdemo.live import EnergyVad, VadConfig
from webdemo.pcm_protocol import iter_pcm_packets
from webdemo.runtime import DemoRuntime, TurnSettings
from webdemo.tools import OPENAI_TOOL_DEFINITIONS


HERE = Path(__file__).resolve().parent
STATIC_DIR = HERE / "static"
GENERATED_DIR = HERE / "generated"
GENERATED_DIR.mkdir(parents=True, exist_ok=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    runtime = DemoRuntime()
    app.state.runtime = runtime
    app.state.inference_lock = asyncio.Lock()
    app.state.load_task = asyncio.create_task(asyncio.to_thread(runtime.load))
    yield
    app.state.load_task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await app.state.load_task
    runtime.release()


app = FastAPI(title="STITCH-S Taste Live", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/generated", StaticFiles(directory=GENERATED_DIR), name="generated")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
async def status() -> dict:
    return app.state.runtime.status()


@app.get("/api/config")
async def config() -> dict:
    runtime: DemoRuntime = app.state.runtime
    return {
        "model": runtime.paths.llm.name,
        "tasteModel": runtime.paths.taste.name,
        "referenceSpeaker": runtime.reference_speaker,
        "tools": OPENAI_TOOL_DEFINITIONS,
        "defaults": {
            "maxNewTokens": 2048,
            "seed": 0,
            "topK": 25,
            "topP": 0.8,
            "temperature": 1.0,
            "maxUnitTextRatio": 15.0,
            "silenceMs": 350,
            "fastLive": False,
        },
        "live": {
            "sampleRate": 16000,
            "vadThreshold": 0.025,
            "speechStartMs": 180,
            "silenceMs": 700,
            "preRollMs": 240,
            "minUtteranceMs": 360,
            "maxUtteranceMs": 30000,
        },
        "examples": [
            "今天天氣如何",
            "請用一句話介紹台灣的夜市文化",
            "幫我規劃一個週末台北行程",
        ],
    }


async def send_json_safe(websocket: WebSocket, payload: dict) -> None:
    await websocket.send_text(json.dumps(payload, ensure_ascii=False))


class LiveSession:
    def __init__(self) -> None:
        self.outbound: asyncio.Queue[dict | None] = asyncio.Queue()
        self.utterances: asyncio.Queue[dict | None] = asyncio.Queue()
        self.history: list[dict] = []
        self.cancel_event: threading.Event | None = None
        self.epoch = 0
        self.call_active = False
        self.settings = TurnSettings.from_payload(None)
        self.vad = EnergyVad(VadConfig())

    def interrupt(self) -> bool:
        if self.cancel_event is None or self.cancel_event.is_set():
            return False
        self.cancel_event.set()
        return True


async def live_sender(websocket: WebSocket, session: LiveSession) -> None:
    while True:
        payload = await session.outbound.get()
        if payload is None:
            return
        public_payload = dict(payload)
        pcm = public_payload.pop("_pcm16", None)
        await send_json_safe(websocket, public_payload)
        if pcm is not None:
            for packet in iter_pcm_packets(public_payload, pcm):
                await websocket.send_bytes(packet)


async def live_inference_worker(app: FastAPI, session: LiveSession) -> None:
    runtime: DemoRuntime = app.state.runtime
    loop = asyncio.get_running_loop()
    while True:
        item = await session.utterances.get()
        if item is None:
            return
        if item["epoch"] != session.epoch:
            continue

        pcm = item["pcm"]
        input_id = uuid.uuid4().hex[:12]
        input_path = runtime.paths.output / f"{input_id}-input.wav"
        samples = np.frombuffer(pcm, dtype="<i2")
        sf.write(input_path, samples, 16_000, subtype="PCM_16")
        await session.outbound.put(
            {
                "type": "input.committed",
                "utterance": item["utterance"],
                "durationSeconds": item["durationSeconds"],
                "audioUrl": f"/generated/{input_path.name}",
                "queued": app.state.inference_lock.locked(),
            }
        )

        cancel_event = threading.Event()
        session.cancel_event = cancel_event
        turn_epoch = session.epoch

        def report(event: dict) -> None:
            loop.call_soon_threadsafe(session.outbound.put_nowait, event)

        try:
            async with app.state.inference_lock:
                if cancel_event.is_set() or turn_epoch != session.epoch:
                    continue
                result = await asyncio.to_thread(
                    runtime.generate_live_turn,
                    input_path,
                    list(session.history),
                    session.settings,
                    cancel_event,
                    report,
                )
            if turn_epoch != session.epoch:
                continue
            session.history.extend(result["historyMessages"])
        except Exception as exc:
            traceback.print_exc()
            await session.outbound.put(
                {
                    "type": "error",
                    "message": f"{type(exc).__name__}: {exc}",
                }
            )
        finally:
            if session.cancel_event is cancel_event:
                session.cancel_event = None


@app.websocket("/ws/live")
async def live_socket(websocket: WebSocket) -> None:
    await websocket.accept()
    runtime: DemoRuntime = app.state.runtime
    session = LiveSession()
    sender = asyncio.create_task(live_sender(websocket, session))
    worker = asyncio.create_task(live_inference_worker(app, session))
    await session.outbound.put(
        {
            "type": "session.ready",
            "runtime": runtime.status(),
            "sampleRate": 16_000,
        }
    )

    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                raise WebSocketDisconnect

            pcm = message.get("bytes")
            if pcm is not None:
                if not session.call_active:
                    continue
                try:
                    events, utterance = session.vad.feed(pcm)
                except ValueError as exc:
                    await session.outbound.put({"type": "error", "code": "invalid_pcm", "message": str(exc)})
                    continue
                for event in events:
                    if event["type"] == "vad.speech.start":
                        interrupted = session.interrupt()
                        event["interruptedResponse"] = interrupted
                    await session.outbound.put(event)
                if utterance is not None:
                    end_event = events[-1]
                    await session.utterances.put(
                        {
                            "pcm": utterance,
                            "utterance": end_event["utterance"],
                            "durationSeconds": end_event["durationSeconds"],
                            "epoch": session.epoch,
                        }
                    )
                continue

            text = message.get("text")
            if text is None:
                continue
            try:
                payload = json.loads(text)
                if not isinstance(payload, dict):
                    raise ValueError
            except ValueError:
                await session.outbound.put(
                    {"type": "error", "code": "invalid_json", "message": "Expected a JSON event object"}
                )
                continue
            message_type = payload.get("type")

            if message_type == "session.start":
                try:
                    if payload.get("settings") is not None and not isinstance(payload["settings"], dict):
                        raise ValueError("settings must be a JSON object")
                    config = VadConfig.from_payload(payload.get("audio"))
                    settings = TurnSettings.from_payload(payload.get("settings"))
                except (ValueError, TypeError, OverflowError) as exc:
                    await session.outbound.put({"type": "error", "code": "invalid_session", "message": str(exc)})
                    continue
                session.settings = settings
                session.vad = EnergyVad(config)
                session.call_active = True
                await session.outbound.put(
                    {
                        "type": "session.started",
                        "runtime": runtime.status(),
                        "historySize": len(session.history),
                    }
                )
            elif message_type == "session.stop":
                session.call_active = False
                session.interrupt()
                session.vad.reset()
                await session.outbound.put({"type": "session.stopped"})
            elif message_type == "session.clear":
                session.epoch += 1
                session.interrupt()
                session.vad.reset()
                session.history.clear()
                while not session.utterances.empty():
                    session.utterances.get_nowait()
                await session.outbound.put(
                    {"type": "session.cleared", "historySize": 0}
                )
            elif message_type == "response.cancel":
                interrupted = session.interrupt()
                await session.outbound.put(
                    {"type": "response.interrupted", "cancelled": interrupted}
                )
            elif message_type == "ping":
                await session.outbound.put({"type": "pong"})
            else:
                await session.outbound.put(
                    {"type": "error", "message": f"Unknown event: {message_type}"}
                )
    except (WebSocketDisconnect, asyncio.CancelledError):
        pass
    except Exception as exc:
        traceback.print_exc()
        with contextlib.suppress(Exception):
            await session.outbound.put(
                {"type": "error", "message": f"{type(exc).__name__}: {exc}"}
            )
    finally:
        session.call_active = False
        session.interrupt()
        await session.utterances.put(None)
        with contextlib.suppress(
            Exception, asyncio.CancelledError, WebSocketDisconnect
        ):
            await worker
        await session.outbound.put(None)
        with contextlib.suppress(
            Exception, asyncio.CancelledError, WebSocketDisconnect
        ):
            await sender


@app.websocket("/ws/chat")
async def chat_socket(websocket: WebSocket) -> None:
    await websocket.accept()
    runtime: DemoRuntime = app.state.runtime
    history: list[dict[str, str]] = []
    await send_json_safe(
        websocket,
        {"type": "server.ready", "runtime": runtime.status(), "historySize": 0},
    )

    try:
        while True:
            payload = json.loads(await websocket.receive_text())
            message_type = payload.get("type")
            if message_type == "client.ready":
                await send_json_safe(
                    websocket,
                    {
                        "type": "runtime.status",
                        "runtime": runtime.status(),
                        "historySize": len(history),
                    },
                )
                continue
            if message_type == "session.clear":
                history.clear()
                await send_json_safe(
                    websocket, {"type": "session.cleared", "historySize": 0}
                )
                continue
            if message_type != "chat.send":
                await send_json_safe(
                    websocket,
                    {"type": "error", "message": f"Unknown event: {message_type}"},
                )
                continue

            text = str(payload.get("text", "")).strip()
            if not text:
                await send_json_safe(
                    websocket, {"type": "error", "message": "訊息不可為空"}
                )
                continue
            if len(text) > 2_000:
                await send_json_safe(
                    websocket,
                    {"type": "error", "message": "訊息長度不可超過 2000 字"},
                )
                continue
            if not runtime.ready:
                await send_json_safe(
                    websocket,
                    {
                        "type": "error",
                        "message": "模型尚未就緒",
                        "runtime": runtime.status(),
                    },
                )
                continue

            settings = TurnSettings.from_payload(payload.get("settings"))
            await send_json_safe(
                websocket,
                {
                    "type": "request.accepted",
                    "text": text,
                    "queued": app.state.inference_lock.locked(),
                },
            )
            async with app.state.inference_lock:
                loop = asyncio.get_running_loop()
                event_queue: asyncio.Queue[dict] = asyncio.Queue()

                def report(event: dict) -> None:
                    loop.call_soon_threadsafe(event_queue.put_nowait, event)

                async def run_with_events(callable_):
                    task = asyncio.create_task(asyncio.to_thread(callable_))
                    while not task.done():
                        try:
                            event = await asyncio.wait_for(event_queue.get(), timeout=0.2)
                            await send_json_safe(websocket, event)
                        except asyncio.TimeoutError:
                            continue
                    result = await task
                    while not event_queue.empty():
                        await send_json_safe(websocket, event_queue.get_nowait())
                    return result

                try:
                    generated = await run_with_events(
                        lambda: runtime.generate_turn(
                            text, history, settings, progress=report
                        )
                    )
                    audio = await run_with_events(
                        lambda: runtime.decode_turn(
                            generated["segmentsForDecode"], settings, progress=report
                        )
                    )
                    history.extend(
                        [
                            {"role": "user", "content": text},
                            {
                                "role": "assistant",
                                "content": generated["assistantHistory"],
                            },
                        ]
                    )
                    await send_json_safe(
                        websocket,
                        {
                            "type": "turn.complete",
                            "historySize": len(history),
                            "requestId": audio["requestId"],
                        },
                    )
                except WebSocketDisconnect:
                    raise
                except Exception as exc:
                    traceback.print_exc()
                    await send_json_safe(
                        websocket,
                        {
                            "type": "error",
                            "message": f"{type(exc).__name__}: {exc}",
                        },
                    )
    except WebSocketDisconnect:
        return

"""The dashboard's web server.

Starlette and uvicorn only -- both already present, so the UI adds no dependency.
``requirements.txt`` deliberately rejects FastAPI/uvicorn *for agents* ("the scheduler
is the runtime; an agent is not a server"), which this does not contradict: nothing
here is an agent, and the scheduler is still the runtime. The server is a viewer.

One session, one run at a time, any number of viewers. Every browser tab subscribes to
the same RunSession and is sent a snapshot on connect, so opening a second tab halfway
through a run shows the run already in progress rather than an empty screen.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from pathlib import Path

from starlette.applications import Starlette
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route, WebSocketRoute, Mount
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocket, WebSocketDisconnect

from ..config import settings
from ..runtime import registered_agents
from ..uploads import UploadError, UploadStore
from .artifacts import ArtifactError, is_viewable, media_type, resolve as resolve_artifact
from .bus import RunSession
from .runner import available_plans, run_goal, run_plan_file

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"

#: The one session every viewer watches.
SESSION = RunSession()

#: Files dropped on the dashboard, kept for UPLOAD_TTL_HOURS. Constructed at
#: import so the first sweep happens before anything can be listed -- an upload
#: whose day ran out while the server was off is gone before a browser sees it.
UPLOADS = UploadStore()

#: The asyncio task of the run in flight, so it can be cancelled.
_current_run: asyncio.Task | None = None


async def index(request):
    return FileResponse(STATIC_DIR / "index.html")


async def api_plans(request):
    return JSONResponse({"plans": available_plans()})


async def api_agents(request):
    return JSONResponse({"agents": registered_agents()})


async def api_uploads(request):
    """What is held right now, and the rules the dashboard should state."""
    return JSONResponse(UPLOADS.describe())


async def api_upload(request):
    """Accept one or more files from the dashboard.

    Multipart, because that is what a browser sends. Each file is judged on its
    own: one rejected spreadsheet does not throw away the three that were fine,
    and the response says which were taken and why each of the rest was not.
    """
    try:
        form = await request.form()
    except Exception as exc:  # noqa: BLE001 - a malformed body is the client's fault
        return JSONResponse(
            {"error": f"could not read the upload: {type(exc).__name__}"},
            status_code=400)

    try:
        incoming = form.getlist("files") or form.getlist("file")
        stored, rejected = [], []
        for item in incoming:
            filename = getattr(item, "filename", None)
            if filename is None:
                continue                      # a plain form field, not a file
            try:
                data = await item.read()
                upload = UPLOADS.save(
                    filename, data,
                    content_type=getattr(item, "content_type", "") or "")
                stored.append(upload.as_dict())
            except UploadError as exc:
                rejected.append({"filename": filename, "reason": str(exc)})
            except OSError as exc:
                rejected.append({"filename": filename,
                                 "reason": f"could not be stored: {exc}"})
    finally:
        # Starlette spools large uploads to temporary files; closing the form
        # removes them whether or not we kept the bytes.
        await form.close()

    if not stored and not rejected:
        return JSONResponse({"error": "no files were sent"}, status_code=400)
    return JSONResponse({"stored": stored, "rejected": rejected,
                         **UPLOADS.describe()},
                        status_code=201 if stored else 400)


async def api_upload_delete(request):
    """Remove one upload before its day is up."""
    upload_id = request.path_params["upload_id"]
    removed = UPLOADS.delete(upload_id)
    return JSONResponse({"deleted": removed, **UPLOADS.describe()},
                        status_code=200 if removed else 404)


async def api_artifact(request):
    """Send a file this run produced.

    The path comes from the query string, and is checked here rather than
    trusted: ``resolve_artifact`` refuses anything that does not land inside
    the output tree. The browser was already shown these paths -- it is the
    reading of arbitrary files that has to be impossible, not the naming.

    ``?view=1`` asks the browser to open it in a tab instead of saving it, for
    the types that can be shown safely. An exported HTML document is not one
    of them: it is built from model output, and rendering it in this origin
    would run its script here. It downloads instead, and opens from the disk.
    """
    raw = request.query_params.get("path", "")
    try:
        path = resolve_artifact(raw)
    except ArtifactError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)

    inline = request.query_params.get("view") in ("1", "true", "yes")
    disposition = "inline" if (inline and is_viewable(path)) else "attachment"
    return FileResponse(
        path,
        media_type=media_type(path),
        filename=path.name,
        content_disposition_type=disposition,
        # The type this server states is the type the browser must use. Without
        # this a .md served as text/plain can still be sniffed as HTML.
        headers={"X-Content-Type-Options": "nosniff"},
    )


async def _sweep_uploads() -> None:
    """Delete expired uploads on a timer for as long as the server is up.

    The store also sweeps at startup and before every listing and save, so this
    is not what makes retention correct -- it is what makes a file disappear
    close to its deadline rather than at the next time somebody happens to look.
    """
    interval = max(60.0, settings.UPLOAD_SWEEP_MINUTES * 60.0)
    while True:
        try:
            await asyncio.sleep(interval)
            removed = await asyncio.to_thread(UPLOADS.purge_expired)
            if removed:
                SESSION.add_log("UPLOADS_EXPIRED", "",
                                f"{len(removed)} upload(s) passed "
                                f"{UPLOADS.ttl_hours:g}h and were deleted",
                                time.strftime("%H:%M:%S"))
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - a sweep fault must not stop the server
            logger.warning("upload sweep failed", exc_info=True)


def _start(coro) -> None:
    """Run a coroutine as the current run, replacing a finished one."""
    global _current_run
    if _current_run is not None and not _current_run.done():
        raise RuntimeError("A run is already in progress.")
    _current_run = asyncio.create_task(coro)


async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    SESSION.attach_loop(asyncio.get_running_loop())
    queue = SESSION.subscribe()

    await websocket.send_text(json.dumps(SESSION.snapshot(), default=str))

    async def pump():
        """Session state out to this viewer."""
        while True:
            message = await queue.get()
            await websocket.send_text(json.dumps(message, default=str))

    pump_task = asyncio.create_task(pump())
    try:
        while True:
            raw = await websocket.receive_text()
            try:
                command = json.loads(raw)
            except json.JSONDecodeError:
                continue

            action = command.get("action")
            try:
                if action == "run_goal":
                    goal = (command.get("goal") or "").strip()
                    if not goal:
                        await websocket.send_text(json.dumps(
                            {"type": "rejected", "message": "Type an instruction first."}))
                        continue
                    # Ids, never paths. The browser cannot name a file on this
                    # machine and is not allowed to try; the store turns its ids
                    # into paths, dropping any that expired since it last looked.
                    wanted = command.get("upload_ids") or []
                    files = UPLOADS.resolve(wanted) if isinstance(wanted, list) else []
                    if wanted and not files:
                        await websocket.send_text(json.dumps(
                            {"type": "rejected", "message":
                             "Those uploads have expired or were removed. "
                             "Upload the file again."}))
                        continue
                    _start(run_goal(SESSION, goal, uploaded_files=files))
                elif action == "run_plan":
                    path = command.get("path")
                    if not path:
                        await websocket.send_text(json.dumps(
                            {"type": "rejected", "message": "No plan selected."}))
                        continue
                    _start(run_plan_file(SESSION, path))
                elif action == "cancel":
                    if _current_run is not None and not _current_run.done():
                        _current_run.cancel()
                        SESSION.fail("Cancelled.")
            except RuntimeError as exc:
                await websocket.send_text(json.dumps(
                    {"type": "rejected", "message": str(exc)}))
    except WebSocketDisconnect:
        pass
    finally:
        pump_task.cancel()
        SESSION.unsubscribe(queue)


routes = [
    Route("/", index),
    Route("/api/plans", api_plans),
    Route("/api/agents", api_agents),
    Route("/api/uploads", api_uploads, methods=["GET"]),
    Route("/api/uploads", api_upload, methods=["POST"]),
    Route("/api/uploads/{upload_id}", api_upload_delete, methods=["DELETE"]),
    # A produced file, by path, checked against the output tree on every
    # request. The output directory itself is not mounted, for the same reason
    # the upload directory is not: a mount serves whatever is under it, now and
    # after any future code decides to write something else there.
    Route("/api/artifact", api_artifact, methods=["GET"]),
    WebSocketRoute("/ws", websocket_endpoint),
    Mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static"),
]

#: The upload directory is NOT mounted. Files a person uploads are inputs for the
#: agents, not content to serve back: mounting it would turn the dashboard into a
#: file host for whatever was dropped on it.


@contextlib.asynccontextmanager
async def _lifespan(_app):
    """Start the upload sweeper with the server and stop it with the server.

    A lifespan rather than on_startup/on_shutdown: Starlette 1.x removed those
    arguments, and a sweeper left running after shutdown keeps the loop alive.
    """
    sweeper = asyncio.create_task(_sweep_uploads())
    try:
        yield
    finally:
        sweeper.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await sweeper


app = Starlette(routes=routes, lifespan=_lifespan)


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    import uvicorn
    # log_level "warning" keeps uvicorn's per-request noise out of the way; the
    # scheduler's own events still print to this console, which is the useful half.
    # uvicorn's defaults drop a websocket that misses a pong for 20 seconds.
    # A run is mostly waiting on a local model, and any stretch of synchronous
    # work long enough to miss two pings used to show the person "reconnecting"
    # in the middle of a healthy run. The blocking work is now offloaded to
    # threads, and these give the loop a wide margin on top of that.
    uvicorn.run(app, host=host, port=port, log_level="warning",
                ws_ping_interval=20.0, ws_ping_timeout=120.0,
                timeout_keep_alive=120)

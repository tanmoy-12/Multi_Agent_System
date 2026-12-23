import asyncio
import dataclasses
import os
import sys
import time
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from ..config import settings

logger = logging.getLogger(__name__)


@dataclass
class SandboxResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    duration: float
    backend: str


class SandboxUnavailableError(RuntimeError):
    pass


def resolve_within_workspace(workspace, rel) -> Path:
    ws = Path(workspace).resolve()
    target = (ws / str(rel)).resolve()
    if target != ws and ws not in target.parents:
        raise ValueError(f"Path escapes sandbox workspace: {rel}")
    return target


def cap_output(text: str) -> str:
    text = text or ""
    limit = settings.SANDBOX_MAX_OUTPUT_CHARS
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated {len(text) - limit} chars]"


class WorkspaceManager:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def create_session(self, session_id: str) -> Path:
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in session_id)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        token = os.urandom(2).hex()
        path = self.root / f"{safe}_{stamp}_{token}"
        path.mkdir(parents=True, exist_ok=True)
        return path


async def _run_command(cmd: List[str], cwd: Path, timeout: float,
                       backend_name: str, env: Optional[dict] = None) -> SandboxResult:
    start = time.time()
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=str(cwd),
        env=env,
    )
    timed_out = False
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        try:
            await proc.communicate()
        except Exception:
            pass
        timed_out = True
        out, err = b"", b""
    duration = time.time() - start
    return SandboxResult(
        exit_code=proc.returncode if not timed_out else -1,
        stdout=cap_output(out.decode("utf-8", errors="replace")),
        stderr=cap_output(err.decode("utf-8", errors="replace")),
        timed_out=timed_out,
        duration=duration,
        backend=backend_name,
    )


class DockerSandboxBackend:
    name = "docker"

    @staticmethod
    async def is_available() -> bool:
        try:
            proc = await asyncio.create_subprocess_exec(
                "docker", "version", "--format", "{{.Server.Version}}",
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            await asyncio.wait_for(proc.communicate(), timeout=5)
            return proc.returncode == 0
        except Exception:
            return False

    async def run(self, argv: List[str], workspace: Path, timeout: float) -> SandboxResult:
        mount = Path(workspace).as_posix()
        cmd = [
            "docker", "run", "--rm",
            "--network", "none",
            "--memory", "256m",
            "--cpus", "0.5",
            "-v", f"{mount}:/workspace",
            "-w", "/workspace",
            settings.SANDBOX_DOCKER_IMAGE,
            "python", "-B", "-X", "utf8", *argv,
        ]
        logger.info(f"[SANDBOX:docker] running: python {' '.join(argv)}")
        return await _run_command(cmd, workspace, timeout, self.name)


class RestrictedHostBackend:
    """Fallback backend: isolated workspace cwd, no shell, argv list only, scrubbed
    environment, hard timeout, no bytecode. NOT unrestricted host exec.

    Python is launched with ``-E -s -B -X utf8`` and deliberately NOT with ``-I``.
    ``-I`` (isolated mode) implies ``-E -s`` but *additionally* removes the script's own
    directory from ``sys.path``. That makes ``import <module_under_test>`` raise
    ModuleNotFoundError for every generated test script, so the validation gate can never
    pass. ``-E -s`` keeps the isolation properties we actually want (environment variables
    ignored, user site-packages ignored) while leaving the workspace importable.
    """
    name = "restricted_host"

    @staticmethod
    def build_env(workspace: Path) -> dict:
        """Build a minimal but *valid* environment.

        An over-scrubbed environment is its own bug source: on Windows, omitting
        SystemDrive/SystemRoot makes path expansion emit literal ``%SystemDrive%``
        components, which show up as junk directories inside the workspace.
        """
        tmp = Path(workspace) / ".sandbox_tmp"
        try:
            tmp.mkdir(parents=True, exist_ok=True)
            tmp_str = str(tmp)
        except OSError:
            tmp_str = str(workspace)

        if os.name == "nt":
            system_root = (os.environ.get("SYSTEMROOT") or os.environ.get("windir")
                           or "C:\\Windows")
            system_drive = (os.environ.get("SYSTEMDRIVE")
                            or os.path.splitdrive(system_root)[0] or "C:")
            env = {
                "PATH": os.pathsep.join([
                    os.path.join(system_root, "System32"),
                    system_root,
                    os.path.join(system_root, "System32", "Wbem"),
                ]),
                "SYSTEMROOT": system_root,
                "SystemRoot": system_root,
                "SYSTEMDRIVE": system_drive,
                "SystemDrive": system_drive,
                "windir": system_root,
                "COMSPEC": os.environ.get(
                    "COMSPEC", os.path.join(system_root, "System32", "cmd.exe")),
                "PATHEXT": os.environ.get("PATHEXT", ".COM;.EXE;.BAT;.CMD"),
                "NUMBER_OF_PROCESSORS": os.environ.get("NUMBER_OF_PROCESSORS", "1"),
                "TEMP": tmp_str,
                "TMP": tmp_str,
            }
        else:
            env = {
                "PATH": os.defpath,
                "HOME": tmp_str,
                "TMPDIR": tmp_str,
                "LC_ALL": "C.UTF-8",
            }
        return env

    async def run(self, argv: List[str], workspace: Path, timeout: float) -> SandboxResult:
        env = self.build_env(workspace)
        cmd = [sys.executable, "-E", "-s", "-B", "-X", "utf8", *argv]
        logger.info(f"[SANDBOX:restricted_host] running: {' '.join(argv)}")
        return await _run_command(cmd, workspace, timeout, self.name, env=env)


_docker_probe: Optional[bool] = None


async def _docker_available() -> bool:
    global _docker_probe
    if _docker_probe is None:
        _docker_probe = await DockerSandboxBackend.is_available()
        if not _docker_probe:
            logger.warning(
                "[SANDBOX] Docker unavailable. Using RESTRICTED host backend "
                "(isolated workspace, python -E -s, no shell, scrubbed env, hard timeout). "
                "Set SANDBOX_BACKEND=docker to require Docker instead.")
    return _docker_probe


async def get_sandbox_backend():
    mode = settings.SANDBOX_BACKEND
    if mode in ("auto", "docker"):
        if await _docker_available():
            return DockerSandboxBackend()
        if mode == "docker":
            raise SandboxUnavailableError(
                "Docker sandbox requested (SANDBOX_BACKEND=docker) but Docker is unavailable.")
        return RestrictedHostBackend()
    return RestrictedHostBackend()
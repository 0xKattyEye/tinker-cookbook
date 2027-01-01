import asyncio
import os
import sys
import types
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest

try:
    import modal  # noqa: F401
except ImportError:
    _modal_stub = types.ModuleType("modal")
    _modal_exc = types.ModuleType("modal.exception")

    class _SandboxTimeoutError(Exception):
        pass

    cast(Any, _modal_exc).SandboxTimeoutError = _SandboxTimeoutError
    cast(Any, _modal_stub).exception = _modal_exc
    sys.modules["modal"] = _modal_stub
    sys.modules["modal.exception"] = _modal_exc

from tinker_cookbook.sandbox.modal_sandbox import (
    ModalSandbox,
    ModalSandboxPool,
    _cancellation_as_terminated,
)
from tinker_cookbook.sandbox.sandbox_interface import SandboxResult, SandboxTerminatedError


class _DeferredStream:
    def __init__(self, stream: asyncio.StreamReader) -> None:
        self._stream = stream
        self._done = False

    def __aiter__(self) -> AsyncIterator[bytes]:
        return self._iter()

    async def _iter(self) -> AsyncIterator[bytes]:
        if not self._done:
            self._done = True
            data = await self._stream.read()
            if data:
                yield data


class _FakeStdin:
    def __init__(self, stream: asyncio.StreamWriter) -> None:
        self._stream = stream
        self.drain = types.SimpleNamespace(aio=self._drain)

    def write(self, data: bytes | str) -> None:
        self._stream.write(data.encode() if isinstance(data, str) else data)

    def write_eof(self) -> None:
        if self._stream.can_write_eof():
            self._stream.write_eof()
        self._stream.close()

    async def _drain(self) -> None:
        await self._stream.drain()


class _FakeModalProcess:
    def __init__(self, proc: asyncio.subprocess.Process) -> None:
        assert proc.stdin is not None
        assert proc.stdout is not None
        assert proc.stderr is not None
        self.stdin = _FakeStdin(proc.stdin)
        self.stdout = _DeferredStream(proc.stdout)
        self.stderr = _DeferredStream(proc.stderr)
        self.wait = types.SimpleNamespace(aio=proc.wait)


def _make_bash_sandbox(cwd: Path) -> ModalSandbox:
    class _RealBashSandbox:
        object_id = "sb-local-bash"

        @property
        def exec(self) -> object:
            async def _aio(
                cmd: str, *args: str, timeout: int | None = None, workdir: str | None = None
            ) -> _FakeModalProcess:
                del timeout
                run_cwd = Path(workdir) if workdir is not None else cwd
                proc = await asyncio.create_subprocess_exec(
                    cmd,
                    *args,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    cwd=str(run_cwd),
                )
                return _FakeModalProcess(proc)

            return types.SimpleNamespace(aio=_aio)

    return ModalSandbox(
        timeout=60,
        image=cast(Any, None),
        app=cast(Any, None),
        sandbox=cast(Any, _RealBashSandbox()),
    )


def _make_stopped_pool(sandbox: object) -> ModalSandboxPool:
    pool = ModalSandboxPool(pool_size=1)
    pool._terminated = True
    pool._warm_pool.put_nowait(cast(ModalSandbox, sandbox))
    return pool


@_cancellation_as_terminated
async def _cancelled_inside() -> None:
    raise asyncio.CancelledError


def test_inner_cancellation_becomes_sandbox_terminated() -> None:
    with pytest.raises(SandboxTerminatedError):
        asyncio.run(_cancelled_inside())


def test_outer_cancellation_propagates() -> None:
    @_cancellation_as_terminated
    async def slow() -> None:
        await asyncio.sleep(10)

    async def main() -> None:
        task = asyncio.create_task(slow())
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(main())


def test_write_file_relative_path_without_directory(tmp_path: Path) -> None:
    sb = _make_bash_sandbox(tmp_path)

    result = asyncio.run(sb.write_file("foo.txt", "hello world"))

    assert result.exit_code == 0, result.stderr
    assert (tmp_path / "foo.txt").read_text() == "hello world"

    exec_result = asyncio.run(sb.write_file("run.sh", "#!/bin/sh\necho ok\n", executable=True))
    assert exec_result.exit_code == 0, exec_result.stderr
    assert os.access(tmp_path / "run.sh", os.X_OK)


def test_write_file_nested_and_absolute_paths_create_parents(tmp_path: Path) -> None:
    sb = _make_bash_sandbox(tmp_path)

    nested = asyncio.run(sb.write_file("sub/dir/data.txt", "nested", executable=True))
    assert nested.exit_code == 0, nested.stderr
    assert (tmp_path / "sub/dir/data.txt").read_text() == "nested"
    assert os.access(tmp_path / "sub/dir/data.txt", os.X_OK)

    abs_target = tmp_path / "abs" / "file.txt"
    absolute = asyncio.run(sb.write_file(str(abs_target), "absolute"))
    assert absolute.exit_code == 0, absolute.stderr
    assert abs_target.read_text() == "absolute"


def test_run_in_workdir_aborts_when_write_file_fails() -> None:
    executed_commands: list[str] = []

    class _FailingWriteSandbox:
        sandbox_id = "sb-fail-write"

        async def run_command(
            self, command: str, workdir: str | None = None, timeout: int = 60
        ) -> SandboxResult:
            del workdir, timeout
            executed_commands.append(command)
            return SandboxResult(stdout="", stderr="", exit_code=0)

        async def write_file(
            self, path: str, content: str | bytes = "", executable: bool = False, timeout: int = 60
        ) -> SandboxResult:
            del path, content, executable, timeout
            return SandboxResult(stdout="", stderr="No space left on device", exit_code=1)

        async def cleanup(self) -> None:
            pass

    async def _run() -> tuple[SandboxResult, ModalSandboxPool, _FailingWriteSandbox]:
        sb = _FailingWriteSandbox()
        pool = _make_stopped_pool(sb)
        await asyncio.sleep(0)
        pool._terminated = False
        result = await pool.run_in_workdir(
            files={"solution.py": "print(1)"},
            command=["python", "solution.py"],
        )
        return result, pool, sb

    result, pool, sb = asyncio.run(_run())
    assert result.exit_code == 1
    assert result.stdout == ""
    assert "solution.py" in result.stderr
    assert "No space left on device" in result.stderr
    # Only `mkdir -p <workdir>` should have run; the main command must not run after write failure.
    assert len(executed_commands) == 1
    assert executed_commands[0].startswith("mkdir -p ")
    assert pool._active_count == 0
    assert sb in pool._to_terminate


def test_run_in_workdir_executes_command_when_writes_succeed() -> None:
    written: dict[str, str | bytes] = {}
    run_calls: list[tuple[str, str | None]] = []

    class _WorkingSandbox:
        sandbox_id = "sb-ok"

        async def run_command(
            self, command: str, workdir: str | None = None, timeout: int = 60
        ) -> SandboxResult:
            del timeout
            run_calls.append((command, workdir))
            if command.startswith("mkdir -p "):
                return SandboxResult(stdout="", stderr="", exit_code=0)
            return SandboxResult(stdout="passed\n", stderr="", exit_code=0)

        async def write_file(
            self, path: str, content: str | bytes = "", executable: bool = False, timeout: int = 60
        ) -> SandboxResult:
            del executable, timeout
            written[path] = content
            return SandboxResult(stdout="", stderr="", exit_code=0)

        cleanup = AsyncMock()

    async def _run() -> tuple[SandboxResult, ModalSandboxPool, _WorkingSandbox]:
        sb = _WorkingSandbox()
        pool = _make_stopped_pool(sb)
        await asyncio.sleep(0)
        pool._terminated = False
        result = await pool.run_in_workdir(
            files={"a.py": "x = 1", "b.py": "y = 2"},
            command=["python", "a.py"],
        )
        return result, pool, sb

    result, pool, sb = asyncio.run(_run())
    assert result.exit_code == 0
    assert result.stdout == "passed\n"
    assert set(written.values()) == {"x = 1", "y = 2"}
    assert len(run_calls) == 2
    assert run_calls[1][0] == "python a.py"
    assert run_calls[1][1] is not None and run_calls[1][1].startswith("/workspace/")
    assert pool._active_count == 0
    assert sb in pool._to_terminate

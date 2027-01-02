"""Minimal stdio subprocess worker for isolated fast_simplification calls.

Keep top-level imports strictly limited to stdlib and numpy (importing
fast_simplification inside the worker loop) so each child process starts clean
without re-importing __main__ or heavy parent libraries.
"""

from __future__ import annotations

import os
import struct
import subprocess
import sys
import threading
from collections import deque
from typing import IO

import numpy as np

_REQ_HEADER = struct.Struct("<IIIId")
_OK_HEADER = struct.Struct("<BIII")
_ERR_PREFIX = struct.Struct("<BI")
_STATUS_OK = 0
_STATUS_ERR = 1


def _read_exact(stream: IO[bytes], nbytes: int, *, allow_eof: bool = False) -> bytes | None:
    if nbytes == 0:
        return b""
    chunks: list[bytes] = []
    remaining = nbytes
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            if allow_eof and not chunks:
                return None
            raise EOFError(f"Unexpected EOF while reading {nbytes} bytes ({remaining} remaining)")
        chunks.append(chunk)
        remaining -= len(chunk)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _serve_stdio() -> int:
    """Serve length-prefixed simplify requests over stdin/stdout until EOF."""
    import fast_simplification

    proto_fd = os.dup(1)
    # Redirect fd 1 to stderr so stray C/C++ stdout output cannot corrupt framing.
    os.dup2(2, 1)
    stdin = sys.stdin.buffer
    with os.fdopen(proto_fd, "wb", buffering=0) as stdout:
        while True:
            hdr_bytes = _read_exact(stdin, _REQ_HEADER.size, allow_eof=True)
            if hdr_bytes is None:
                return 0
            n_verts, n_faces, target_count, preserve_border_int, agg = _REQ_HEADER.unpack(hdr_bytes)
            pts_bytes = _read_exact(stdin, n_verts * 3 * 8)
            tris_bytes = _read_exact(stdin, n_faces * 3 * 4)
            assert pts_bytes is not None and tris_bytes is not None

            # np.frombuffer is read-only; nanobind requires writable ndarrays.
            pts = np.frombuffer(pts_bytes, dtype=np.float64).reshape(n_verts, 3).copy()
            tris = np.frombuffer(tris_bytes, dtype=np.int32).reshape(n_faces, 3).copy()
            try:
                native_pts, native_tris, collapses = fast_simplification.simplify(
                    pts,
                    tris,
                    target_count=target_count,
                    preserve_border=bool(preserve_border_int),
                    return_collapses=True,
                    agg=agg,
                )
                out_pts = np.ascontiguousarray(native_pts, dtype=np.float64).reshape(-1, 3)
                out_tris = np.ascontiguousarray(native_tris, dtype=np.int32).reshape(-1, 3)
                out_col = np.ascontiguousarray(collapses, dtype=np.int32).reshape(-1, 2)
                stdout.write(_OK_HEADER.pack(_STATUS_OK, len(out_pts), len(out_tris), len(out_col)))
                stdout.write(memoryview(out_pts))
                stdout.write(memoryview(out_tris))
                stdout.write(memoryview(out_col))
            except Exception as exc:
                msg = f"{type(exc).__name__}: {exc}".encode("utf-8", errors="replace")
                stdout.write(_ERR_PREFIX.pack(_STATUS_ERR, len(msg)))
                stdout.write(msg)


def _terminate_proc(proc: subprocess.Popen[bytes]) -> None:
    for stream in (proc.stdin, proc.stdout):
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass
    if proc.poll() is None:
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


class SimplifyWorkerPool:
    """Pool of clean Python subprocesses for concurrent fast_simplification calls."""

    def __init__(self, max_workers: int) -> None:
        if max_workers < 1:
            raise ValueError(f"max_workers must be >= 1, got {max_workers}")
        self.max_workers = int(max_workers)
        self._procs: list[subprocess.Popen[bytes]] = []
        self._idle: deque[subprocess.Popen[bytes]] = deque()
        self._condition = threading.Condition()
        self._closed = False
        try:
            for _ in range(self.max_workers):
                proc = subprocess.Popen(
                    [sys.executable, "-m", "gs_tiled_depth._simplify_worker"],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                )
                self._procs.append(proc)
                self._idle.append(proc)
        except Exception:
            self.close()
            raise

    def __enter__(self) -> SimplifyWorkerPool:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def simplify(
        self,
        points: np.ndarray,
        triangles: np.ndarray,
        target_count: int,
        preserve_border: bool,
        agg: float = 7.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pts = np.ascontiguousarray(points, dtype=np.float64).reshape(-1, 3)
        tris = np.ascontiguousarray(triangles, dtype=np.int32).reshape(-1, 3)
        with self._condition:
            while not self._idle and self._procs and not self._closed:
                self._condition.wait()
            if self._closed:
                raise RuntimeError("SimplifyWorkerPool is closed")
            if not self._procs:
                raise RuntimeError("Simplify worker pool has no live workers")
            proc = self._idle.popleft()
        broken = False
        try:
            stdin = proc.stdin
            stdout = proc.stdout
            if stdin is None or stdout is None:
                broken = True
                raise RuntimeError("Simplify worker pipe is unavailable")
            stdin.write(
                _REQ_HEADER.pack(
                    len(pts),
                    len(tris),
                    int(target_count),
                    1 if preserve_border else 0,
                    float(agg),
                )
            )
            stdin.write(memoryview(pts))
            stdin.write(memoryview(tris))
            stdin.flush()

            status_raw = _read_exact(stdout, 1)
            assert status_raw is not None
            status = status_raw[0]
            if status == _STATUS_OK:
                rest = _read_exact(stdout, _OK_HEADER.size - 1)
                assert rest is not None
                _, out_verts, out_faces, n_collapses = _OK_HEADER.unpack(status_raw + rest)
                pts_raw = _read_exact(stdout, out_verts * 3 * 8)
                tris_raw = _read_exact(stdout, out_faces * 3 * 4)
                col_raw = _read_exact(stdout, n_collapses * 2 * 4)
                assert pts_raw is not None and tris_raw is not None and col_raw is not None
                return (
                    np.frombuffer(pts_raw, dtype=np.float64).reshape(out_verts, 3).copy(),
                    np.frombuffer(tris_raw, dtype=np.int32).reshape(out_faces, 3).copy(),
                    np.frombuffer(col_raw, dtype=np.int32).reshape(n_collapses, 2).copy(),
                )
            if status == _STATUS_ERR:
                len_raw = _read_exact(stdout, 4)
                assert len_raw is not None
                (msg_len,) = struct.unpack("<I", len_raw)
                msg_raw = _read_exact(stdout, msg_len)
                assert msg_raw is not None
                raise RuntimeError(msg_raw.decode("utf-8", errors="replace"))
            broken = True
            raise RuntimeError(f"Unknown simplify worker response status: {status}")
        except (BrokenPipeError, EOFError, OSError):
            broken = True
            raise
        finally:
            with self._condition:
                terminate = broken and not self._closed
                if terminate:
                    self._procs.remove(proc)
                    self._condition.notify_all()
                elif not self._closed:
                    self._idle.append(proc)
                    self._condition.notify()
            if terminate:
                _terminate_proc(proc)

    def close(self) -> None:
        with self._condition:
            if self._closed:
                return
            self._closed = True
            processes = self._procs
            self._procs = []
            idle, self._idle = self._idle, deque()
            self._condition.notify_all()
        for proc in processes:
            if proc not in idle and proc.poll() is None:
                proc.kill()
            _terminate_proc(proc)


if __name__ == "__main__":
    raise SystemExit(_serve_stdio())

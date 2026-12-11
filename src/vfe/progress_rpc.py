"""Small localhost-only RPC transport for separating VFE and RICL environments."""

from __future__ import annotations

import pickle
import socket
import socketserver
import struct
from typing import Any


MAX_MESSAGE_BYTES = 128 * 1024 * 1024


def _recv_exact(sock: socket.socket, length: int) -> bytes:
    chunks: list[bytes] = []
    remaining = length
    while remaining:
        chunk = sock.recv(remaining)
        if not chunk:
            raise EOFError("Connection closed while receiving an RPC message")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def recv_message(sock: socket.socket) -> Any:
    size = struct.unpack("!Q", _recv_exact(sock, 8))[0]
    if size > MAX_MESSAGE_BYTES:
        raise ValueError(f"RPC message is too large: {size} bytes")
    return pickle.loads(_recv_exact(sock, size))


def send_message(sock: socket.socket, payload: Any) -> None:
    data = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    if len(data) > MAX_MESSAGE_BYTES:
        raise ValueError(f"RPC message is too large: {len(data)} bytes")
    sock.sendall(struct.pack("!Q", len(data)) + data)


class _ProgressHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        try:
            request = recv_message(self.request)
            if request.get("type") == "health":
                response = {"ok": True}
            else:
                progress = self.server.predictor.predict(request["observation"], int(request["task_id"]))
                response = {"ok": True, "progress": float(progress)}
        except EOFError:
            # A port probe may connect and close without sending an RPC request.
            return
        except Exception as exc:
            response = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        try:
            send_message(self.request, response)
        except (BrokenPipeError, ConnectionResetError):
            return


class ProgressRpcServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, address: tuple[str, int], predictor: Any):
        self.predictor = predictor
        super().__init__(address, _ProgressHandler)

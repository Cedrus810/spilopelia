"""ZeroMQ sockets for the MD <-> Sidecar link (docs/protocol.md §1): Sidecar binds ROUTER, MD connects DEALER."""
from __future__ import annotations

import os

import zmq

from . import protocol as P


def default_endpoint(run_id: str, walker_id: int = 0) -> str:
    """Linux abstract-namespace IPC: no socket file (nothing on NFS), unique per MD process."""
    ep = f"ipc://@om_es/{run_id}/{walker_id}/{os.getpid()}"
    if len(ep) - len("ipc://") > 100:  # sun_path holds 108 bytes
        raise ValueError(f"endpoint {ep!r} too long for an IPC socket name; shorten run_id or pass an endpoint")
    return ep


class DealerChannel:
    """MD side. reopen() drops undelivered messages (linger 0) and reconnects with the same identity."""

    def __init__(self, endpoint: str, identity: str):
        self.endpoint, self.identity = endpoint, identity.encode()
        self.ctx = zmq.Context.instance()
        self.sock = None
        self.reopen()

    def reopen(self) -> None:
        if self.sock is not None:
            self.sock.close(linger=0)
        self.sock = self.ctx.socket(zmq.DEALER)
        self.sock.setsockopt(zmq.IDENTITY, self.identity)
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.setsockopt(zmq.SNDHWM, 0)  # the pending buffer is the reliable copy; never block on the socket
        self.sock.setsockopt(zmq.RCVHWM, 0)
        self.sock.connect(self.endpoint)

    def send(self, m: dict) -> bool:
        try:
            self.sock.send_multipart(P.encode(m), zmq.NOBLOCK)
            return True
        except zmq.Again:
            return False

    def recv(self, timeout_ms: int) -> dict | None:
        if self.sock.poll(timeout_ms, zmq.POLLIN):
            return P.decode(self.sock.recv_multipart())
        return None

    def close(self, linger_ms: int = 0) -> None:
        """linger_ms > 0 after a final message (BYE) so that it is not dropped by the close."""
        if self.sock is not None:
            self.sock.close(linger=linger_ms)
            self.sock = None


class RouterChannel:
    """Sidecar side."""

    def __init__(self, endpoint: str):
        self.ctx = zmq.Context.instance()
        self.sock = self.ctx.socket(zmq.ROUTER)
        self.sock.setsockopt(zmq.ROUTER_HANDOVER, 1)  # a reconnecting MD takes over its identity
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.setsockopt(zmq.SNDHWM, 0)
        self.sock.setsockopt(zmq.RCVHWM, 0)
        self.sock.bind(endpoint)

    def recv(self) -> tuple[bytes, list[bytes]]:
        ident, *frames = self.sock.recv_multipart()
        return ident, frames

    def send(self, ident: bytes, m: dict) -> None:
        self.sock.send_multipart([ident, *P.encode(m)])

    def close(self) -> None:
        self.sock.close(linger=0)

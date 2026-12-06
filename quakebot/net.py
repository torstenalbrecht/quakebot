"""NetQuake datagram transport (UDP), as spoken by id's Quake 1 and its
source ports (Quakespasm, vkQuake, Ironwail ...).

Packet header: two big-endian uint32 -> (flags | length, sequence).
Reliable messages are acked one at a time; unreliable ones carry a sequence
number so stale ones can be dropped.
"""
from __future__ import annotations

import socket
import struct
import time

NETFLAG_LENGTH_MASK = 0x0000FFFF
NETFLAG_DATA = 0x00010000
NETFLAG_ACK = 0x00020000
NETFLAG_NAK = 0x00040000
NETFLAG_EOM = 0x00080000
NETFLAG_UNRELIABLE = 0x00100000
NETFLAG_CTL = 0x80000000

CCREQ_CONNECT = 0x01
CCREP_ACCEPT = 0x81
CCREP_REJECT = 0x82
NET_PROTOCOL_VERSION = 3

HEADER = struct.Struct(">II")
MAX_FRAGMENT = 1024  # what we send per reliable fragment (classic NQ size)


class ConnectionError_(RuntimeError):
    pass


class NetConnection:
    def __init__(self, host: str, port: int = 26000, timeout: float = 5.0, bind_ip: str = "0.0.0.0"):
        """bind_ip: NetQuake servers kick an existing client when a second one
        connects from the same IP. Several local bots therefore each bind to
        their own loopback address (127.0.0.2, 127.0.0.3, ...)."""
        self.host = socket.gethostbyname(host)
        self.port = port
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
        self.sock.bind((bind_ip, 0))
        self.addr: tuple[str, int] | None = None
        self.timeout = timeout

        self.send_seq = 0
        self.ack_seq = 0
        self.unrel_send_seq = 0
        self.recv_seq = 0
        self.unrel_recv_seq = 0

        self.can_send = True
        self.pending = bytearray()      # reliable data waiting to be sent
        self.in_flight = bytearray()    # reliable data currently being sent
        self.in_flight_len = 0          # length of the fragment on the wire
        self.last_send = 0.0
        self.partial = bytearray()      # reassembly of incoming reliable msg
        self.last_recv = time.monotonic()

    # ------------------------------------------------------------ handshake
    def connect(self, retries: int = 5) -> None:
        body = bytes([CCREQ_CONNECT]) + b"QUAKE\0" + bytes([NET_PROTOCOL_VERSION])
        pkt = struct.pack(">I", NETFLAG_CTL | (len(body) + 4)) + body
        self.sock.settimeout(self.timeout / retries)
        for _ in range(retries):
            self.sock.sendto(pkt, (self.host, self.port))
            try:
                data, src = self.sock.recvfrom(65535)
            except socket.timeout:
                continue
            if len(data) < 5:
                continue
            (ctl,) = struct.unpack(">I", data[:4])
            if ctl & ~NETFLAG_LENGTH_MASK != NETFLAG_CTL:
                continue
            kind = data[4]
            if kind == CCREP_REJECT:
                reason = data[5:].split(b"\0", 1)[0].decode("latin-1")
                raise ConnectionError_(f"Server lehnt ab: {reason}")
            if kind == CCREP_ACCEPT:
                (new_port,) = struct.unpack("<i", data[5:9])
                self.addr = (src[0], new_port)
                self.sock.setblocking(False)
                self.last_recv = time.monotonic()
                return
        raise ConnectionError_(f"Keine Antwort von {self.host}:{self.port}")

    # --------------------------------------------------------------- sending
    def send_reliable(self, data: bytes) -> None:
        self.pending += data
        self._pump()

    def send_unreliable(self, data: bytes) -> None:
        hdr = HEADER.pack((HEADER.size + len(data)) | NETFLAG_UNRELIABLE, self.unrel_send_seq)
        self.unrel_send_seq += 1
        self._raw(hdr + data)

    def _pump(self) -> None:
        if self.can_send and not self.in_flight and self.pending:
            self.in_flight = self.pending
            self.pending = bytearray()
        if self.can_send and self.in_flight:
            self._send_fragment()

    def _send_fragment(self, resend: bool = False) -> None:
        chunk = self.in_flight[:MAX_FRAGMENT]
        eom = NETFLAG_EOM if len(self.in_flight) <= MAX_FRAGMENT else 0
        seq = self.send_seq - 1 if resend else self.send_seq
        if not resend:
            self.send_seq += 1
        self.in_flight_len = len(chunk)
        self._raw(HEADER.pack((HEADER.size + len(chunk)) | NETFLAG_DATA | eom, seq) + chunk)
        self.can_send = False
        self.last_send = time.monotonic()

    def _raw(self, pkt: bytes) -> None:
        assert self.addr, "not connected"
        try:
            self.sock.sendto(pkt, self.addr)
        except BlockingIOError:
            pass

    # ------------------------------------------------------------- receiving
    def poll(self) -> list[tuple[bool, bytes]]:
        """Return a list of (reliable, message) received since last call."""
        out: list[tuple[bool, bytes]] = []
        if not self.can_send and time.monotonic() - self.last_send > 1.0:
            self._send_fragment(resend=True)
        while True:
            try:
                data, src = self.sock.recvfrom(70000)
            except (BlockingIOError, InterruptedError):
                break
            if src != self.addr or len(data) < HEADER.size:
                continue
            self.last_recv = time.monotonic()
            word, seq = HEADER.unpack_from(data)
            flags = word & ~NETFLAG_LENGTH_MASK
            payload = data[HEADER.size:(word & NETFLAG_LENGTH_MASK)]
            if flags & NETFLAG_CTL:
                continue
            if flags & NETFLAG_UNRELIABLE:
                if seq < self.unrel_recv_seq:
                    continue
                self.unrel_recv_seq = seq + 1
                out.append((False, bytes(payload)))
            elif flags & NETFLAG_ACK:
                if seq == self.send_seq - 1 and seq == self.ack_seq:
                    self.ack_seq += 1
                    del self.in_flight[: self.in_flight_len]
                    self.can_send = True
            elif flags & NETFLAG_DATA:
                self._raw(HEADER.pack(HEADER.size | NETFLAG_ACK, seq))
                if seq != self.recv_seq:
                    continue  # duplicate
                self.recv_seq += 1
                self.partial += payload
                if flags & NETFLAG_EOM:
                    out.append((True, bytes(self.partial)))
                    self.partial = bytearray()
        self._pump()
        return out

    @property
    def silent_for(self) -> float:
        return time.monotonic() - self.last_recv

    def close(self) -> None:
        if self.addr:
            for _ in range(3):
                self.send_unreliable(bytes([2]))  # clc_disconnect
        self.sock.close()

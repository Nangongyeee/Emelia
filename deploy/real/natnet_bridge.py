#!/usr/bin/env python3
"""Forward Motive NatNet rigid-body frames to the G1 JSON mocap protocol.

This bridge intentionally uses only the Python standard library so it can run
on the Windows computer that hosts Motive.  Motive's NatNet orientation is
``qx, qy, qz, qw``; the G1 deployment protocol uses ``w, x, y, z``.

The bridge requests the model definition and frame stream over NatNet command
port 1510, listens on both NatNet sockets (Motive's unicast frames arrive on
the command socket), and forwards one JSON datagram per frame. It does not
send any robot command.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import logging
import select
import socket
import struct
import time
from typing import Iterable


NAT_CONNECT = 0
NAT_SERVERINFO = 1
NAT_REQUEST = 2
NAT_RESPONSE = 3
NAT_REQUEST_MODELDEF = 4
NAT_MODELDEF = 5
NAT_REQUEST_FRAMEOFDATA = 6
NAT_FRAMEOFDATA = 7
NAT_KEEPALIVE = 10


class NatNetError(RuntimeError):
    """Raised when a NatNet datagram is malformed or unsupported."""


class Reader:
    """Bounds-checked little-endian reader for NatNet payloads."""

    def __init__(self, data: bytes):
        self.data = memoryview(data)
        self.offset = 0

    def _read(self, fmt: str):
        size = struct.calcsize(fmt)
        if self.offset + size > len(self.data):
            raise NatNetError(
                f"truncated NatNet payload at {self.offset}; need {size} bytes"
            )
        values = struct.unpack_from(fmt, self.data, self.offset)
        self.offset += size
        return values

    def u16(self) -> int:
        return self._read("<H")[0]

    def u32(self) -> int:
        return self._read("<I")[0]

    def u64(self) -> int:
        return self._read("<Q")[0]

    def f32(self) -> float:
        return self._read("<f")[0]

    def f64(self) -> float:
        return self._read("<d")[0]

    def vec3(self) -> tuple[float, float, float]:
        return self._read("<3f")

    def vec4(self) -> tuple[float, float, float, float]:
        return self._read("<4f")

    def string(self) -> str:
        end = self.data[self.offset :].tobytes().find(b"\0")
        if end < 0:
            raise NatNetError(f"unterminated NatNet string at {self.offset}")
        raw = self.data[self.offset : self.offset + end].tobytes()
        self.offset += end + 1
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise NatNetError(f"invalid UTF-8 NatNet string at {self.offset}") from exc

    def fixed_string(self, size: int) -> str:
        raw = self._read(f"<{size}s")[0]
        try:
            return raw.split(b"\0", 1)[0].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise NatNetError(f"invalid UTF-8 fixed NatNet string at {self.offset}") from exc

    def skip(self, count: int) -> None:
        if count < 0 or self.offset + count > len(self.data):
            raise NatNetError(f"cannot skip {count} bytes at {self.offset}")
        self.offset += count

    @property
    def remaining(self) -> int:
        return len(self.data) - self.offset


@dataclass(frozen=True)
class Version:
    major: int
    minor: int = 0
    revision: int = 0
    build: int = 0

    @classmethod
    def from_bytes(cls, values: Iterable[int]) -> "Version":
        parts = list(values)
        parts += [0] * (4 - len(parts))
        return cls(*parts[:4])

    def at_least(self, major: int, minor: int = 0) -> bool:
        return (self.major, self.minor) >= (major, minor)

    def __str__(self) -> str:
        return f"{self.major}.{self.minor}.{self.revision}.{self.build}"


@dataclass(frozen=True)
class RigidBodyDescription:
    name: str
    id: int


@dataclass(frozen=True)
class RigidBodyFrame:
    id: int
    position: tuple[float, float, float]
    quaternion_xyzw: tuple[float, float, float, float]
    mean_error: float
    tracked: bool


@dataclass(frozen=True)
class Frame:
    number: int
    rigid_bodies: tuple[RigidBodyFrame, ...]
    timestamp: float | None = None


def split_packet(datagram: bytes) -> tuple[int, bytes]:
    if len(datagram) < 4:
        raise NatNetError("NatNet datagram is shorter than its 4-byte header")
    message_id, payload_size = struct.unpack_from("<HH", datagram, 0)
    payload = datagram[4:]
    if len(payload) != payload_size:
        raise NatNetError(
            f"NatNet payload size mismatch: header={payload_size}, actual={len(payload)}"
        )
    return message_id, payload


def parse_server_info(payload: bytes) -> tuple[str, Version, Version]:
    reader = Reader(payload)
    application = reader.fixed_string(256)
    server_version = Version.from_bytes(reader._read("<4B"))
    protocol_version = Version.from_bytes(reader._read("<4B"))
    return application, server_version, protocol_version


def _skip_marker_set_description(reader: Reader) -> None:
    reader.string()
    for _ in range(reader.u32()):
        reader.string()


def _parse_rigid_body_description(reader: Reader, protocol: Version) -> RigidBodyDescription:
    name = reader.string() if protocol.at_least(2) else ""
    body_id = reader.u32()
    reader.u32()  # parent id
    reader.vec3()  # parent-relative offset
    if protocol.at_least(4, 2):
        reader.vec4()  # rigid-body orientation was added in 4.2
    if protocol.at_least(3):
        marker_count = reader.u32()
        reader.skip(marker_count * 3 * 4)  # marker positions
        reader.skip(marker_count * 4)  # active labels
        if protocol.at_least(4):
            for _ in range(marker_count):
                reader.string()
    return RigidBodyDescription(name=name, id=body_id)


def _skip_force_plate_description(reader: Reader, protocol: Version) -> None:
    reader.u32()  # id
    reader.string()  # serial number
    reader.f32()  # width
    reader.f32()  # length
    reader.vec3()  # origin
    reader.skip(12 * 12 * 4)  # calibration matrix
    reader.skip(3 * 3 * 4)  # corners
    reader.u32()  # plate type
    reader.u32()  # channel data type
    for _ in range(reader.u32()):
        reader.string()


def _skip_device_description(reader: Reader, protocol: Version) -> None:
    reader.u32()  # id
    reader.string()  # name
    reader.string()  # serial number
    reader.u32()  # device type
    reader.u32()  # channel data type
    for _ in range(reader.u32()):
        reader.string()


def _skip_camera_description(reader: Reader, protocol: Version) -> None:
    reader.string()
    reader.vec3()
    reader.vec4()


def _skip_asset_description(reader: Reader, protocol: Version) -> None:
    reader.string()  # name
    reader.u32()  # asset type
    reader.u32()  # asset id
    for _ in range(reader.u32()):
        _parse_rigid_body_description(reader, protocol)
    for _ in range(reader.u32()):
        reader.string()  # marker name
        reader.u32()  # marker id
        reader.vec3()
        reader.f32()
        reader.u16()


def parse_modeldef(payload: bytes, protocol: Version) -> tuple[RigidBodyDescription, ...]:
    """Extract rigid-body names and IDs from a NatNet MODELDEF payload."""

    reader = Reader(payload)
    descriptions: list[RigidBodyDescription] = []
    for _ in range(reader.u32()):
        dataset_type = reader.u32()
        if protocol.at_least(4, 1):
            reader.u32()  # dataset byte size
        if dataset_type == 0:  # marker set
            _skip_marker_set_description(reader)
        elif dataset_type == 1:  # rigid body
            descriptions.append(_parse_rigid_body_description(reader, protocol))
        elif dataset_type == 2:  # skeleton
            reader.string()
            reader.u32()  # skeleton id
            for _ in range(reader.u32()):
                descriptions.append(_parse_rigid_body_description(reader, protocol))
        elif dataset_type == 3:  # force plate
            _skip_force_plate_description(reader, protocol)
        elif dataset_type == 4:  # device
            _skip_device_description(reader, protocol)
        elif dataset_type == 5:  # camera
            _skip_camera_description(reader, protocol)
        elif dataset_type == 6:  # asset
            _skip_asset_description(reader, protocol)
        else:
            raise NatNetError(f"unsupported MODELDEF dataset type {dataset_type}")
    return tuple(descriptions)


def _parse_rigid_body(reader: Reader, protocol: Version) -> RigidBodyFrame:
    body_id = reader.u32()
    position = reader.vec3()
    quaternion = reader.vec4()  # NatNet order: qx, qy, qz, qw
    if protocol.at_least(3):
        # Marker positions moved to MODELDEF in NatNet 3.0.
        pass
    else:
        marker_count = reader.u32()
        reader.skip(marker_count * 3 * 4)
        if protocol.at_least(2):
            reader.skip(marker_count * 4)  # marker IDs
            reader.skip(marker_count * 4)  # marker sizes
    mean_error = reader.f32() if protocol.at_least(2) else float("nan")
    params = reader.u16() if protocol.at_least(2, 6) else 1
    return RigidBodyFrame(
        id=body_id,
        position=position,
        quaternion_xyzw=quaternion,
        mean_error=mean_error,
        tracked=bool(params & 0x01),
    )


def parse_frame(payload: bytes, protocol: Version) -> Frame:
    """Parse enough of a NatNet FRAMEOFDATA payload to obtain rigid bodies."""

    reader = Reader(payload)
    frame_number = reader.u32()
    for _ in range(reader.u32()):  # marker sets
        reader.string()
        reader.skip(reader.u32() * 3 * 4)
    reader.skip(reader.u32() * 3 * 4)  # unlabeled markers
    rigid_bodies = tuple(
        _parse_rigid_body(reader, protocol) for _ in range(reader.u32())
    )

    # The suffix is after force plates/devices.  It is optional for the bridge;
    # when present, read the standard timestamp so it can be logged.
    timestamp = None
    try:
        if protocol.at_least(2, 1):
            for _ in range(reader.u32()):  # skeletons
                reader.u32()  # skeleton ID
                for _ in range(reader.u32()):
                    _parse_rigid_body(reader, protocol)
        if protocol.at_least(4, 1):
            for _ in range(reader.u32()):  # assets
                reader.u32()  # asset ID
                for _ in range(reader.u32()):
                    _parse_rigid_body(reader, protocol)
                for _ in range(reader.u32()):  # asset markers
                    reader.u32()
                    reader.vec3()
                    reader.f32()
                    reader.u16()
                    reader.f32()
        if protocol.at_least(2, 3):
            for _ in range(reader.u32()):  # labeled markers
                reader.u32()
                reader.vec3()
                reader.f32()
                if protocol.at_least(2, 6):
                    reader.u16()
                if protocol.at_least(3):
                    reader.f32()
        if protocol.at_least(2, 9):
            for _ in range(reader.u32()):  # force plates
                reader.u32()
                for _ in range(reader.u32()):
                    reader.skip(reader.u32() * 4)
        if protocol.at_least(2, 11):
            for _ in range(reader.u32()):  # devices
                reader.u32()
                for _ in range(reader.u32()):
                    reader.skip(reader.u32() * 4)
        reader.u32()  # timecode
        reader.u32()  # timecode subframe
        timestamp = reader.f64() if protocol.at_least(2, 7) else reader.f32()
    except NatNetError:
        # A valid frame can omit the suffix in a synthetic/minimal sender.  The
        # rigid bodies above are still sufficient for the deployment protocol.
        timestamp = None
    return Frame(frame_number, rigid_bodies, timestamp)


def _wxyz(quaternion_xyzw: tuple[float, float, float, float]) -> list[float]:
    x, y, z, w = quaternion_xyzw
    return [float(w), float(x), float(y), float(z)]


def _pose(body: RigidBodyFrame | None) -> dict:
    if body is None or not body.tracked:
        return {
            "tracked": False,
            "position_m": [0.0, 0.0, 0.0],
            "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
        }
    return {
        "tracked": True,
        "position_m": [float(v) for v in body.position],
        "quaternion_wxyz": _wxyz(body.quaternion_xyzw),
    }


def json_packet(
    frame: Frame,
    *,
    anchor_id: int,
    box_id: int,
    seq: int,
    timestamp_unix_s: float,
    goal_id: int | None = None,
) -> dict:
    bodies = {body.id: body for body in frame.rigid_bodies}
    pkt = {
        "version": 1,
        "seq": int(seq),
        "timestamp_unix_s": float(timestamp_unix_s),
        "anchor": _pose(bodies.get(anchor_id)),
        "box": _pose(bodies.get(box_id)),
        "natnet_frame_number": int(frame.number),
    }
    if goal_id is not None:
        pkt["goal"] = _pose(bodies.get(goal_id))
    return pkt


def _packet(message_id: int, payload: bytes = b"\0") -> bytes:
    if len(payload) > 0xFFFF:
        raise ValueError("NatNet payload exceeds the protocol header size")
    return struct.pack("<HH", message_id, len(payload)) + payload


class NatNetBridge:
    def __init__(
        self,
        *,
        server_ip: str,
        local_ip: str,
        command_port: int,
        data_port: int,
        destination: tuple[str, int],
        anchor_name: str,
        box_name: str,
        goal_name: str = "",
        timeout_s: float = 5.0,
        keepalive_interval_s: float = 0.5,
    ):
        self.server = (server_ip, command_port)
        self.local_ip = local_ip
        self.command_port = command_port
        self.data_port = data_port
        self.destination = destination
        self.anchor_name = anchor_name
        self.box_name = box_name
        self.goal_name = goal_name
        self.timeout_s = timeout_s
        self.keepalive_interval_s = keepalive_interval_s
        self.command: socket.socket | None = None
        self.data: socket.socket | None = None
        self.output: socket.socket | None = None
        self.protocol = Version(4, 0)
        self.anchor_id: int | None = None
        self.box_id: int | None = None
        self.goal_id: int | None = None
        self.seq = 0

    def _send_command(self, message_id: int, payload: bytes = b"\0") -> None:
        assert self.command is not None
        self.command.sendto(_packet(message_id, payload), self.server)

    def _receive_command_until(self, wanted: set[int], deadline: float) -> tuple[int, bytes]:
        assert self.command is not None
        while time.monotonic() < deadline:
            remaining = max(0.0, deadline - time.monotonic())
            ready, _, _ = select.select([self.command], [], [], min(0.2, remaining))
            if not ready:
                continue
            datagram, _ = self.command.recvfrom(65536)
            message_id, payload = split_packet(datagram)
            if message_id in wanted:
                return message_id, payload
        raise TimeoutError(f"NatNet did not send message {sorted(wanted)} before timeout")

    def connect(self) -> None:
        self.command = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.command.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.command.bind((self.local_ip, 0))
        self.data = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.data.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        # NatNet unicast sends frame data to the ephemeral port selected by
        # the client.  Match the official client and listen on all local
        # interfaces; the command socket remains pinned to ``local_ip``.
        self.data.bind(("", self.data_port))
        self.output = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        self._send_command(NAT_CONNECT, b"Ping\0")
        _, payload = self._receive_command_until({NAT_SERVERINFO}, time.monotonic() + self.timeout_s)
        application, server_version, self.protocol = parse_server_info(payload)
        logging.info("Motive=%s server=%s NatNet=%s", application, server_version, self.protocol)

        self._send_command(NAT_REQUEST_MODELDEF)
        model_message, model_payload = self._receive_command_until(
            {NAT_MODELDEF}, time.monotonic() + self.timeout_s
        )
        if model_message != NAT_MODELDEF:
            raise NatNetError(f"unexpected model-definition message {model_message}")
        definitions = parse_modeldef(model_payload, self.protocol)
        by_name = {description.name: description.id for description in definitions}
        logging.info("Motive rigid bodies: %s", ", ".join(f"{n}={i}" for n, i in by_name.items()))
        try:
            self.anchor_id = by_name[self.anchor_name]
            self.box_id = by_name[self.box_name]
            self.goal_id = by_name[self.goal_name] if self.goal_name else None
        except KeyError as exc:
            raise NatNetError(
                f"rigid body {exc.args[0]!r} not found; available names: {sorted(by_name)}"
            ) from exc
        self._send_command(NAT_REQUEST_FRAMEOFDATA)

    def run(self) -> None:
        if self.command is None or self.data is None or self.output is None:
            self.connect()
        assert self.data is not None and self.output is not None
        logging.info(
            "Forwarding %s/%s%s to %s:%d",
            self.anchor_name,
            self.box_name,
            f"/{self.goal_name}" if self.goal_name else "",
            self.destination[0],
            self.destination[1],
        )
        next_keepalive = time.monotonic()
        while True:
            now = time.monotonic()
            if self.command is not None and now >= next_keepalive:
                # Motive stops unicast frame delivery when the client does not
                # periodically prove that it is still listening.
                self._send_command(NAT_KEEPALIVE)
                next_keepalive = now + self.keepalive_interval_s
            wait_s = max(0.0, min(1.0, next_keepalive - time.monotonic()))
            # Motive's unicast stream delivers frames to the command socket
            # associated with the client, while multicast uses the data
            # socket. Listen on both so the bridge follows either mode.
            sockets = [self.data]
            if self.command is not None:
                sockets.append(self.command)
            ready, _, _ = select.select(sockets, [], [], wait_s)
            if not ready:
                if time.monotonic() >= next_keepalive:
                    continue
                logging.warning("no NatNet frame received for 1 second")
                continue
            datagram, _ = ready[0].recvfrom(65536)
            message_id, payload = split_packet(datagram)
            if message_id != NAT_FRAMEOFDATA:
                continue
            frame = parse_frame(payload, self.protocol)
            packet = json_packet(
                frame,
                anchor_id=self.anchor_id,
                box_id=self.box_id,
                goal_id=self.goal_id,
                seq=self.seq,
                timestamp_unix_s=time.time(),
            )
            self.seq += 1
            encoded = json.dumps(packet, separators=(",", ":"), allow_nan=False).encode("utf-8")
            self.output.sendto(encoded, self.destination)
            if self.seq == 1 or self.seq % 50 == 0:
                goal_info = f" goal_tracked={packet['goal']['tracked']}" if "goal" in packet else ""
                logging.info(
                    "frame=%d seq=%d anchor_tracked=%s box_tracked=%s%s",
                    frame.number,
                    self.seq - 1,
                    packet["anchor"]["tracked"],
                    packet["box"]["tracked"],
                    goal_info,
                )

    def close(self) -> None:
        for sock in (self.output, self.data, self.command):
            if sock is not None:
                sock.close()
        self.output = self.data = self.command = None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-ip", default="192.168.5.82", help="Motive command IP")
    parser.add_argument(
        "--local-ip",
        default="192.168.5.32",
        help="NIC receiving NatNet (use G1 IP when bridge runs on G1)",
    )
    parser.add_argument("--command-port", type=int, default=1510)
    parser.add_argument(
        "--data-port",
        type=int,
        default=0,
        help="NatNet data bind port; 0 lets the OS select the unicast port",
    )
    parser.add_argument(
        "--destination-ip",
        default="127.0.0.1",
        help="JSON destination; localhost when bridge runs on G1",
    )
    parser.add_argument("--destination-port", type=int, default=15150)
    parser.add_argument("--anchor-name", default="anchor")
    parser.add_argument("--box-name", default="RigidBody")
    parser.add_argument("--goal-name", default="", help="Optional Motive rigid body name for live goalpose")
    parser.add_argument("--timeout-s", type=float, default=5.0)
    parser.add_argument(
        "--keepalive-interval-s",
        type=float,
        default=0.5,
        help="Unicast NatNet keepalive interval",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    bridge = NatNetBridge(
        server_ip=args.server_ip,
        local_ip=args.local_ip,
        command_port=args.command_port,
        data_port=args.data_port,
        destination=(args.destination_ip, args.destination_port),
        anchor_name=args.anchor_name,
        box_name=args.box_name,
        goal_name=args.goal_name,
        timeout_s=args.timeout_s,
        keepalive_interval_s=args.keepalive_interval_s,
    )
    try:
        bridge.run()
    except KeyboardInterrupt:
        logging.info("stopped")
    finally:
        bridge.close()


if __name__ == "__main__":
    main()

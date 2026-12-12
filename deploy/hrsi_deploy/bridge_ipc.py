"""Socket-only client for the verified SONIC safety bridge.

The Python process never opens Unitree ``rt/lowcmd``.  The bridge is the sole
publisher of motor commands; this module only receives a mirrored LowState and
sends fixed-size, CRC-protected targets over local AF_UNIX datagrams.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import socket
import struct
import time
import zlib


MAGIC = b"OURG1IPC"
VERSION = 2
KIND_STATE = 1
KIND_TARGET = 2
JOINTS = 29
FLAG_VALID = 1 << 0
FLAG_ACTIVE_REQUEST = 1 << 1
HEADER = struct.Struct("<8sHHIQQII")
STATE_FLOATS = JOINTS * 5 + 10
STATE_PAYLOAD = struct.Struct("<IBBH" + "f" * STATE_FLOATS + "I" * JOINTS)
TARGET_PAYLOAD = struct.Struct("<Q" + "f" * (JOINTS * 5))
STATE_FRAME_BYTES = HEADER.size + STATE_PAYLOAD.size
TARGET_FRAME_BYTES = HEADER.size + TARGET_PAYLOAD.size


def _finite(values, count: int, name: str) -> tuple[float, ...]:
    result = tuple(float(value) for value in values)
    if len(result) != count or not all(math.isfinite(value) for value in result):
        raise ValueError(f"{name} must contain {count} finite values")
    return result


def _pack(kind: int, sequence: int, monotonic_ns: int, flags: int, payload: bytes) -> bytes:
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    return HEADER.pack(MAGIC, VERSION, kind, HEADER.size + len(payload),
                       int(sequence), int(monotonic_ns), crc, int(flags)) + payload


def _unpack(data: bytes, kind: int, payload_size: int):
    if len(data) != HEADER.size + payload_size:
        raise ValueError(f"bad IPC frame size {len(data)}")
    magic, version, actual_kind, frame_size, sequence, monotonic_ns, crc, flags = HEADER.unpack_from(data)
    if (magic, version, actual_kind, frame_size) != (MAGIC, VERSION, kind, len(data)):
        raise ValueError("IPC magic/version/kind/frame size mismatch")
    payload = data[HEADER.size:]
    if zlib.crc32(payload) & 0xFFFFFFFF != crc:
        raise ValueError("IPC payload CRC mismatch")
    return sequence, monotonic_ns, flags, payload


@dataclass(frozen=True)
class StateFrame:
    sequence: int
    monotonic_ns: int
    robot_tick: int
    mode_pr: int
    mode_machine: int
    q: tuple[float, ...]
    dq: tuple[float, ...]
    tau_est: tuple[float, ...]
    casing_temperature: tuple[float, ...]
    winding_temperature: tuple[float, ...]
    imu_quat_wxyz: tuple[float, ...]
    gyro: tuple[float, ...]
    accelerometer: tuple[float, ...]
    motor_fault: tuple[int, ...]
    flags: int = FLAG_VALID

    @classmethod
    def unpack(cls, data: bytes) -> "StateFrame":
        sequence, monotonic_ns, flags, payload = _unpack(data, KIND_STATE, STATE_PAYLOAD.size)
        values = STATE_PAYLOAD.unpack(payload)
        robot_tick, mode_pr, mode_machine = values[:3]
        floats = values[4:4 + STATE_FLOATS]
        cursor = 0
        q = tuple(floats[cursor:cursor + JOINTS]); cursor += JOINTS
        dq = tuple(floats[cursor:cursor + JOINTS]); cursor += JOINTS
        tau = tuple(floats[cursor:cursor + JOINTS]); cursor += JOINTS
        casing = tuple(floats[cursor:cursor + JOINTS]); cursor += JOINTS
        winding = tuple(floats[cursor:cursor + JOINTS]); cursor += JOINTS
        quat = tuple(floats[cursor:cursor + 4]); cursor += 4
        gyro = tuple(floats[cursor:cursor + 3]); cursor += 3
        accel = tuple(floats[cursor:cursor + 3])
        faults = tuple(int(value) for value in values[4 + STATE_FLOATS:])
        frame = cls(sequence, monotonic_ns, int(robot_tick), int(mode_pr), int(mode_machine),
                    q, dq, tau, casing, winding, quat, gyro, accel, faults, flags)
        _finite(frame.q, JOINTS, "q")
        _finite(frame.dq, JOINTS, "dq")
        _finite(frame.imu_quat_wxyz, 4, "imu_quat_wxyz")
        _finite(frame.gyro, 3, "gyro")
        if len(frame.motor_fault) != JOINTS:
            raise ValueError("motor_fault must contain 29 values")
        return frame


@dataclass(frozen=True)
class TargetFrame:
    sequence: int
    monotonic_ns: int
    source_state_sequence: int
    q_target: tuple[float, ...]
    kp: tuple[float, ...]
    kd: tuple[float, ...]
    dq_target: tuple[float, ...] = (0.0,) * JOINTS
    tau_ff: tuple[float, ...] = (0.0,) * JOINTS
    flags: int = FLAG_VALID | FLAG_ACTIVE_REQUEST

    def pack(self) -> bytes:
        groups = (_finite(self.q_target, JOINTS, "q_target"),
                  _finite(self.kp, JOINTS, "kp"),
                  _finite(self.kd, JOINTS, "kd"),
                  _finite(self.dq_target, JOINTS, "dq_target"),
                  _finite(self.tau_ff, JOINTS, "tau_ff"))
        payload = TARGET_PAYLOAD.pack(int(self.source_state_sequence), *sum(groups, ()))
        return _pack(KIND_TARGET, self.sequence, self.monotonic_ns, self.flags, payload)


class StateSocketReceiver:
    """Bind the bridge's state destination and retain the newest frame."""

    def __init__(self, path: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            self.path.unlink()
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.sock.bind(str(self.path))
        self.sock.setblocking(False)
        self.latest: StateFrame | None = None
        self.received_monotonic_ns = 0

    def poll_latest(self) -> StateFrame | None:
        while True:
            try:
                data = self.sock.recv(STATE_FRAME_BYTES + 1)
            except BlockingIOError:
                return self.latest
            frame = StateFrame.unpack(data)
            if self.latest is None or frame.sequence > self.latest.sequence:
                self.latest = frame
                self.received_monotonic_ns = time.monotonic_ns()

    def wait(self, timeout_s: float) -> StateFrame:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            frame = self.poll_latest()
            if frame is not None:
                return frame
            time.sleep(0.001)
        raise TimeoutError("no valid state frame from SONIC safety bridge")

    def close(self) -> None:
        self.sock.close()
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass


class TargetSocketSender:
    def __init__(self, path: str):
        self.path = str(path)
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.sequence = 0

    def send(self, state_sequence: int, q_target, kp, kd, *, active=True, tau_ff=(0.0,) * JOINTS) -> TargetFrame:
        self.sequence += 1
        flags = FLAG_VALID | (FLAG_ACTIVE_REQUEST if active else 0)
        frame = TargetFrame(self.sequence, time.monotonic_ns(), int(state_sequence),
                            tuple(q_target), tuple(kp), tuple(kd), tau_ff=tuple(tau_ff), flags=flags)
        self.sock.sendto(frame.pack(), self.path)
        return frame

    def close(self) -> None:
        self.sock.close()


def atomic_token(runtime: str | Path, name: str, value: str) -> None:
    directory = Path(runtime)
    temporary = directory / f".{name}.tmp"
    temporary.write_text(value.rstrip("\n") + "\n")
    temporary.replace(directory / name)


def bridge_stage(runtime: str | Path) -> str:
    return bridge_status(runtime).get("stage", "")


def bridge_status(runtime: str | Path) -> dict[str, str]:
    """Read the bridge's atomically replaced key/value status snapshot."""
    try:
        lines = (Path(runtime) / "bridge_status.txt").read_text().splitlines()
    except FileNotFoundError:
        return {}
    result = {}
    for line in lines:
        key, separator, value = line.partition("=")
        if separator and key:
            result[key] = value
    return result

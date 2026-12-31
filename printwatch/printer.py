"""The P1S over the local network: its status (MQTT, port 8883), its chamber camera
(port 6000), and Pause. The protocol is the one documented by the community at
https://github.com/Doridian/OpenBambuAPI.

The printer's certificate is its own, not one a computer knows, so it isn't checked: use
this on a network you trust.
"""
import json
import socket
import ssl
import struct
import threading
import time
from dataclasses import dataclass

PRINTING = 0  # stg_cur while it is really printing, not heating, homing or changing filament
STALE = 60  # s without a word from the printer before its last status isn't trusted


@dataclass(frozen=True)
class Printer:
    host: str
    serial: str
    access_code: str
    status_port: int = 8883
    camera_port: int = 6000


class PrinterTLS(ssl.SSLContext):
    """TLS as the printer wants it: the serial number as the server's name, and nothing
    newer than 1.2, as some firmware hangs on 1.3."""

    def __new__(cls, serial):
        c = super().__new__(cls, ssl.PROTOCOL_TLS_CLIENT)
        c.serial = serial
        return c

    def __init__(self, serial):
        self.check_hostname, self.verify_mode = False, ssl.CERT_NONE
        self.maximum_version = ssl.TLSVersion.TLSv1_2

    def wrap_socket(self, sock, **how):
        return super().wrap_socket(sock, **{**how, "server_hostname": self.serial})


def login(code):
    """The camera's login packet."""
    return struct.pack("<IIII32s32s", 0x40, 0x3000, 0, 0, b"bblp", code.encode("ascii"))


def read(conn, n):
    data = b""
    while len(data) < n:
        more = conn.recv(n - len(data))
        if not more:
            raise ConnectionError("the camera closed the connection (wrong access code, or "
                                  "two other programs are watching it?)")
        data += more
    return data


def connect_camera(p):
    """One connection to the camera: its stills as JPEG bytes, about one a second."""
    with socket.create_connection((p.host, p.camera_port), 10) as raw:
        with PrinterTLS(p.serial).wrap_socket(raw) as conn:
            conn.settimeout(20)
            conn.sendall(login(p.access_code))
            while True:
                size = struct.unpack("<I", read(conn, 16)[:4])[0]
                if not 0 < size < 4_000_000:
                    raise ConnectionError(f"not a still: {size} bytes")
                jpeg = read(conn, size)
                if jpeg[:2] == b"\xff\xd8" and jpeg[-2:] == b"\xff\xd9":
                    yield jpeg


@dataclass(frozen=True)
class Now:
    """What the printer last said, None where it hasn't yet."""
    layer: int = None
    layers: int = None
    state: str = None  # RUNNING, PAUSE, FINISH, FAILED, IDLE, PREPARE
    stage: int = None
    task: str = None
    fresh: bool = False


class Status:
    """What the printer last said about itself. It sends only what changed, so the pieces
    are put together here."""

    def __init__(self, p):
        import paho.mqtt.client as mqtt
        self.serial, self.lock, self.said, self.heard = p.serial, threading.Lock(), {}, 0.0
        self.connected, self.problem = False, None
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        self.client.username_pw_set("bblp", p.access_code)
        self.client.tls_set_context(PrinterTLS(p.serial))
        self.client.on_connect, self.client.on_message = self._connected, self._message
        self.client.on_disconnect = self._gone
        self.client.reconnect_delay_set(2, 30)
        self.client.connect_async(p.host, p.status_port, keepalive=30)
        self.client.loop_start()

    def _connected(self, client, _data, _flags, reason, _properties):
        self.connected = not reason.is_failure
        self.problem = f"refused: {reason}" if reason.is_failure else None
        if self.connected:
            client.subscribe(f"device/{self.serial}/report")
            # Everything, once: asking often slows a P1 down.
            self._send({"pushing": {"sequence_id": "0", "command": "pushall"}})

    def _gone(self, *_):
        self.connected = False

    def _send(self, what):
        return self.client.publish(f"device/{self.serial}/request", json.dumps(what), qos=1)

    def _message(self, _client, _data, message):
        try:
            said = json.loads(message.payload).get("print", {})
        except (ValueError, AttributeError):
            return
        with self.lock:
            self.said.update(said)
            self.heard = time.monotonic()

    def now(self):
        with self.lock:
            s, age = dict(self.said), time.monotonic() - self.heard
        return Now(s.get("layer_num"), s.get("total_layer_num"), s.get("gcode_state"),
                   s.get("stg_cur"), s.get("subtask_name"), bool(s) and age < STALE)

    def pause(self):
        """Press Pause. Recent firmware ignores this unless Developer Mode is on, so watch
        the state to see whether it worked."""
        self._send({"print": {"sequence_id": "0", "command": "pause", "param": ""}})

    def close(self):
        self.client.disconnect()
        self.client.loop_stop()


class Feed(threading.Thread):
    """The camera, read all the time so that no still waits in line: whoever asks gets the
    newest one, with what the printer said as it came. A still judged late would be held
    against a later layer."""

    def __init__(self, p, status, each=None):
        """each: called with every (still, Now), such as to record them."""
        super().__init__(daemon=True)
        self.p, self.status, self.each = p, status, each
        self.new, self.latest, self.over = threading.Condition(), None, threading.Event()

    def run(self):
        wait = 2
        while not self.over.is_set():
            try:
                for jpeg in connect_camera(self.p):
                    wait, item = 2, (jpeg, self.status.now())
                    if self.each:
                        self.each(*item)
                    with self.new:
                        self.latest = item
                        self.new.notify()
                    if self.over.is_set():
                        return
            except OSError as e:
                print(f"camera: {e}; trying again in {wait} s", flush=True)
                self.over.wait(wait)
                wait = min(30, wait * 2)

    def next(self, timeout=1.0):
        """The newest still not handed out yet, with its Now, or None if none came."""
        with self.new:
            if self.latest is None:
                self.new.wait(timeout)
            item, self.latest = self.latest, None
        return item


class Gate:
    """Lets through only stills taken while the bed is where the layer says it is."""

    def __init__(self):
        self.paused = None  # the layer of a pause: the bed stays low until the next one

    def open(self, state, stage, layer):
        if state == "PAUSE":
            self.paused = layer
        if state != "RUNNING" or stage not in (PRINTING, None) or not layer:
            return False
        if layer == self.paused:
            return False
        self.paused = None
        return True

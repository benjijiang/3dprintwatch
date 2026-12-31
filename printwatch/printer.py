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

PRINTING = 0  # stg_cur while it is really printing, not heating, homing or changing filament


def tls():
    c = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    c.check_hostname, c.verify_mode = False, ssl.CERT_NONE
    return c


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


def stills(host, code, port=6000):
    """The camera's stills as JPEG bytes, about one a second, reconnecting when it drops."""
    wait = 2
    while True:
        try:
            with socket.create_connection((host, port), 10) as raw:
                with tls().wrap_socket(raw, server_hostname=host) as conn:
                    conn.settimeout(20)
                    conn.sendall(login(code))
                    while True:
                        size = struct.unpack("<I", read(conn, 16)[:4])[0]
                        if not 0 < size < 4_000_000:
                            raise ConnectionError(f"not a still: {size} bytes")
                        jpeg = read(conn, size)
                        if jpeg[:2] == b"\xff\xd8" and jpeg[-2:] == b"\xff\xd9":
                            wait = 2
                            yield jpeg
        except OSError as e:
            print(f"camera: {e}; trying again in {wait} s", flush=True)
            time.sleep(wait)
            wait = min(60, wait * 2)


class Status:
    """What the printer last said about itself. It sends only what changed, so the pieces
    are put together here."""

    def __init__(self, host, serial, code, port=8883):
        import paho.mqtt.client as mqtt
        self.serial, self.lock, self.now = serial, threading.Lock(), {}
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        self.client.username_pw_set("bblp", code)
        self.client.tls_set_context(tls())
        self.client.on_connect, self.client.on_message = self._connected, self._message
        self.client.connect_async(host, port)
        self.client.loop_start()

    def _connected(self, client, _data, _flags, reason, _properties):
        if reason.is_failure:
            print(f"status: refused ({reason}); check the access code", flush=True)
            return
        client.subscribe(f"device/{self.serial}/report")
        # Everything, once: asking often slows a P1 down.
        self._send({"pushing": {"sequence_id": "0", "command": "pushall"}})

    def _send(self, what):
        return self.client.publish(f"device/{self.serial}/request", json.dumps(what), qos=1)

    def _message(self, _client, _data, message):
        try:
            said = json.loads(message.payload).get("print", {})
        except ValueError:
            return
        with self.lock:
            self.now.update(said)

    def get(self):
        """(layer, state, stage), None where not known yet."""
        with self.lock:
            return tuple(self.now.get(k) for k in ("layer_num", "gcode_state", "stg_cur"))

    def pause(self):
        """Press Pause. Recent firmware ignores this unless Developer Mode is on, so watch
        the state to see whether it worked."""
        self._send({"print": {"sequence_id": "0", "command": "pause", "param": ""}})


def judged(state, stage):
    """Whether the bed is where the layer says it is, so that a still can be judged."""
    return state == "RUNNING" and stage in (PRINTING, str(PRINTING), None)

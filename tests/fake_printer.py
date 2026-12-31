"""A stand-in for a P1S on this computer: its status port (a very small MQTT broker) and
its camera port, over TLS 1.2 only, with the login and the serial number checked."""
import json
import socket
import ssl
import struct
import subprocess
import threading
import time

from printwatch.printer import Printer, read

SERIAL, CODE = "01P00A000000001", "12345678"


def packet(kind, body):
    n, size = len(body), b""
    while True:
        n, digit = divmod(n, 128)
        size += bytes([digit | (0x80 if n else 0)])
        if not n:
            return bytes([kind]) + size + body


class FakePrinter:
    def __init__(self, folder, obeys_pause=True):
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2",
                        "-subj", f"/CN={SERIAL}", "-keyout", folder / "k", "-out", folder / "c"],
                       check=True, capture_output=True)
        self.context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        self.context.load_cert_chain(folder / "c", folder / "k")
        self.context.maximum_version = ssl.TLSVersion.TLSv1_2
        self.names, self.asked = [], []
        self.context.sni_callback = lambda _sock, name, _context: self.names.append(name)
        self.obeys_pause = obeys_pause
        self.state = dict(gcode_state="PREPARE", stg_cur=2, layer_num=0, total_layer_num=130,
                          subtask_name="test")
        self.still, self.number, self.clients = b"\xff\xd8\xff\xd9", 0, []
        self.lock = threading.Lock()
        ports = [self.serve(self.status), self.serve(self.camera)]
        self.printer = Printer("127.0.0.1", SERIAL, CODE, *ports)

    def serve(self, handle):
        server = socket.create_server(("127.0.0.1", 0))

        def accept():
            while True:
                raw, _ = server.accept()
                threading.Thread(target=self.guard, args=(handle, raw), daemon=True).start()
        threading.Thread(target=accept, daemon=True).start()
        return server.getsockname()[1]

    def guard(self, handle, raw):
        try:
            with self.context.wrap_socket(raw, server_side=True) as conn:
                handle(conn)
        except OSError:
            pass

    def set(self, **changes):
        """Change the state, and tell whoever listens only what changed, as a P1 does."""
        with self.lock:
            self.state.update(changes)
            for send in self.clients:
                send(changes)

    def show(self, jpeg):
        self.still, self.number = jpeg, self.number + 1

    def camera(self, conn):
        hello = read(conn, 80)
        if hello[:8] != struct.pack("<II", 0x40, 0x3000) or hello[48:].rstrip(b"\0") != CODE.encode():
            return  # a wrong code just closes the connection
        sent = -1
        while True:
            if sent != self.number:
                sent, jpeg = self.number, self.still
                conn.sendall(struct.pack("<IIII", len(jpeg), 0, 1, 0) + jpeg)
            time.sleep(0.02)

    def status(self, conn):
        def take():
            kind, size, shift = read(conn, 1)[0], 0, 0
            while True:
                b = read(conn, 1)[0]
                size, shift = size | (b & 127) << shift, shift + 7
                if b < 128:
                    return kind, read(conn, size) if size else b""

        text = lambda b, i: (b[i + 2:i + 2 + struct.unpack(">H", b[i:i + 2])[0]],
                             i + 2 + struct.unpack(">H", b[i:i + 2])[0])

        def send(changes):
            topic = f"device/{SERIAL}/report".encode()
            body = struct.pack(">H", len(topic)) + topic + json.dumps({"print": changes}).encode()
            conn.sendall(packet(0x30, body))
        listening = False
        try:
            while True:
                kind, body = take()
                if kind >> 4 == 1:  # CONNECT: protocol, level, flags, keepalive, then the login
                    _, i = text(body, 0)
                    _, i = text(body, i + 4)
                    user, i = text(body, i)
                    code, _ = text(body, i)
                    good = (user, code) == (b"bblp", CODE.encode())
                    conn.sendall(packet(0x20, bytes([0, 0 if good else 5])))
                    if not good:
                        return
                elif kind >> 4 == 8:  # SUBSCRIBE: another serial number's topic stays silent
                    listening = text(body, 2)[0] == f"device/{SERIAL}/report".encode()
                    conn.sendall(packet(0x90, body[:2] + b"\0"))
                    if listening:
                        with self.lock:
                            self.clients.append(send)
                elif kind >> 4 == 3:  # PUBLISH, with a packet number as it is QoS 1
                    _, i = text(body, 0)
                    conn.sendall(packet(0x40, body[i:i + 2]))
                    asked = json.loads(body[i + 2:])
                    self.asked.append(asked)
                    if "pushing" in asked and listening:
                        with self.lock:
                            send(self.state)
                    if asked.get("print", {}).get("command") == "pause" and self.obeys_pause:
                        self.set(gcode_state="PAUSE")
                elif kind >> 4 == 12:
                    conn.sendall(packet(0xD0, b""))
                elif kind >> 4 == 14:
                    return
        finally:
            with self.lock:
                if send in self.clients:
                    self.clients.remove(send)

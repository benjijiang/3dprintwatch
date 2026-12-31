"""python -m pytest tests   (about half a minute)"""
import csv
import shutil
import socket
import ssl
import struct
import subprocess
import sys
import threading
import zipfile

import cv2
import numpy as np
import pytest

import sim
from printwatch import __main__ as cli
from printwatch import gcode, printer
from printwatch.camera import Camera
from printwatch.measure import measure
from printwatch.watch import Watch

BOX = {1: (58.0, 72.0, 102.0, 108.0)}
CAM = Camera.load(sim.DATA / "p1s_camera.json")


def test_camera_matches_the_rows_published_for_it():
    g = np.arange(0, 257, 4.0)
    x, y = (a.ravel() for a in np.meshgrid(g, g))
    for z, row in ((0, 235), (20, 188)):
        uv = CAM.project(np.c_[x, y, np.full(len(x), float(z))])
        ok = ((uv >= 0) & (uv < (1280, 720))).all(1)
        assert abs(uv[ok, 1].min() - row) < 1


def test_pixels_and_plate_go_both_ways():
    p = np.array([[60, 90, -19], [200, 200, -19], [150, 40, -19]], float)
    assert np.allclose(CAM.to_plane(CAM.project(p), -19), p[:, :2], atol=1e-3)


def test_a_real_part_on_a_real_plate_lies_flat():
    """The box in the real still: every base point found, and no lift along it."""
    w = Watch(gcode.parse(sim.gcode({1: (55.0, 40.0, 65.0, 55.2)}, 100)), CAM)
    view = w.expected.views(94)[1]
    lift = measure(cv2.imread(str(sim.DATA / "p1s_real_still.jpg")), view, CAM).lift
    got = lift[np.isfinite(lift)]
    assert len(got) > 0.9 * view.base_seen.sum()
    assert np.percentile(got, 95) - np.percentile(got, 5) < 0.25


def test_gcode_arcs_objects_and_3mf(tmp_path):
    text = "\n".join(["G90", "M83", "; Z_HEIGHT: 0.2", "; layer num/total_layer_count: 1/1",
                      "; printing object disc.stl id:7 copy 0",
                      "; start printing object, unique label id: 7", "; FEATURE: Outer wall",
                      "G1 X110 Y100 Z0.2", "G3 X90 Y100 I-10 J0 E1", "G3 X110 Y100 I10 J0 E1",
                      "; FEATURE: Sparse infill", "G1 X90 Y100 E1"])
    with zipfile.ZipFile(tmp_path / "a.gcode.3mf", "w") as z:
        z.writestr("Metadata/plate_1.gcode", text)
    job = gcode.load(tmp_path / "a.gcode.3mf")
    assert job.names == {7: "disc.stl"}
    assert np.allclose(np.hypot(*(job.seg[:, :2] - 100).T), 10, atol=0.01)  # no infill
    assert abs(np.hypot(*(job.seg[:, 2:] - job.seg[:, :2]).T).sum() - 62.8) < 0.1


@pytest.mark.parametrize("bend, fault", [(None, None), (sim.curl("lf", 2.0, 30), "curling"),
                                         (sim.tip(5, "y"), "leaning")])
def test_faults(bend, fault):
    s, said = sim.Scene(3), []
    w = Watch(gcode.parse(sim.gcode(BOX, 130)), s.fitted)
    for n in range(32):
        layer = 80 + n // 2
        bends = {1: bend} if bend and n >= 14 else None
        for r in w.add(s.shot(BOX, (layer - 1) * sim.LAYER, bends), layer):
            assert not (r.fault and n < 14), r
            said += [r.fault] if r.new else []
    assert said[:1] == ([fault] if fault else [])


def test_a_missing_part_is_down_and_a_lowered_bed_is_not():
    for gone in (True, False):
        s, said, skipped = sim.Scene(2), [], 0
        w = Watch(gcode.parse(sim.gcode(BOX, 130)), s.fitted)
        for n in range(34):
            layer, late = 85 + n // 4, n >= 12
            h = (layer - 1) * sim.LAYER
            # A filament change drops the bed, and the part on it, by 2.6 mm.
            sink = lambda p, box, _: np.c_[p[:, :2], np.minimum(p[:, 2], -2.6)]
            if late and not gone:
                still = s.shot(BOX, h + 2.6, {1: sink}, toolhead=False)
            else:
                still = s.shot(BOX, h, gone=[1] if late else [])
            reports = w.add(still, layer)
            skipped += not reports
            said += [r.fault for r in reports if r.new]
        assert ("down" in said, skipped > 15) == (gone, not gone), (gone, said, skipped)


@pytest.mark.skipif(not shutil.which("openssl"), reason="needs openssl for a certificate")
def test_camera_protocol(tmp_path):
    """A stand-in for the printer's camera port."""
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2",
                    "-subj", "/CN=test", "-keyout", tmp_path / "k", "-out", tmp_path / "c"],
                   check=True, capture_output=True)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(tmp_path / "c", tmp_path / "k")
    server, seen = socket.create_server(("127.0.0.1", 0)), []
    jpeg = b"\xff\xd8" + bytes(9000) + b"\xff\xd9"

    def serve():
        conn, _ = server.accept()
        with context.wrap_socket(conn, server_side=True) as tls:
            seen.append(printer.read(tls, 80))
            for _ in range(2):
                tls.sendall(struct.pack("<IIII", len(jpeg), 0, 1, 0) + jpeg)
    threading.Thread(target=serve, daemon=True).start()
    feed = printer.stills("127.0.0.1", "12345678", server.getsockname()[1])
    assert next(feed) == jpeg and next(feed) == jpeg
    assert seen[0][:16] == struct.pack("<IIII", 0x40, 0x3000, 0, 0)
    assert seen[0][16:48].rstrip(b"\0") == b"bblp" and seen[0][48:].rstrip(b"\0") == b"12345678"


def test_only_real_printing_is_judged():
    assert printer.judged("RUNNING", 0)
    assert not printer.judged("PAUSE", 0) and not printer.judged("RUNNING", 4)


def test_replay_writes_a_picture(tmp_path, monkeypatch, capsys):
    s = sim.Scene(5)
    (tmp_path / "rec").mkdir()
    (tmp_path / "job.gcode").write_text(sim.gcode(BOX, 130))
    with open(tmp_path / "rec" / "frames.csv", "w", newline="") as f:
        rows = csv.writer(f)
        rows.writerow(("file", "time", "layer", "state", "stage"))
        for n in range(34):
            layer = 90 + n // 2
            bends = {1: sim.curl("lf", 2.5, 30)} if n >= 14 else None
            cv2.imwrite(str(tmp_path / "rec" / f"{n:03d}.jpg"),
                        s.shot(BOX, (layer - 1) * sim.LAYER, bends))
            rows.writerow((f"{n:03d}.jpg", n, layer, "RUNNING", 0))
    monkeypatch.setattr(sys, "argv", ["printwatch", "replay", str(tmp_path / "job.gcode"),
                                      str(tmp_path / "rec"), "--alerts", str(tmp_path / "alerts"),
                                      "--camera", str(sim.DATA / "p1s_camera.json")])
    cli.main()
    assert "base lifted" in capsys.readouterr().out
    assert list((tmp_path / "alerts").glob("*curling.jpg"))

# printwatch

Watches a Bambu Lab P1S print through its own chamber camera, and compares every still with
what the G-code says should be there.

| Fault | How it is seen |
|---|---|
| Corner curling | The base edge rises off the plate in one place while the rest stays down. Reported in mm, with X and Y. |
| Tipping, shifting | The part's side edges have turned or moved. |
| Fallen or knocked off | The part's outline is gone. |
| Noodles, debris | Filament-colored patches stay on the plate where the G-code put nothing. |

## Why this works on a P1S

The bed drops and the nozzle stays at one height, so the layer being printed is always at the
same place in the picture. One camera model then fits every layer of every print.

The nozzle isn't detected. It doesn't need to be: it never goes below the layer being printed,
so geometry says which spots it *could* hide, and a median over 15 stills removes it from the
rest.

## Run it on your printer

You need Python 3.11 or later, on a computer on the same network as the printer. These commands
are for Windows PowerShell; on macOS or Linux, write `.venv/bin/python` for
`.venv\Scripts\python`, and `python3` for `py`.

```powershell
py -m venv .venv
```

```powershell
.venv\Scripts\python -m pip install -r requirements.txt
```

1. **Connect.** The first time, this asks for the printer's IP address, access code and serial
   number, then tries each connection and says what is wrong. It leaves a picture in
   `check.jpg`. Close other live views (Bambu Studio, Home Assistant) first: the camera serves
   only two at once.

   ```powershell
   .venv\Scripts\python -m printwatch check
   ```

2. **Export the sliced file** from Bambu Studio (*File > Export > Export plate sliced file*) into
   this folder, as `job.gcode.3mf`. Then start that same print, without slicing it again.
3. **Watch it.**

   ```powershell
   .venv\Scripts\python -m printwatch watch job.gcode.3mf --record recordings\first
   ```

   It judges nothing until the print is 3 mm tall. From then on, it prints a line of numbers
   every minute, keeps the newest view in `alerts\live.jpg`, and saves a picture of any fault.
4. **Look at `alerts\live.jpg`.** The outline should sit on the part, within about 15 px. If it
   is further off, alarms and silence both mean nothing: fit your own camera (below).

Watching never moves or pauses the printer unless you add `--pause`, which presses Pause when a
part is down or leaning. Recent firmware accepts that only in Developer Mode, and **it has never
been tried on a real printer.**

A recording can be judged again later, after changing a threshold or the camera:

```powershell
.venv\Scripts\python -m printwatch replay job.gcode.3mf recordings\first
```

## Fitting your own camera

`testdata/p1s_camera.json` is another owner's P1S. The project it comes from,
[3d-print-monitor](https://github.com/kdmukAI-bot/3d-print-monitor), has a calibration print
and a fitting tool (about 1.5 hours of printer time, Developer Mode needed). Its `camera.json`
works here as it is: pass it with `--camera`.

## How well it works

**It has not been run on a real failure or a live printer yet.** These numbers are from
simulated parts drawn on a real P1S photo, with camera misfit, noise, JPEG and a moving
toolhead added (`tests/evaluate.py`, 4 runs a case, about 12 minutes):

| Case | Caught |
|---|---|
| Clean prints: white, red, gray, black, near, far, two parts, worse camera fit | 0 false alarms in 28 runs |
| Corner up 1.5 mm or more: front-left, front-right, back-left | every run |
| Corner up 1 mm | 1 of 4 (reads 0.75 mm, just under the 0.8 mm threshold) |
| Corner up 0.5 mm | 0 of 4 |
| Tipped 2 or 4 degrees, moved 2 or 4 mm, knocked off | every run, though 4 mm of shift mostly reads as "stray filament" |
| Noodles in the open, 20 mm across; 40 mm partly behind a part | every run |
| Back-right corner up 3 mm | 0 of 4: hidden behind the part |
| Black filament, corner up 1.5 mm | 0 of 4: the gap is as dark as the part |
| Noodles 20 mm across, behind the part | 0 of 4 |

An alarm comes 9 to 14 stills after a fault, so about 10 to 20 seconds.

On the real photo itself, the base of a real part was found at every point in view, flat to
within 0.1 mm.

## What it can't see

- **The back-right corner** of a part, as the camera sits front-left: the part itself hides it.
- **Black filament curling.** The gap under the corner is as dark as the plastic.
- **Anything in the first 3 mm**, where the toolhead hides nearly everything.
- **Noodles behind a part**, or while the filament is close to the plate's color.
- **A slow start.** It needs 10 stills before it says anything, and 5 in a row to report.

## Files

| File | What it does |
|---|---|
| `printwatch/gcode.py` | Outer walls and brim of each object, by layer |
| `printwatch/camera.py` | The camera's position and fisheye lens |
| `printwatch/expect.py` | The outline each part should show |
| `printwatch/measure.py` | How far each edge is from there |
| `printwatch/noodles.py` | Filament where none should be |
| `printwatch/watch.py` | Turns the numbers into a diagnosis; the thresholds are at the top |
| `printwatch/printer.py` | Status, camera and Pause over the local network |
| `printwatch/__main__.py` | The commands |
| `tests/fake_printer.py` | A stand-in for the printer, to rehearse a live print |
| `tests/evaluate.py` | The table above |
| `feasibility.py` | Pixels per mm of corner lift across the bed, with no packages needed |

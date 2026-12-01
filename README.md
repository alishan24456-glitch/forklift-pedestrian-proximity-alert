# Forklift–Pedestrian Proximity Alert

**Mixed-traffic safety for warehouses: a moving forklift raises an
alert when a person on foot gets too close.**

A fixed camera watches a warehouse aisle where a forklift and people
on foot share the same space. YOLOv8n (OpenCV DNN — no torch /
ultralytics at run time) detects people (COCO class 0) and vehicles
(COCO class 7, "truck" — there is no forklift class in COCO, and on
the demo clip the forklift reads as a truck; see the limits below).
A vehicle track only counts as a **FORKLIFT** once it has shown
sustained, straight movement — a parked vehicle never raises an
alert. For every person–forklift pair the system measures the gap in
metres with a documented pinhole calibration (a person's height is
taken as 1.7 m, so px-per-metre at that person's depth is
`person_box_height_px / 1.7`; the gap is the distance between the
two ground contact points — the person's foot point and the
forklift's foot point — divided by that scale):

- **SAFE** — gap > 3.0 m;
- **CAUTION** — gap ≤ 3.0 m (amber ring + board entry + event);
- **DANGER** — gap ≤ 1.5 m (red ring + banner + event, logged as a
  NEAR MISS).

Each radius has its own 0.5 s confirmation clock, so a single noisy
frame can never alert. The board shows people and forklifts now,
the nearest gap, total CAUTION / DANGER events and seconds in each
state. The event log (`output_events.log`) records every forklift
confirmation, CAUTION / DANGER entry and exit with timestamps; the
counters (`output_summary.txt`) summarise the run.

A camera-motion guard subtracts the frame's median optical-flow
vector from every track position, so a slow camera pan cannot make
a parked vehicle look like a moving forklift. A straightness guard
( net displacement ÷ path length over the last second ) rejects
box-alternation: a parked lorry's YOLO box jumps between cab /
trailer / whole-vehicle readings, which looks like fast motion but
bounces back and forth instead of travelling in one direction.

## Demo (real footage — this is the delivered demo)

Free-license Pexels footage of a warehouse aisle (video 6079421,
25.2 s, single pass — no loop), processed by this code in real mode.
An orange Toyota forklift drives down the aisle toward the camera
while a worker stands at the side of the aisle and the driver rides
the machine; a second person is visible in the far background.

- 25.2 s, 755 frames, 252 tracker updates (detection every 3rd
  frame)
- 288 person detections (summed), 214 vehicle detections (summed),
  12 person tracks, 3 vehicle tracks
- **1 forklift confirmed** (net displacement 36 px in 1.1 s,
  straightness 0.61), at 5.5 s
- **4 CAUTION events**, **1 DANGER event**, 13.1 s in CAUTION,
  0.8 s in DANGER, nearest gap **0.28 m**, first DANGER at 24.4 s,
  final alert DANGER (the clip ends as the forklift passes close to
  the camera)
- The worker at the aisle side holds CAUTION (1.8–2.3 m) for most
  of the pass; the driver, tracked as a person, reads ~6 m from the
  forklift's foot point and stays SAFE

Honest limits: the gap is a 2D pinhole estimate, not a surveyed
measurement — a person standing beside the aisle at a different
depth reads closer than they are, and the 0.8 s DANGER at the end
is the closest approach of the aisle-side worker, not a person
crossing in front of the machine. Track counts are segments, not
distinct people: the pedestrian's track fragments as the forklift
passes in front of them, so one real person becomes several track
IDs. COCO has no forklift class, so "truck" is the proxy — any
large vehicle in view would be tested the same way, and only a
moving one confirms. The clip's first forklift confirmation is
slow (5.5 s) because the machine is small and far away at the
start.

## Simulation (internal logic check only — NOT the demo)

`--simulate` renders a warehouse aisle: an orange forklift drives
back and forth while blue figures walk the floor. Workers crossing
directly in front of the moving forklift produce DANGER (nearest
gap 0.00 m), one crossing passes through CAUTION (~2.0 m) on the
way in, and a far-lane walker stays SAFE. The simulation's
forklift source finds the orange machine and its person source
finds the blue figures with colour masks — the proximity, state
and logging logic are the exact same code as real mode, and the
detector never sees the simulation's ground truth.

- 30 s, 900 frames, 2,079 person detections (summed), 691 vehicle
  detections (summed), 4 person tracks, 6 vehicle tracks
- 5 forklifts confirmed, **1 CAUTION event**, **3 DANGER events**,
  1.0 s in CAUTION, 1.5 s in DANGER, nearest gap **0.00 m**, first
  DANGER at 13.7 s, final alert SAFE

Verification found and fixed four real bugs in this order: (1) the
simulation's grey racking boxes fell inside the blue person-mask
range and produced false persons — recolored; (2) the forklift's
own operator read as a person inside the machine and fired a
0.0 m DANGER — the gap is now foot-point to foot-point, so the
driver reads as a person at a safe distance; (3) a parked lorry's
alternating truck boxes faked net displacement and confirmed as
eleven "forklifts" — the confirmation now also requires
straightness (net ÷ path ≥ 0.6) and IoU-gated vehicle matching;
(4) a box-edge gap read 0 m for anyone standing beside the
forklift, because YOLO's loose truck box covers them — see the
gap definition above. The first real-footage candidate (an outdoor
loading yard, Pexels 32838797) was rejected for exactly this
reason: its parked lorry kept confirming as a moving forklift.

## How it works

1. YOLOv8n (ONNX, shipped as `yolov8n.onnx`, 12.8 MB) detects
   people and vehicles, tiled 2× so small people are still found;
   a centroid tracker (foot point, 50 px match radius for people,
   90 px + IoU ≥ 0.25 for vehicles, 15 missed rounds) follows them.
2. A vehicle track confirms as a FORKLIFT only after ≥ 30 px net
   corrected displacement in ≥ 1.0 s with straightness ≥ 0.6 —
   corrected means the camera's median optical-flow drift is
   subtracted first.
3. For each person–forklift pair, the gap in metres is the
   foot-point to foot-point pixel distance divided by the person's
   px-per-metre scale (box height / 1.7 m).
4. A pair entering a radius starts a 0.5 s confirmation clock; the
   banner shows the worst confirmed pair and holds for 1 s after
   the area clears so it never flickers.

This is a prototype safety monitor, NOT a certified safety system:
it watches one camera view, it cannot see occluded people, and its
gaps are 2D estimates. A real deployment would calibrate the scale
per camera and use a depth sensor for the gap.

## Run it

```bash
pip install -r requirements.txt
python forklift_pedestrian_proximity.py           # opens a file picker
python forklift_pedestrian_proximity.py --source yard.mp4
python forklift_pedestrian_proximity.py --source 0   # webcam
python forklift_pedestrian_proximity.py --simulate --max-seconds 30 --no-display
```

Press Q to quit. The video is written to `output.mp4`, the event log
to `output_events.log` and the counters to `output_summary.txt`.

Tune `CAUTION_M` / `DANGER_M` (default 3.0 m / 1.5 m) and
`CONFIRM_S` (default 0.5 s) in the script to match your own site's
safety rules.

## Files

- `forklift_pedestrian_proximity.py` — the whole project
- `yolov8n.onnx` — YOLOv8n weights (12.8 MB, ships in this folder;
  auto-exported from `yolov8n.pt` with Ultralytics if missing)
- `requirements.txt`, `.gitignore`

Author: Abdul Hanan — Computer Vision & AI Developer

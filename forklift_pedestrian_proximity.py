#!/usr/bin/env python3
"""
Forklift-Pedestrian Proximity Alert -- warehouse mixed-traffic safety
=====================================================================

A fixed camera watches a warehouse yard / aisle where forklifts and
people on foot share the same space. YOLOv8n (OpenCV DNN, no torch /
ultralytics at run time) detects people (COCO class 0) and vehicles
(COCO class 7, "truck" -- there is no forklift class in COCO, and on
the demo clip the forklift reads as a truck; see README). A vehicle
track only counts as a FORKLIFT once it has shown sustained movement
-- a parked lorry or a stationary machine never raises an alert.

For every person-forklift pair the system measures the gap in metres
with a documented pinhole calibration: a person's height is taken as
1.7 m, so px-per-metre at that person's depth is
``person_box_height_px / 1.7`` and the gap is the distance between
the two ground contact points -- the person's foot point and the
forklift's foot point (centre of its bottom edge) -- divided by that
scale. The gap is an estimate under documented assumptions, not a
surveyed measurement (see README).

Pair states, confirmed after 0.5 s inside the radius so a single
noisy frame can never alert:

* SAFE     -- gap > 3.0 m;
* CAUTION  -- gap <= 3.0 m (amber ring + board entry + event);
* DANGER   -- gap <= 1.5 m (red ring + banner + event).

A camera-motion guard subtracts the frame's median optical-flow
vector from every track velocity, so a slow camera pan cannot make
a parked vehicle look like a moving forklift. The banner shows the
worst confirmed pair; a timestamped near-miss log records every
CAUTION / DANGER entry and exit plus a per-shift count.

Weights: ``yolov8n.onnx`` next to this script (12.8 MB, ships in this
folder). If it is missing, the script tries to export it from
``yolov8n.pt`` with Ultralytics (downloading the .pt if needed) and
otherwise exits with instructions.

Simulation mode (``--simulate``) renders a warehouse aisle: an orange
forklift drives back and forth while blue figures walk the floor.
Workers crossing directly in front of the moving forklift produce
DANGER (nearest gap ~0 m), one crossing passes through CAUTION
(~2.0 m) on the way in, and a far-lane walker stays SAFE. The
simulation's forklift source finds the orange machine and its
person source finds the blue figures with colour masks -- the
proximity, state and logging logic are the exact same code as real
mode, and the detector never sees the simulation's ground truth.
Simulation is an internal logic check; the delivered demo is real
footage (see README).

Examples
--------
    python forklift_pedestrian_proximity.py                 (opens a file picker)
    python forklift_pedestrian_proximity.py --source pick   (same picker, explicit)
    python forklift_pedestrian_proximity.py --source yard.mp4
    python forklift_pedestrian_proximity.py --source 0      (webcam)
    python forklift_pedestrian_proximity.py --simulate --max-seconds 30 --no-display

Press Q to quit. The video is written to ``output.mp4``, the
timestamped event log to ``output_events.log`` and the final counters
to ``output_summary.txt`` next to it.

Author: Abdul Hanan -- Computer Vision & AI Developer
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
import urllib.request

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Layout (the output video is always 1280x720)
# ---------------------------------------------------------------------------
W, H = 1280, 720
TITLE_H = 46
PANEL_H = 150                     # stats panel at the bottom
VIDEO_W, VIDEO_H = W, H - TITLE_H - PANEL_H
BG = (24, 26, 32)
PANEL_BG = (32, 35, 46)
WHITE = (255, 255, 255)
GREY = (160, 166, 178)
GREEN = (90, 200, 90)
AMBER = (60, 170, 255)
RED = (60, 60, 235)
YELLOW = (0, 210, 235)
ORANGE = (0, 140, 255)
BLUE = (220, 160, 60)

# ---------------------------------------------------------------------------
# Detection + proximity tuning
# ---------------------------------------------------------------------------
DET_W, DET_H = 1280, 720          # detection runs on this frame size
DETECT_EVERY = 3                  # run YOLO every 3rd frame (10 fps)
CONF_PERSON = 0.45
CONF_VEHICLE = 0.40
NMS_THRESH = 0.45
TILES = [(0, 704), (576, 704)]    # (x0, width); y band 40..680
TILE_Y0, TILE_Y1 = 40, 680
MATCH_DIST_PERSON = 50            # px, centroid match radius
MATCH_DIST_VEHICLE = 90
MAX_MISSED = 15                   # detection rounds before a track drops
PT_URL = ("https://github.com/ultralytics/assets/releases/"
          "download/v8.2.0/yolov8n.pt")

# Proximity radii (metres) and confirmation. A pair must sit inside a
# radius for CONFIRM_S before it counts -- one noisy frame never alerts.
CAUTION_M = 3.0
DANGER_M = 1.5
CONFIRM_S = 0.5
ALERT_HOLD_S = 1.0
# A vehicle track becomes a FORKLIFT only after sustained corrected
# movement: a parked lorry must never alert. Corrected = camera-motion
# subtracted (see the flow guard in the tracker). The test is NET
# displacement over the last 1 s, not instantaneous speed -- a parked
# vehicle's YOLO box jumps between the cab / trailer / whole-vehicle
# readings at 250-360 px/s, but its net displacement stays ~0.
# A second guard is straightness: the lorry's alternate boxes overlap
# heavily (IoU ~0.7), so they still merge into one track whose foot
# point BOUNCES between the two readings -- its path length is far
# larger than its net displacement, while a truly moving forklift
# travels in one direction (net/path ~1).
FORKLIFT_MIN_DISP_PX = 30.0
FORKLIFT_MIN_MOVE_S = 1.0
FORKLIFT_MIN_STRAIGHT = 0.6
# A forklift candidate's box must look like a forklift, not a lorry:
# the curtain-side trailer reads as "truck" too, at 600-1100 px wide
# with a ~3:1 aspect. The demo forklift is 120-450 px wide, aspect
# ~0.8-1.2 (up to ~2.3 tall when the mast is included).
FORKLIFT_MAX_W_FRAC = 0.60
FORKLIFT_MAX_H_FRAC = 0.65
FORKLIFT_MAX_ASPECT = 1.8     # w / h
FORKLIFT_MAX_TALL = 2.5        # h / w
# Documented calibration: a person is taken as 1.7 m tall, a forklift
# as 2.2 m tall; px-per-metre follows from the box height.
PERSON_H_M = 1.7
FORKLIFT_H_M = 2.2


# ---------------------------------------------------------------------------
# Detectors -- real mode (YOLOv8 via OpenCV DNN) and simulation
# (colour masks). Both return boxes in detection-frame coordinates:
# [x, y, w, h, conf, kind] where kind is "person" or "forklift".
# ---------------------------------------------------------------------------
def ensure_weights(path):
    """Return a usable yolov8n.onnx path, exporting it if needed."""
    if os.path.exists(path):
        return path
    print(f"Weights not found at {path}; trying Ultralytics export ...")
    try:
        from ultralytics import YOLO
        pt = os.path.join(os.path.dirname(path) or ".", "yolov8n.pt")
        if not os.path.exists(pt):
            print("Downloading yolov8n.pt ...")
            urllib.request.urlretrieve(PT_URL, pt)
        print("Exporting yolov8n.pt -> yolov8n.onnx (one-time) ...")
        YOLO(pt).export(format="onnx", imgsz=640)
        exported = os.path.join(os.path.dirname(pt) or ".", "yolov8n.onnx")
        if os.path.exists(exported) and exported != path:
            os.replace(exported, path)
        return path
    except Exception as exc:  # noqa: BLE001 - report and stop cleanly
        print(f"Could not obtain weights: {exc}")
        print("Download yolov8n.onnx and place it next to this script, or")
        print("install ultralytics (`pip install ultralytics`) and re-run.")
        sys.exit(1)


class YoloDetector:
    """YOLOv8n person + vehicle detection through OpenCV DNN, tiled."""

    def __init__(self, weights_path):
        self.net = cv2.dnn.readNetFromONNX(ensure_weights(weights_path))

    def _tile(self, frame, x0, tw):
        tile = frame[TILE_Y0:TILE_Y1, x0:x0 + tw]
        blob = cv2.dnn.blobFromImage(tile, 1 / 255.0, (640, 640),
                                     swapRB=True, crop=False)
        self.net.setInput(blob)
        out = self.net.forward()[0].T  # [8400, 84]: cx cy w h + 80 scores
        scores = out[:, 4:].max(axis=1)
        classes = out[:, 4:].argmax(axis=1)
        th, tww = tile.shape[:2]
        boxes = []
        for (cx, cy, bw, bh), s, c in zip(out[:, :4], scores, classes):
            if c == 0 and s > CONF_PERSON:
                kind = "person"
            elif c == 7 and s > CONF_VEHICLE:
                kind = "forklift"   # COCO has no forklift class; a
                # forklift reads as "truck" (measured on the demo clip)
            else:
                continue
            x = x0 + (cx - bw / 2) * tww / 640
            y = TILE_Y0 + (cy - bh / 2) * th / 640
            boxes.append([float(x), float(y), float(bw * tww / 640),
                          float(bh * th / 640), float(s), kind])
        return boxes

    def detect(self, frame):
        """frame is a DET_W x DET_H image; returns boxes with kind."""
        boxes = []
        for x0, tw in TILES:
            boxes.extend(self._tile(frame, x0, tw))
        if not boxes:
            return []
        # NMS per kind so a person box never suppresses a forklift box.
        out = []
        for kind in ("person", "forklift"):
            ks = [b for b in boxes if b[5] == kind]
            if not ks:
                continue
            idx = cv2.dnn.NMSBoxes([b[:4] for b in ks],
                                   [b[4] for b in ks],
                                   CONF_PERSON if kind == "person"
                                   else CONF_VEHICLE, NMS_THRESH)
            out.extend([ks[int(i)] for i in idx.flatten()] if len(idx)
                       else [])
        return out


def sim_boxes(frame):
    """Colour-blob sources for the rendered warehouse aisle.

    Forklift bodies are drawn orange, figures blue -- both found from
    the rendered pixels only, never from the simulation's ground truth.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    boxes = []

    def _blobs(lo, hi, min_area, kind):
        mask = cv2.inRange(hsv, np.array(lo), np.array(hi))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            if cv2.contourArea(c) < min_area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            boxes.append([float(x), float(y), float(w), float(h), 1.0,
                          kind])

    # Orange forklift body (BGR 0,140,255 -> HSV hue ~19).
    _blobs([10, 120, 120], [28, 255, 255], 1500, "forklift")
    # Blue figures (BGR 255,130,30 -> HSV hue ~105).
    _blobs([95, 120, 80], [115, 255, 255], 400, "person")
    return boxes


# ---------------------------------------------------------------------------
# Proximity tracker -- centroid tracking + per-pair gap states
# ---------------------------------------------------------------------------
class ProximityTracker:
    """Tracks people and vehicles, times forklift-pedestrian gaps."""

    def __init__(self):
        self.persons = {}
        self.vehicles = {}
        self.next_person = 1
        self.next_vehicle = 1
        self.frames = 0
        self.video_frames = 0
        self.events = []
        self.person_detections = 0
        self.vehicle_detections = 0
        self.forklifts_confirmed = 0
        self.caution_events = 0
        self.danger_events = 0
        self.caution_seconds = 0.0
        self.danger_seconds = 0.0
        self.nearest_gap_m = None
        self.nearest_pair = None
        self.longest_danger_s = 0.0
        self.first_danger_t = None
        self.alert = "SAFE"
        self._alert_since = None
        self._last_t = None
        self._flow_prev = None     # grey frame for the camera-motion guard
        self._flow_vec = (0.0, 0.0)
        self._cam_off = [0.0, 0.0]  # cumulative camera drift, DET px
        self.pairs = {}            # (person_id, vehicle_id) -> pair state
        self.people_now = 0
        self.forklifts_now = 0
        self.pairs_caution = 0
        self.pairs_danger = 0

    def _log(self, t, text):
        self.events.append((t, text))

    @staticmethod
    def _foot(box):
        x, y, w, h = box[:4]
        return (x + w / 2, y + h)

    @staticmethod
    def _gap_px(person_box, vehicle_box):
        """Distance between the two ground contact points: the
        person's foot point and the forklift's foot point (centre of
        its bottom edge). A YOLO truck box is loose -- it covers the
        mast, the load and empty space beside the machine -- so the
        distance to the box EDGE reads 0 m for anyone standing beside
        the forklift at a different depth, which fires false DANGERs.
        Foot-point to foot-point is the standard monocular ground-plane
        proxy: a person crossing in front of the machine still closes
        to ~0 m, while someone standing at the side of the aisle keeps
        their lateral gap. It is a 2D estimate, not a surveyed
        measurement (see the README's limits section)."""
        pfx, pfy = ProximityTracker._foot(person_box)
        vfx, vfy = ProximityTracker._foot(vehicle_box)
        return math.hypot(pfx - vfx, pfy - vfy)

    def reset(self, t):
        """Drop all tracks: the source looped, so the scene restarted."""
        n = len(self.persons) + len(self.vehicles)
        self.persons.clear()
        self.vehicles.clear()
        self.pairs.clear()
        self._cam_off = [0.0, 0.0]
        self._flow_prev = None
        self._log(t, f"source looped -- {n} in-flight tracks reset "
                     f"(gaps restart from zero)")

    @staticmethod
    def _looks_like_forklift(box):
        """Box-size/shape gate: a forklift is compact; the lorry's
        curtain-side trailer is a 600+ px wide, ~3:1 slab."""
        _, _, w, h = box[:4]
        if w > FORKLIFT_MAX_W_FRAC * DET_W:
            return False
        if h > FORKLIFT_MAX_H_FRAC * DET_H:
            return False
        if w / max(h, 1.0) > FORKLIFT_MAX_ASPECT:
            return False
        if h / max(w, 1.0) > FORKLIFT_MAX_TALL:
            return False
        return True

    def _match(self, tracks, box, radius, next_id, iou_min=0.0):
        fx, fy = self._foot(box)
        best, best_d = None, radius
        for tid, tr in tracks.items():
            if tr.get("used"):
                continue
            if iou_min > 0.0:
                # The lorry is read as several alternating truck boxes
                # (cab / trailer / whole vehicle) whose centres jump
                # 30-100 px between rounds. Centroid matching alone
                # merges them into one "moving" track; an IoU gate
                # keeps them as separate static tracks, so none of
                # them can confirm as a moving forklift.
                if self._iou(box, tr["box"]) < iou_min:
                    continue
            d = math.hypot(fx - tr["fx"], fy - tr["fy"])
            if d < best_d:
                best, best_d = tid, d
        if best is None:
            best = next_id
            tracks[best] = {"id": best, "fx": fx, "fy": fy, "box": box,
                            "missed": 0, "used": False,
                            "vx": 0.0, "vy": 0.0,
                            "move_t": None, "is_forklift": False,
                            "confirmed_t": None, "hist": []}
            return best, True
        return best, False

    @staticmethod
    def _iou(a, b):
        ax, ay, aw, ah = a[:4]
        bx, by, bw, bh = b[:4]
        ix0, iy0 = max(ax, bx), max(ay, by)
        ix1, iy1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
        iw, ih = ix1 - ix0, iy1 - iy0
        if iw <= 0 or ih <= 0:
            return 0.0
        inter = iw * ih
        union = aw * ah + bw * bh - inter
        return inter / union if union > 0 else 0.0

    def update(self, boxes, t, det_frame):
        """One detection round. Returns the alert state + live stats."""
        self.frames += 1
        dt = 0.0 if self._last_t is None else t - self._last_t
        self._last_t = t
        # -- camera-motion guard: median flow vector between this round
        # and the previous one, subtracted from every track velocity.
        grey = cv2.cvtColor(cv2.resize(det_frame, (640, 360)),
                            cv2.COLOR_BGR2GRAY)
        if self._flow_prev is not None:
            fl = cv2.calcOpticalFlowFarneback(
                self._flow_prev, grey, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            self._flow_vec = (float(np.median(fl[..., 0])),
                              float(np.median(fl[..., 1])))
        self._flow_prev = grey
        # Flow was measured on a 640x360 copy: scale back to DET frame.
        fvx = self._flow_vec[0] * DET_W / 640.0 / max(dt, 1e-6)
        fvy = self._flow_vec[1] * DET_H / 360.0 / max(dt, 1e-6)
        # Integrate the camera drift so every track position can be
        # corrected back to scene coordinates.
        self._cam_off[0] += fvx * dt
        self._cam_off[1] += fvy * dt

        for tr in list(self.persons.values()) + list(self.vehicles.values()):
            tr["used"] = False
        persons = [b for b in boxes if b[5] == "person"]
        vehicles = [b for b in boxes if b[5] == "forklift"
                    and self._looks_like_forklift(b)]
        self.person_detections += len(persons)
        self.vehicle_detections += len(vehicles)

        for box in persons:
            tid, is_new = self._match(self.persons, box,
                                      MATCH_DIST_PERSON, self.next_person)
            if is_new:
                self.next_person += 1
            tr = self.persons[tid]
            self._update_track(tr, box, t, dt, fvx, fvy, is_new)
        for box in vehicles:
            tid, is_new = self._match(self.vehicles, box,
                                      MATCH_DIST_VEHICLE, self.next_vehicle,
                                      iou_min=0.25)
            if is_new:
                self.next_vehicle += 1
            tr = self.vehicles[tid]
            self._update_track(tr, box, t, dt, fvx, fvy, is_new)
            # -- forklift confirmation: NET corrected displacement over
            # the last 1 s. A parked lorry's box jumps between the cab
            # / trailer / whole-vehicle readings, so its instantaneous
            # speed is huge while its net displacement stays ~0; a
            # truly moving forklift covers 30+ px in a second.
            if not tr["is_forklift"] and len(tr["hist"]) >= 2:
                t0, x0, y0 = tr["hist"][0]
                if t - t0 >= FORKLIFT_MIN_MOVE_S:
                    pts = tr["hist"]
                    disp = math.hypot(pts[-1][1] - x0,
                                      pts[-1][2] - y0)
                    path = sum(math.hypot(pts[i][1] - pts[i - 1][1],
                                          pts[i][2] - pts[i - 1][2])
                               for i in range(1, len(pts)))
                    straight = disp / path if path > 0 else 0.0
                    if disp >= FORKLIFT_MIN_DISP_PX and \
                            straight >= FORKLIFT_MIN_STRAIGHT:
                        tr["is_forklift"] = True
                        tr["confirmed_t"] = t
                        self.forklifts_confirmed += 1
                        self._log(t, f"vehicle #{tid} confirmed as a "
                                     f"moving FORKLIFT (net displacement "
                                     f"{disp:.0f} px in {t - t0:.1f} s, "
                                     f"straightness {straight:.2f})")
        for store in (self.persons, self.vehicles):
            for tid in list(store):
                tr = store[tid]
                if tr["used"]:
                    continue
                tr["missed"] += 1
                if tr["missed"] > MAX_MISSED:
                    del store[tid]
        self._update_pairs(t, dt)
        return {"alert": self.alert, "t": t}

    def _update_track(self, tr, box, t, dt, fvx, fvy, is_new):
        fx, fy = self._foot(box)
        if not is_new and dt > 0:
            raw_vx = (fx - tr["fx"]) / dt
            raw_vy = (fy - tr["fy"]) / dt
            # Camera-motion-corrected velocity.
            tr["vx"] = raw_vx - fvx
            tr["vy"] = raw_vy - fvy
            tr["speed"] = math.hypot(tr["vx"], tr["vy"])
        else:
            tr["vx"] = tr["vy"] = 0.0
            tr["speed"] = 0.0
        tr.update({"fx": fx, "fy": fy, "box": box, "missed": 0,
                   "used": True})
        # Camera-corrected foot point, for the net-displacement test.
        # The history is trimmed to the last ~1.2 s so the test always
        # measures recent movement, never a whole track's drift.
        tr["hist"].append((t, fx - self._cam_off[0],
                           fy - self._cam_off[1]))
        while len(tr["hist"]) > 2 and \
                t - tr["hist"][0][0] > FORKLIFT_MIN_MOVE_S + 0.2:
            tr["hist"].pop(0)

    def _update_pairs(self, t, dt):
        moving = [tr for tr in self.vehicles.values()
                  if tr["is_forklift"]]
        self.forklifts_now = len(moving)
        # No operator exclusion: the forklift's driver rides the
        # machine and is tracked as a person, but under the
        # foot-point gap their ground contact point sits metres from
        # the forklift's own foot point in image space, so they read
        # SAFE and never fire an alert. (An earlier box-interior
        # exclusion mislabelled the real pedestrian, whose foot point
        # falls inside the loose truck box while they stand at the
        # side of the aisle -- so it was removed, not patched.)
        self.people_now = len(self.persons)
        live_pairs = set()
        for ptr in self.persons.values():
            ppx_m = max(ptr["box"][3], 1.0) / PERSON_H_M
            for vtr in moving:
                key = (ptr["id"], vtr["id"])
                live_pairs.add(key)
                gap_px = self._gap_px(ptr["box"], vtr["box"])
                gap_m = gap_px / ppx_m
                pair = self.pairs.get(key)
                if pair is None:
                    pair = {"state": "SAFE", "target": "SAFE",
                            "target_since": None,
                            "danger_since": None, "gap_m": gap_m}
                    self.pairs[key] = pair
                pair["gap_m"] = gap_m
                if self.nearest_gap_m is None or gap_m < self.nearest_gap_m:
                    self.nearest_gap_m = gap_m
                    self.nearest_pair = key
                target = ("DANGER" if gap_m <= DANGER_M else
                          "CAUTION" if gap_m <= CAUTION_M else "SAFE")
                # The confirmation clock runs per target radius: a pair
                # must sit inside the DANGER radius itself for
                # CONFIRM_S, not merely inside CAUTION for that long.
                if target != pair["target"]:
                    pair["target"] = target
                    pair["target_since"] = t
                if target != pair["state"]:
                    if target == "SAFE":
                        self._close_pair(t, key, pair, "left the radius")
                        pair["state"] = "SAFE"
                        pair["target_since"] = None
                        pair["danger_since"] = None
                    elif (pair["target_since"] is not None
                          and t - pair["target_since"] >= CONFIRM_S):
                        prev = pair["state"]
                        pair["state"] = target
                        if target == "CAUTION" and prev == "DANGER":
                            self._log(t, f"person #{ptr['id']} + forklift "
                                         f"#{vtr['id']}: DANGER cleared "
                                         f"after "
                                         f"{t - pair['danger_since']:.1f} s "
                                         f"(back to CAUTION)")
                            pair["danger_since"] = None
                        if target == "CAUTION" and prev != "CAUTION":
                            self.caution_events += 1
                            self._log(t, f"CAUTION -- person "
                                         f"#{ptr['id']} within "
                                         f"{gap_m:.1f} m of forklift "
                                         f"#{vtr['id']}")
                        if target == "DANGER":
                            if pair["danger_since"] is None:
                                pair["danger_since"] = t
                                self.danger_events += 1
                                if self.first_danger_t is None:
                                    self.first_danger_t = t
                                self._log(t, f"DANGER -- person "
                                             f"#{ptr['id']} within "
                                             f"{gap_m:.1f} m of "
                                             f"forklift #{vtr['id']} "
                                             f"-- NEAR MISS")
                if pair["state"] == "DANGER":
                    self.longest_danger_s = max(
                        self.longest_danger_s, t - pair["danger_since"])
        for key in list(self.pairs):
            if key not in live_pairs:
                self._close_pair(t, key, self.pairs[key], "track lost")
                del self.pairs[key]
        # -- alert: worst confirmed pair, held 1 s after it clears.
        worst = "SAFE"
        for pair in self.pairs.values():
            if pair["state"] == "DANGER":
                worst = "DANGER"
                break
            if pair["state"] == "CAUTION":
                worst = "CAUTION"
        self.pairs_caution = sum(1 for p in self.pairs.values()
                                 if p["state"] == "CAUTION")
        self.pairs_danger = sum(1 for p in self.pairs.values()
                                if p["state"] == "DANGER")
        # Alert-seconds count the time the banner itself spent in each
        # state -- once per round, not once per pair.
        if worst == "CAUTION":
            self.caution_seconds += dt
        elif worst == "DANGER":
            self.danger_seconds += dt
        if worst != "SAFE":
            self._alert_since = t
            new_alert = worst
        elif (self._alert_since is not None
              and t - self._alert_since < ALERT_HOLD_S):
            new_alert = self.alert
        else:
            new_alert = "SAFE"
            self._alert_since = None
        if new_alert != self.alert:
            self.alert = new_alert
            if new_alert == "SAFE":
                self._log(t, "all clear -- proximity banner down")

    def _close_pair(self, t, key, pair, why):
        if pair["state"] == "CAUTION":
            self._log(t, f"person #{key[0]} + forklift #{key[1]}: "
                         f"CAUTION cleared ({why})")
        elif pair["state"] == "DANGER":
            self._log(t, f"person #{key[0]} + forklift #{key[1]}: "
                         f"DANGER cleared after "
                         f"{t - pair['danger_since']:.1f} s ({why})")

    def summary(self):
        lines = [
            "FORKLIFT-PEDESTRIAN PROXIMITY ALERT -- RUN SUMMARY",
            f"frames processed: {self.video_frames}",
            f"tracker updates: {self.frames}",
            f"person detections (summed): {self.person_detections}",
            f"vehicle detections (summed): {self.vehicle_detections}",
            f"persons tracked: {self.next_person - 1}",
            f"vehicles tracked: {self.next_vehicle - 1}",
            f"forklifts confirmed (moving): {self.forklifts_confirmed}",
            f"CAUTION events (<= {CAUTION_M:.1f} m): {self.caution_events}",
            f"DANGER events (<= {DANGER_M:.1f} m): {self.danger_events}",
            f"seconds in CAUTION: {self.caution_seconds:.1f} s",
            f"seconds in DANGER: {self.danger_seconds:.1f} s",
            ("nearest gap: "
             + (f"{self.nearest_gap_m:.2f} m "
                f"(person #{self.nearest_pair[0]} + forklift "
                f"#{self.nearest_pair[1]})"
                if self.nearest_gap_m is not None else "none measured")),
            f"longest DANGER spell: {self.longest_danger_s:.1f} s",
            ("first DANGER at: "
             + (f"{self.first_danger_t:.1f} s"
                if self.first_danger_t is not None else "never")),
            f"final alert: {self.alert}",
            f"events logged: {len(self.events)}",
        ]
        return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Simulation renderer -- a warehouse aisle; a forklift drives back and
# forth while figures walk. The tracker only ever sees these pixels.
# ---------------------------------------------------------------------------
class WarehouseSim:
    """Renders a warehouse aisle with a moving forklift and walkers."""

    def __init__(self, w, h, fps=30):
        self.w, self.h = w, h
        self.fps = fps
        self.frame_idx = 0
        # Forklift lane: y of its foot point. Walkers cross on lanes
        # above / through / below it.
        self.lane_y = int(h * 0.62)
        self.figures = []   # x, lane_y, speed, scale, kind
        self.next_spawn = 0.5
        self.spawned = 0
        # Scripted walkers, in spawn order:
        #  1: crosses the forklift lane right in front of it -> DANGER
        #  2: walks the far lane, never near the forklift -> SAFE
        #  3: walks a near lane at ~2.5 m -> CAUTION only
        #  4: crosses behind the forklift after it passes -> SAFE
        self.script = [
            {"lane": 0.62, "speed": 2.2, "delay": 1.5},
            {"lane": 0.18, "speed": 2.6, "delay": 4.0},
            {"lane": 0.42, "speed": 2.4, "delay": 9.0},
            {"lane": 0.62, "speed": 2.2, "delay": 15.0},
        ]

    def _forklift_x(self, t):
        """Forklift drives right for 8 s, pauses, drives back left."""
        period = 20.0
        tt = t % period
        if tt < 8.0:
            return -120.0 + (self.w + 240.0) * (tt / 8.0)
        if tt < 10.0:
            return self.w + 120.0
        if tt < 18.0:
            return (self.w + 120.0) - (self.w + 240.0) * ((tt - 10.0) / 8.0)
        return -120.0

    def _draw_floor(self, img):
        cv2.rectangle(img, (0, 0), (self.w, self.h), (74, 72, 68), -1)
        # Racking along the top.
        cv2.rectangle(img, (0, 0), (self.w, int(self.h * 0.10)),
                      (52, 50, 48), -1)
        for x in range(20, self.w, 120):
            cv2.rectangle(img, (x, 8), (x + 90, int(self.h * 0.10) - 8),
                          (110, 110, 110), -1)
            cv2.rectangle(img, (x, 8), (x + 90, int(self.h * 0.10) - 8),
                          (80, 80, 80), 2)
        cv2.putText(img, "RACKING", (20, int(self.h * 0.07)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 170), 2)
        # Aisle guide lines.
        for y in (int(self.h * 0.30), int(self.h * 0.80)):
            for x in range(0, self.w, 60):
                cv2.line(img, (x, y), (x + 30, y), (150, 150, 140), 2)
        cv2.putText(img, "AISLE", (20, int(self.h * 0.30) - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 170), 2)

    @staticmethod
    def _draw_forklift(img, x, y, scale, facing_right=True):
        # Body: orange (BGR 0,140,255) with a dark mast and forks.
        bw, bh = int(150 * scale), int(96 * scale)
        x0, y0 = int(x - bw / 2), int(y - bh)
        cv2.rectangle(img, (x0, y0 + int(30 * scale)),
                      (x0 + bw, y0 + bh), (0, 140, 255), -1)
        cv2.rectangle(img, (x0, y0 + int(30 * scale)),
                      (x0 + bw, y0 + bh), (0, 100, 200), 2)
        # Cab + driver silhouette.
        cv2.rectangle(img, (x0 + int(18 * scale), y0),
                      (x0 + int(78 * scale), y0 + int(34 * scale)),
                      (40, 40, 40), -1)
        cv2.circle(img, (x0 + int(48 * scale), y0 + int(14 * scale)),
                   int(10 * scale), (60, 60, 60), -1)
        # Mast + forks (forks point in the driving direction). The mast
        # and forks are the same orange as the body on purpose: the
        # colour-mask forklift source must see ONE machine silhouette
        # (body + mast + forks), the way YOLO's truck box covers the
        # whole forklift including its mast on real footage.
        mx = x0 + bw - int(14 * scale) if facing_right \
            else x0 + int(14 * scale)
        cv2.rectangle(img, (mx - int(6 * scale), y0 - int(58 * scale)),
                      (mx + int(6 * scale), y0 + bh), (0, 140, 255), -1)
        cv2.rectangle(img, (mx - int(6 * scale), y0 - int(58 * scale)),
                      (mx + int(6 * scale), y0 + bh), (0, 100, 200), 1)
        fx1 = mx if facing_right else mx - int(64 * scale)
        cv2.rectangle(img, (fx1, y0 + bh - int(8 * scale)),
                      (fx1 + int(64 * scale), y0 + bh), (0, 140, 255), -1)
        cv2.rectangle(img, (fx1, y0 + bh - int(8 * scale)),
                      (fx1 + int(64 * scale), y0 + bh), (0, 100, 200), 1)
        # Wheels.
        for wx in (x0 + int(28 * scale), x0 + bw - int(28 * scale)):
            cv2.circle(img, (wx, y0 + bh - int(6 * scale)),
                       int(14 * scale), (20, 20, 20), -1)

    @staticmethod
    def _draw_figure(img, x, y, scale):
        w = int(34 * scale)
        h = int(88 * scale)
        x0, y0 = int(x - w / 2), int(y - h)
        cv2.circle(img, (int(x), y0 + int(12 * scale)), int(11 * scale),
                   (255, 130, 30), -1)                         # head
        cv2.rectangle(img, (x0, y0 + int(24 * scale)),
                      (x0 + w, y0 + h), (255, 130, 30), -1)    # body
        cv2.rectangle(img, (x0, y0 + int(24 * scale)),
                      (x0 + w, y0 + h), (200, 100, 20), 2)
        cv2.rectangle(img, (x0 + 4, y0 + h - int(22 * scale)),
                      (x0 + w - 4, y0 + h), (255, 130, 30), -1)

    def frame(self):
        idx = self.frame_idx
        self.frame_idx += 1
        t = idx / self.fps
        img = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        self._draw_floor(img)

        fx = self._forklift_x(t)
        moving_right = (t % 20.0) < 8.0
        self._draw_forklift(img, fx, self.lane_y, 1.0, moving_right)

        for spec in self.script:
            if t >= spec["delay"] and not spec.get("spawned"):
                spec["spawned"] = True
                self.figures.append({
                    "x": -30.0,
                    "lane": int(self.h * spec["lane"]),
                    "speed": spec["speed"],
                    "scale": 1.0,
                })
        for f in list(self.figures):
            f["x"] += f["speed"]
            self._draw_figure(img, f["x"], f["lane"], f["scale"])
            if f["x"] > self.w + 40:
                self.figures.remove(f)
        return img


# ---------------------------------------------------------------------------
# Rendering -- draws tracker output onto the 1280x720 canvas
# ---------------------------------------------------------------------------
def draw_canvas(det_frame, tracker, elapsed, mode_label):
    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    canvas[:] = BG
    cv2.rectangle(canvas, (0, 0), (W, TITLE_H), PANEL_BG, -1)
    cv2.putText(canvas, "FORKLIFT-PEDESTRIAN PROXIMITY ALERT",
                (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, WHITE, 2)
    cv2.putText(canvas, mode_label, (W - 260, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, GREY, 2)

    vh, vw = det_frame.shape[:2]
    scale = min(VIDEO_W / vw, VIDEO_H / vh)
    nw, nh = int(vw * scale), int(vh * scale)
    resized = cv2.resize(det_frame, (nw, nh))
    ox = (VIDEO_W - nw) // 2
    oy = TITLE_H + (VIDEO_H - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = resized
    sx, sy = nw / vw, nh / vh

    def _mx(x):
        return ox + int(x * sx)

    def _my(y):
        return oy + int(y * sy)

    # Danger radii around each confirmed moving forklift (drawn from
    # the forklift's own scale: box height ~2.2 m).
    for vtr in tracker.vehicles.values():
        if not vtr["is_forklift"]:
            continue
        x, y, w, h = vtr["box"][:4]
        fx, fy = _mx(x + w / 2), _my(y + h)
        ppm = (h * sy) / FORKLIFT_H_M
        cv2.circle(canvas, (fx, fy), int(CAUTION_M * ppm), AMBER, 2)
        cv2.circle(canvas, (fx, fy), int(DANGER_M * ppm), RED, 2)
        cv2.putText(canvas, f"{CAUTION_M:.0f} m", (fx + 6, fy - int(CAUTION_M * ppm) + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, AMBER, 1)
        cv2.putText(canvas, f"{DANGER_M:.1f} m", (fx + 6, fy - int(DANGER_M * ppm) + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, RED, 1)

    # Vehicle boxes: orange while moving (confirmed forklift), grey
    # while parked / unconfirmed.
    for vtr in tracker.vehicles.values():
        x, y, w, h = vtr["box"][:4]
        colour = ORANGE if vtr["is_forklift"] else GREY
        cv2.rectangle(canvas, (_mx(x), _my(y)), (_mx(x + w), _my(y + h)),
                      colour, 2)
        tag = f"FORKLIFT #{vtr['id']}" if vtr["is_forklift"] else \
            f"vehicle #{vtr['id']} (parked)"
        cv2.putText(canvas, tag, (_mx(x) + 4, _my(y) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2)

    # Person boxes, coloured by their worst live pair state.
    worst = {}
    for (pid, _vid), pair in tracker.pairs.items():
        if pair["state"] != "SAFE":
            worst[pid] = pair["state"] if worst.get(pid) != "DANGER" \
                else "DANGER"
    for ptr in tracker.persons.values():
        x, y, w, h = ptr["box"][:4]
        state = worst.get(ptr["id"], "SAFE")
        colour = RED if state == "DANGER" else (
            AMBER if state == "CAUTION" else GREY)
        cv2.rectangle(canvas, (_mx(x), _my(y)), (_mx(x + w), _my(y + h)),
                      colour, 2)
        gap = min((p["gap_m"] for (pid, _), p in tracker.pairs.items()
                   if pid == ptr["id"]), default=None)
        tag = f"#{ptr['id']}" + (f" {gap:.1f} m" if gap is not None else "")
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX,
                                      0.55, 2)
        cv2.rectangle(canvas, (_mx(x) + 2, _my(y + h) - th - 8),
                      (_mx(x) + tw + 8, _my(y + h) - 2), (24, 26, 32), -1)
        cv2.putText(canvas, tag, (_mx(x) + 5, _my(y + h) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2)

    # Bottom panel: board + alert banner.
    py = TITLE_H + VIDEO_H
    cv2.rectangle(canvas, (0, py), (W, H), PANEL_BG, -1)
    alert = tracker.alert
    acol = RED if alert == "DANGER" else (
        AMBER if alert == "CAUTION" else GREEN)
    cv2.rectangle(canvas, (0, py), (W, py + 6), acol, -1)
    banner = f"STATUS: {alert}"
    if alert == "DANGER":
        banner += "  !!! NEAR MISS -- PERSON TOO CLOSE TO FORKLIFT !!!"
    elif alert == "CAUTION":
        banner += "  -- person inside the caution radius"
    cv2.putText(canvas, banner, (16, py + 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, acol, 2)
    cv2.putText(canvas, f"t = {elapsed:.1f} s", (16, py + 82),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)
    cv2.putText(canvas, f"people: {tracker.people_now}",
                (300, py + 82), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)
    cv2.putText(canvas, f"forklifts: {tracker.forklifts_now}",
                (470, py + 82), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)
    nearest = (f"nearest gap: {tracker.nearest_gap_m:.1f} m"
               if tracker.nearest_gap_m is not None else "nearest gap: --")
    cv2.putText(canvas, nearest, (660, py + 82),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)
    cv2.putText(canvas,
                f"CAUTION: {tracker.caution_events} events / "
                f"{tracker.caution_seconds:.0f} s    DANGER: "
                f"{tracker.danger_events} events / "
                f"{tracker.danger_seconds:.0f} s    pairs in CAUTION: "
                f"{tracker.pairs_caution}   in DANGER: "
                f"{tracker.pairs_danger}",
                (16, py + 122), cv2.FONT_HERSHEY_SIMPLEX, 0.7, GREY, 2)
    return canvas


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------
def pick_file():
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        path = filedialog.askopenfilename(
            title="Choose a video file",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"),
                       ("All files", "*.*")])
        root.destroy()
        return path
    except Exception:
        return ""


def open_source(source):
    if source == "pick":
        path = pick_file()
        if not path:
            print("No file chosen.")
            sys.exit(0)
        source = path
    cap = cv2.VideoCapture(source if not source.isdigit() else int(source))
    if not cap.isOpened():
        print(f"Could not open source: {source}")
        sys.exit(1)
    return cap


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--source", default="pick",
                    help="video file, webcam index, or 'pick'")
    ap.add_argument("--simulate", action="store_true",
                    help="rendered warehouse aisle instead of a camera/video")
    ap.add_argument("--max-seconds", type=float, default=30.0)
    ap.add_argument("--loop", action="store_true",
                    help="loop a short source until --max-seconds is reached")
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--out", default="output.mp4")
    ap.add_argument("--weights", default=None,
                    help="path to yolov8n.onnx (default: next to the script)")
    args = ap.parse_args()

    fps = 30
    here = os.path.dirname(os.path.abspath(__file__))
    detector = None if args.simulate else YoloDetector(
        args.weights or os.path.join(here, "yolov8n.onnx"))
    tracker = ProximityTracker()
    sim = WarehouseSim(DET_W, DET_H, fps) if args.simulate else None
    cap = None if args.simulate else open_source(args.source)
    src_fps = cap.get(cv2.CAP_PROP_FPS) if cap is not None else fps
    if not src_fps or src_fps <= 0:
        src_fps = fps
    step = max(1, round(src_fps / fps))  # sample the source at ~30 fps

    out_path = os.path.abspath(args.out)
    base, _ = os.path.splitext(out_path)
    events_path = base + "_events.log"
    summary_path = base + "_summary.txt"
    writer = cv2.VideoWriter(
        out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    mode_label = "SIMULATION (logic check)" if args.simulate else "REAL MODE"

    n_out = 0
    max_frames = int(args.max_seconds * fps)
    src_idx = 0
    boxes = []
    while n_out < max_frames:
        t = n_out / fps
        if args.simulate:
            det_frame = sim.frame()
            boxes = sim_boxes(det_frame)
            res = tracker.update(boxes, t, det_frame)
        else:
            ok, frame = cap.read()
            src_idx += 1
            if not ok:
                if args.loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = cap.read()
                    src_idx = 1
                    tracker.reset(t)
                if not ok:
                    break
            if (src_idx - 1) % step != 0:
                continue
            det_frame = cv2.resize(frame, (DET_W, DET_H))
            if n_out % DETECT_EVERY == 0:
                boxes = detector.detect(det_frame)
                res = tracker.update(boxes, t, det_frame)
            else:
                res = {"alert": tracker.alert, "t": t}
        canvas = draw_canvas(det_frame, tracker, t, mode_label)
        writer.write(canvas)
        n_out += 1
        if not args.no_display:
            try:
                cv2.imshow("Forklift-Pedestrian Proximity Alert", canvas)
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                    break
            except cv2.error:
                pass

    writer.release()
    if cap is not None:
        cap.release()
    try:
        cv2.destroyAllWindows()
    except cv2.error:
        pass

    tracker.video_frames = n_out
    with open(events_path, "w") as f:
        for t, text in tracker.events:
            f.write(f"{t:6.1f}s  {text}\n")
    with open(summary_path, "w") as f:
        f.write(tracker.summary())
    print(tracker.summary())
    print(f"video:   {out_path}")
    print(f"events:  {events_path}")
    print(f"summary: {summary_path}")


if __name__ == "__main__":
    main()

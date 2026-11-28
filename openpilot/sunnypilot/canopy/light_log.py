"""Every colour read, kept so the reader can be scored and retrained without a human labelling.

The probe reads a lamp four times a second, which is far too much to keep. What is worth keeping is the
moment a read settles: the eleven numbers the model saw, what it said, what the plan read said, and then
the one thing that can be checked later with no annotator at all: what the car did at that light.

  stopped at the line and moved on   -> the light was red (a queue or a stop sign can lie, so a
                                        stopped car only labels red when the plan also called red)
  crossed without ever stopping      -> the light was green
  neither, or the track was dropped  -> no label, and the row is only useful as an unlabelled sample

Rows are one jsonl line each, appended and rotated so a year of driving cannot fill the disk. The
features are already computed on the car, so retraining needs no images at all: the log is the dataset.
"""
import json
import os
import time

SHM = os.environ.get("CANOPY_BANNER_DIR", "/dev/shm/canopy")
PATH = os.environ.get("CANOPY_LIGHT_LOG", "/data/canopy/light_log.jsonl")
MAX_BYTES = 4 * 1024 * 1024      # about 20k rows, a month of commuting, then it rotates to .1
STOP_MPH = 1.5
STOP_S = 1.5                     # still for this long at the line is a stop, not a pause
PASS_M = 4.0                     # this close and then gone means we crossed it
SETTLE_S = 1.0                   # a read must hold this long before it is worth a row


class Tracker:
    """One light at a time: accumulates the reads for it and turns them into (rows, outcome)."""

    def __init__(self, settle_s=SETTLE_S, stop_mph=STOP_MPH, stop_s=STOP_S, pass_m=PASS_M):
        self.settle_s = settle_s
        self.stop_mph = stop_mph
        self.stop_s = stop_s
        self.pass_m = pass_m
        self.key = None
        self.rows = []
        self.still_since = None
        self.stopped = 0.0
        self.plan_red = False
        self.seen_close = False
        self.last = None

    def _reset(self, key):
        self.key = key
        self.rows = []
        self.still_since = self.stopped = None
        self.plan_red = False
        self.seen_close = False
        self.last = None

    def add(self, ev, mph, plan_state, now):
        """One published read, the car's speed, and what the plan read said about the same signal."""
        key = (round(float(ev.get("lat") or 0.0), 5), round(float(ev.get("lon") or 0.0), 5))
        if self.key is not None and key != self.key:
            out = self.close(now)
            self._reset(key)
            self.stopped, self.still_since = 0.0, None
            self.first = out
        if self.key is None:
            self._reset(key)
            self.stopped, self.still_since = 0.0, None
            self.first = None
        if mph is not None and mph < self.stop_mph:
            self.still_since = now if self.still_since is None else self.still_since
            self.stopped = max(self.stopped or 0.0, now - self.still_since)
        else:
            self.still_since = None
        if plan_state == "red":
            self.plan_red = True
        m = ev.get("m")
        if m is not None and m < self.pass_m:
            self.seen_close = True
        self.last = ev
        row = {"kind": "read", "t": round(now, 1), "state": ev.get("state"), "conf": round(float(ev.get("conf") or 0.0), 3),
               "m": m, "lat": key[0], "lon": key[1], "plan": plan_state,
               "box": list(ev.get("box") or []), "f": [round(float(x), 4) for x in (ev.get("f") or [])]}
        self.rows = (self.rows + [row])[-6:]
        return row

    def close(self, now):
        """The finished track as {outcome, rows}, or None when there is nothing to learn from."""
        rows = self.rows
        if not rows:
            return None
        if self.stopped is not None and self.stopped >= self.stop_s and self.plan_red:
            outcome = "red"
        elif self.seen_close:
            outcome = "green"
        else:
            outcome = "unknown"
        return {"outcome": outcome, "rows": rows}


def append(rows, path=None):
    """Append rows, rotating first when the file is already large. Never raises."""
    p = path or PATH
    try:
        if os.path.exists(p) and os.path.getsize(p) > MAX_BYTES:
            os.replace(p, p + ".1")
        with open(p, "a") as fh:
            for r in rows:
                fh.write(json.dumps(r, separators=(",", ":")) + "\n")
    except OSError:
        pass


def as_training(rows):
    """Rows with a label and the full feature vector: [{f, y, lat, lon, t}], y in red/green."""
    out = []
    for r in rows:
        if r.get("kind") != "read" or not r.get("f") or len(r["f"]) != 11:
            continue
        if r.get("y") not in ("red", "green"):
            continue
        out.append({"f": r["f"], "y": r["y"], "lat": r.get("lat"), "lon": r.get("lon"), "t": r.get("t")})
    return out


def label(track, rows=None):
    """Turn a closed track into labelled rows: every read in it takes the track's outcome."""
    if not track or track.get("outcome") not in ("red", "green"):
        return []
    out = []
    for r in track.get("rows") or []:
        if r.get("state") in ("red", "green", "yellow"):
            out.append({**r, "y": track["outcome"]})
    return out

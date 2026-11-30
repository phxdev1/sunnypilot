"""Turn path head, shadow only: corrected lateral offsets, logged not applied.

A turn path head is not a scalar gate head: it takes the base path's offsets
at 1, 2 and 3 seconds plus speed, acceleration, yaw and blinkers, and returns
three lateral offsets. So it lives in its own file (staged/turn_path.json)
with its own shape and cannot ride HeadSet's (w, b) over the base embedding.

Nothing here commands steering, desired curvature or any actuator. observe()
computes the offsets and stamps them into the decision log so replay and car
can be compared line for line. Takeover demotes: the head is never consulted
when the driver is not on openpilot.
"""

import json
import os

from openpilot.sunnypilot.canopy import decision_log
from openpilot.sunnypilot.canopy.heads import ROOT, STAGED

FEATURE = "turn_path"
NAME = FEATURE + ".json"
INPUTS = ["base_1s", "base_2s", "base_3s", "v", "acc", "yaw", "left", "right"]
HORIZONS = (1.0, 2.0, 3.0)


def load_head(root=None):
  """The staged turn path head, or None when missing or the wrong shape."""
  path = os.path.join(root or ROOT, STAGED, NAME)
  try:
    with open(path, encoding="utf-8") as f:
      head = json.load(f)
  except (OSError, ValueError):
    return None
  if not isinstance(head, dict) or head.get("feature") != FEATURE:
    return None
  w, b = head.get("w"), head.get("b")
  order = head.get("inputs") or INPUTS
  if not isinstance(w, list) or len(w) != len(HORIZONS):
    return None
  if not isinstance(b, list) or len(b) != len(HORIZONS):
    return None
  if any(not isinstance(row, list) or len(row) != len(order) for row in w):
    return None
  return head


def head_name(head):
  v = head.get("version") if isinstance(head, dict) else None
  return "%s@%s" % (FEATURE, v) if isinstance(v, str) else None


def offsets(head, values):
  """Three lateral offsets in metres from one sample's inputs."""
  order = head.get("inputs") or INPUTS
  x = [float(values.get(k, 0.0) or 0.0) for k in order]
  out = []
  for row, bias in zip(head["w"], head["b"]):
    out.append(round(sum(w * xi for w, xi in zip(row, x)) + float(bias), 3))
  return out


def observe(values, root=None, log=True, engaged=False, ctx=None):
  """Shadow step: return the corrected offsets and stamp them, or None.

  engaged False means the driver had the wheel, so there is nothing to shadow
  and nothing is logged.
  """
  if not engaged:
    return None
  head = load_head(root)
  if head is None:
    return None
  try:
    out = offsets(head, values)
  except (TypeError, ValueError):
    return None
  if log:
    decision_log.log_decision(FEATURE, "shadow", 1.0, ctx, live=False,
                              shadow={head_name(head): out[0]})
  return out

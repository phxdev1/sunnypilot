"""Disk work off the realtime loops (Mark, Dec 29: "Comma keeps dropping out").

card and controlsd run at 100 Hz. A read or a write of /data from inside that loop waits for the disk, and when the disk is
busy (three cameras recording, the deleter, a copy to Forge) it waits 60 to 270 ms: carState or carControl stops, selfdrived
says "TAKE CONTROL IMMEDIATELY, System Lagging". Every file the loop needs is read by this thread, every line it logs is
written by it. The loop only ever touches memory.

No locks: the loop appends to a deque and reads one attribute, both atomic. The thread keeps the realtime priority it
inherits (at normal priority it could be descheduled while it holds the GIL, and the loop would wait for that instead)
but leaves the loop's own core. It holds the GIL for microseconds and never while it waits for the disk.
"""
import collections
import json
import os
import threading
import time

from openpilot.sunnypilot.canopy.threads import NORMAL_CORES

TICK_S = 0.05
MAX_JOBS = 512     # a disk stuck for long: the oldest log lines go, never the loop


def append_line(path: str, obj) -> None:
  """One JSON line. Never raises."""
  try:
    parent = os.path.dirname(path)
    if parent:
      os.makedirs(parent, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
      f.write(json.dumps(obj, separators=(",", ":")) + "\n")
  except Exception:
    pass


class Offload:
  def __init__(self, clock=time.monotonic):
    self.clock = clock
    self.jobs = collections.deque(maxlen=MAX_JOBS)
    self.polls = []        # [period_s, fn, next run]
    self.thread = None

  def submit(self, fn, *args) -> None:
    """From the loop: run fn(*args) on the thread, in order. Never blocks."""
    self.jobs.append((fn, args))

  def every(self, period_s: float, fn) -> None:
    """Run fn every period_s on the thread. Before start()."""
    self.polls.append([period_s, fn, 0.0])

  def step(self) -> None:
    while self.jobs:
      try:
        fn, args = self.jobs.popleft()
        fn(*args)
      except Exception:
        pass
    now = self.clock()
    for p in self.polls:
      if now >= p[2]:
        p[2] = now + p[0]
        try:
          p[1]()
        except Exception:
          pass

  def _run(self) -> None:
    try:
      os.sched_setaffinity(0, NORMAL_CORES)
    except (OSError, AttributeError):
      pass
    while True:
      self.step()
      time.sleep(TICK_S)

  def start(self):
    if self.thread is None:
      self.thread = threading.Thread(target=self._run, name="canopy_offload", daemon=True)
      self.thread.start()
    return self

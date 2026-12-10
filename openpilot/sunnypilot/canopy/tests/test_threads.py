import os
import sys
import threading

import pytest

from openpilot.sunnypilot.canopy import threads
from openpilot.sunnypilot.canopy.threads import NORMAL_CORES, demote_current_thread


def run_in_thread(fn):
  out = {}

  def body():
    try:
      out["value"] = fn()
    except BaseException as e:
      out["error"] = e

  t = threading.Thread(target=body)
  t.start()
  t.join(5)
  if "error" in out:
    raise out["error"]
  return out.get("value")


def test_never_raises():
  run_in_thread(demote_current_thread)


def test_never_raises_when_not_permitted(monkeypatch):
  def deny(*a):
    raise PermissionError(1, "Operation not permitted")
  monkeypatch.setattr(threads.os, "sched_setscheduler", deny, raising=False)
  monkeypatch.setattr(threads.os, "sched_setaffinity", deny, raising=False)
  run_in_thread(demote_current_thread)


def test_never_raises_when_missing(monkeypatch):
  monkeypatch.delattr(threads.os, "sched_setscheduler", raising=False)
  monkeypatch.delattr(threads.os, "sched_setaffinity", raising=False)
  run_in_thread(demote_current_thread)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux scheduler calls")
def test_thread_left_normal_and_off_the_realtime_cores():
  try:
    os.sched_setaffinity(0, os.sched_getaffinity(0))
  except OSError:
    pytest.skip("affinity call not permitted")
  online = os.sched_getaffinity(0)
  if not online & NORMAL_CORES:
    pytest.skip("none of cores 0-3 available")

  def probe():
    demote_current_thread()
    return os.sched_getscheduler(0), os.sched_getaffinity(0)

  policy, cpus = run_in_thread(probe)
  assert policy == os.SCHED_OTHER
  assert cpus <= NORMAL_CORES
  assert os.sched_getaffinity(0) == online   # the calling thread only, not the whole process

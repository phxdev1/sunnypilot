"""Canopy threads: drop a background thread to normal priority, off the realtime cores.

Threads started inside modeld inherit its SCHED_FIFO 54 and its isolated core 7, so a busy Canopy worker
(the bus's HTTPS POST, the route_turn writer) holds modeld's main loop off its core and it skips camera
frames: locationdTemporaryError (/opt/leaf-can/drives/diag/odo-0059/FINDINGS.md, Dec 10).

Call demote_current_thread() first thing in the thread's run function. pid 0 is the calling thread on Linux.
Never raises: a no-op where the call is missing (macOS) or not permitted.
"""
import os

NORMAL_CORES = {0, 1, 2, 3}


def demote_current_thread():
  try:
    os.sched_setscheduler(0, os.SCHED_OTHER, os.sched_param(0))
  except (OSError, AttributeError):
    pass
  try:
    os.sched_setaffinity(0, NORMAL_CORES)
  except (OSError, AttributeError):
    pass

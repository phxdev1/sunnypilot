"""Keeps a daemon loop alive when a step throws.

Canopy's streams are display only: none of them may end for the drive over one exception. hudd's display loop ended silently on Nov 26 when
SubMaster raised KeyError for a renamed service, and /health showed a null frame age with nothing to explain it. A step that throws is
retried after a short sleep, and the last error is kept where /health can show it.
"""
import time


def keep_alive(step, sleep=time.sleep, state=None, every_s=2.0):
  """Runs step() for the life of the process. An exception is kept in state["err"] (trimmed) and the loop goes again after every_s."""
  if state is None:
    state = {}
  while True:
    try:
      step()
    except Exception as e:  # display only: keep the error, keep the thread
      state["err"] = str(e)[:200]
      sleep(every_s)

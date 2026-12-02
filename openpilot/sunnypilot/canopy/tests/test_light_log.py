"""light_log: the log that lets the lamp reader learn from what the car actually did."""
import json

from openpilot.sunnypilot.canopy import light_log


def ev(state="red", m=20.0, conf=0.9):
    return {"state": state, "conf": conf, "m": m, "lat": 33.4, "lon": -111.9,
            "box": [10, 10, 20, 20], "f": [0.1, 0.2, 0.0, 0.5, 0.9, 0.3, 0.0, 0.0, 0.6, 0.0, 0.0]}


def test_a_stop_at_the_line_with_a_red_plan_labels_the_reads_red():
    t = light_log.Tracker(settle_s=0.0)
    t.add(ev("red", 30.0), 25.0, "unknown", 100.0)
    t.add(ev("red", 10.0), 4.0, "red", 102.0)
    t.add(ev("red", 6.0), 0.0, "red", 105.0)
    t.add(ev("red", 5.0), 0.0, "red", 108.0)
    closed = t.close(109.0)
    assert closed["outcome"] == "red"
    assert len(light_log.label(closed)) == 4


def test_rolling_through_labels_green():
    t = light_log.Tracker(settle_s=0.0)
    t.add(ev("green", 30.0), 28.0, "green", 200.0)
    t.add(ev("green", 3.0), 27.0, "green", 203.0)
    assert t.close(204.0)["outcome"] == "green"


def test_a_stop_without_a_red_plan_is_not_a_label():
    t = light_log.Tracker(settle_s=0.0)
    t.add(ev("red", 8.0), 0.0, "unknown", 300.0)   # queue, stop sign, an unclear read
    t.add(ev("red", 7.0), 0.0, "unknown", 304.0)
    assert t.close(305.0)["outcome"] == "unknown"
    assert light_log.label(t.close(305.0)) == []


def test_the_log_only_keeps_the_last_few_reads_for_a_light():
    t = light_log.Tracker(settle_s=0.0)
    for i in range(20):
        t.add(ev("red", 40.0 - i), 20.0, "red", 100.0 + i)
    assert len(t.rows) == 6


def test_rows_append_rotate_and_become_training_rows(tmp_path):
    p = tmp_path / "light_log.jsonl"
    t = light_log.Tracker(settle_s=0.0)
    t.add(ev("red", 9.0), 1.0, "red", 10.0)
    t.add(ev("red", 8.0), 0.0, "red", 14.0)
    t.add(ev("red", 7.0), 0.0, "red", 18.0)
    light_log.append(light_log.label(t.close(19.0)), str(p))
    rows = [json.loads(line) for line in open(p)]
    assert rows and all(r["y"] == "red" for r in rows)
    assert len(light_log.as_training(rows)) == len(rows)
    # an unlabelled row is kept but never trained on
    light_log.append([{"kind": "read", "f": [0.0] * 11, "state": "red"}], str(p))
    assert len(light_log.as_training([json.loads(line) for line in open(p)])) == len(rows)


def test_a_short_vector_is_refused_rather_than_trained_on():
    assert light_log.as_training([{"kind": "read", "f": [1.0, 2.0], "y": "red"}]) == []


def test_probe_logs_a_stopped_red_track_once_the_light_is_behind(tmp_path):
  from openpilot.sunnypilot.canopy import light_probe
  p = light_probe.Probe(log_path=str(tmp_path / "l.jsonl"), publish=False)
  ev = {"state": "red", "conf": 0.9, "m": 3.0, "lat": 33.4, "lon": -111.9, "box": [1, 2, 3, 4], "f": [0.1] * 11}
  for t in (0.0, 1.0, 2.0, 3.0):   # stopped at the line with the plan calling red
    p.log.add(ev, 0.0, "red", t)
    p._last_read = t
  p.idle(now=20.0)   # no light in reach for a while: the track closes
  lines = (tmp_path / "l.jsonl").read_text().splitlines()
  assert lines and all('"y":"red"' in ln for ln in lines)
  assert not p.log.rows

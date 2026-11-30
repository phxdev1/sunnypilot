import json
import os

from openpilot.sunnypilot.canopy import turn_path


def _head():
  return {
    "feature": "turn_path",
    "version": "abcd1234",
    "base_sha": "x" * 64,
    "inputs": list(turn_path.INPUTS),
    "w": [[0.0] * 8, [0.0] * 7 + [0.5], [1.0] + [0.0] * 7],
    "b": [0.1, 0.0, -0.2],
  }


def _write(root, head):
  os.makedirs(os.path.join(root, "staged"), exist_ok=True)
  with open(os.path.join(root, "staged", "turn_path.json"), "w") as f:
    json.dump(head, f)


def test_load_and_offsets(tmp_path):
  root = str(tmp_path)
  _write(root, _head())
  head = turn_path.load_head(root)
  assert head is not None
  got = turn_path.offsets(head, {"right": 2.0, "base_1s": 0.5})
  assert got == [0.1, 1.0, 0.3]


def test_rejects_wrong_shape(tmp_path):
  root = str(tmp_path)
  bad = _head()
  bad["w"] = [[0.0] * 8]
  _write(root, bad)
  assert turn_path.load_head(root) is None


def test_observe_is_shadow_only(tmp_path):
  root = str(tmp_path)
  _write(root, _head())
  # only while openpilot is engaged does anything get computed or logged
  assert turn_path.observe({"base_1s": 1.0}, root=root, log=False) is None
  assert turn_path.observe({"base_1s": 1.0}, root=root, log=False, engaged=True) == [0.1, 0.0, 0.8]


def test_no_head_no_output(tmp_path):
  assert turn_path.observe({"v": 10.0}, root=str(tmp_path), log=False, engaged=True) is None

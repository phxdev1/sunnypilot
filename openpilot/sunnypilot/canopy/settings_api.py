"""Canopy: the settings page as data for the head unit (hudd GET/POST /settings).

snapshot() lists every switch and param the car app may show, with its value now. apply() changes one
of them. Pure functions over settings_store, so they test off the device.

Rules the head unit cannot get around, whatever it sends:
- Anything that changes how the car steers (a control flag, any openpilot param) is refused unless the
  car is parked. Display-only flags change at any time.
- The car screen feed (hud) is never offered: switching it off would cut the very screen that asks.
- A param this openpilot does not know is left out, never written.
"""
from openpilot.sunnypilot.canopy import settings_store as store

REMOTE_HIDDEN = ("hud",)


def _boost_available() -> bool:
  try:
    from openpilot.sunnypilot.canopy import boost  # noqa: F401
    return True
  except Exception:
    return False


def _known(p, name) -> bool:
  try:
    p.get(name)
    return True
  except Exception as e:  # UnknownKeyName on an openpilot that lacks it; anything else: keep it, read falls back
    return type(e).__name__ != "UnknownKeyName"


def snapshot(params=None, base_dir=None, boost=None) -> dict:
  if params is None:
    try:
      params = store._open_params()
    except Exception:
      params = None
  flags = [{"key": f.key, "title": f.title, "description": f.description, "on": f.get(base_dir),
            "control": f.control} for f in store.FLAGS if f.key not in REMOTE_HIDDEN]
  out_params = []
  if params is not None:
    for s in store.PARAMS:
      if not _known(params, s.name):
        continue
      row = {"name": s.name, "title": s.title, "description": s.description, "value": store.read_param(s, params)}
      if s.is_choice:
        row["labels"] = list(s.labels)
        row["values"] = list(s.values)
      out_params.append(row)
  out = {"ok": True, "flags": flags, "params": out_params}
  if boost if boost is not None else _boost_available():
    out["boost"] = {"level": store.boost_level(), "min": store.BOOST_MIN, "max": store.BOOST_MAX}
    out["assist"] = dict(out["boost"])   # the head unit app's older name, until it reads "boost"
  return out


def apply(body, parked: bool, params=None, base_dir=None):
  """(http code, reply). body is {"flag": key, "on": bool} or {"param": name, "value": v} or {"boost": level}
  ({"assist": level} is the older name, still accepted)."""
  if not isinstance(body, dict):
    return 400, {"ok": False, "error": "body"}
  if "flag" in body:
    key = body.get("flag")
    if key in REMOTE_HIDDEN:
      return 403, {"ok": False, "error": "not from the car screen"}
    try:
      f = store.flag(str(key))
    except KeyError:
      return 404, {"ok": False, "error": "unknown flag"}
    if not isinstance(body.get("on"), bool):
      return 400, {"ok": False, "error": "on"}
    if f.control and not parked:
      return 409, {"ok": False, "error": "park"}
    f.set(body["on"], base_dir)
    return 200, {"ok": True, "flag": f.key, "on": f.get(base_dir)}
  if "param" in body:
    try:
      s = store.param(str(body.get("param")))
    except KeyError:
      return 404, {"ok": False, "error": "unknown param"}
    if not parked:
      return 409, {"ok": False, "error": "park"}
    p = params if params is not None else store._open_params()
    if not _known(p, s.name):
      return 404, {"ok": False, "error": "unknown param"}
    value = body.get("value")
    if not s.is_choice and not isinstance(value, bool):
      return 400, {"ok": False, "error": "value"}
    try:
      store.write_param(s, value, p)
    except ValueError:
      return 400, {"ok": False, "error": "value"}
    return 200, {"ok": True, "param": s.name, "value": store.read_param(s, p)}
  if "boost" in body or "assist" in body:
    if not _boost_available():
      return 404, {"ok": False, "error": "no boost"}
    if not parked:
      return 409, {"ok": False, "error": "park"}
    try:
      store.set_boost_level(body["boost"] if "boost" in body else body.get("assist"))
    except ValueError:
      return 400, {"ok": False, "error": "value"}
    level = store.boost_level()
    return 200, {"ok": True, "boost": level, "assist": level}
  return 400, {"ok": False, "error": "nothing to set"}

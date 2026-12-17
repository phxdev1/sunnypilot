"""Drive the real Nissan controller (CI.apply) through card's turn model hook with a led angle command.

Dec 17: the hook handed CI.apply a capnp builder, the Nissan controller called actuators.as_builder() on it and card
died on the first led frame. Every test used stand-ins for CI, so nothing ran the real controller. run() does, the way
card does: a carControl reader like SubMaster's, convert_carControlSP-shaped CarControlSP, turn_model.apply_led.
The canopy tests run it on Forge and the leafci smoke runs it on the car. Imports are inside run() so importing this
module costs nothing.
"""
import types

LEAD_DEG = 5.0


class _Lead:
  """A turn model that always leads by LEAD_DEG, or raises when told to."""
  def __init__(self, raise_in_update=False):
    self.raise_in_update = raise_in_update
    self.latched = False
    self.applied = 0.0
    self.why = None

  def update(self, CS, lat_active, cmd, boost=None, boost_nm=1.0):
    if self.raise_in_update:
      raise RuntimeError("injected")
    self.applied = LEAD_DEG
    return cmd + LEAD_DEG, boost_nm

  def _stock(self, why):
    self.why = why


def _boost():
  return types.SimpleNamespace(target=types.SimpleNamespace(LKAS_MAX_TORQUE=1.0), grant_until=0.0, latched=False,
                               file_latched=False)


def _car_control(log, angle):
  m = log.Event.new_message()
  m.init("carControl")
  m.carControl.enabled = True
  m.carControl.latActive = True
  m.carControl.actuators.steeringAngleDeg = angle
  return log.Event.from_bytes(m.to_bytes()).__enter__().carControl   # a reader, as SubMaster hands card


def _nissan_ci():
  from opendbc.car import gen_empty_fingerprint
  from opendbc.car.nissan.interface import CarInterface
  from opendbc.car.nissan.values import CAR
  fp = gen_empty_fingerprint()
  CP = CarInterface.get_params(CAR.NISSAN_LEAF, fp, [], False, False, False)
  CP_SP = CarInterface.get_params_sp(CP, CAR.NISSAN_LEAF, fp, [], False, False, False)
  CI = CarInterface(CP, CP_SP)
  CI.update([(0, [])])   # the CarState the controller copies its HUD and button messages from
  CI.CS.out.vEgo = CI.CS.out.vEgoRaw = 4.0
  CI.CS.out.steeringAngleDeg = 10.0
  return CI


def run():
  """(ok, why). ok only when a led frame reached the real controller as a led frame and a failing model stayed in."""
  try:
    from opendbc.car import structs
    from openpilot.cereal import log
    from openpilot.sunnypilot.canopy.turn_model import apply_led
  except Exception as e:
    return False, "card apply check imports: %s: %s" % (type(e).__name__, e)
  try:
    CC = _car_control(log, 12.0)
    CC_SP = structs.CarControlSP()
    CS = types.SimpleNamespace(vEgo=4.0, vEgoRaw=4.0, steeringAngleDeg=10.0)

    stock_ci = _nissan_ci()
    stock_ci.apply(CC, CC_SP, 0)

    led_ci, model = _nissan_ci(), _Lead()
    actuators, can_sends = apply_led(led_ci, CS, CC, CC_SP, 0, model, _boost())
    if model.latched or model.why is not None:
      return False, "card apply: the real controller refused a led frame (model fell back: %s)" % model.why
    if not led_ci.CC.angle_filter.x > stock_ci.CC.angle_filter.x:
      return False, "card apply: the lead never reached the controller"
    if not can_sends:
      return False, "card apply: no CAN out of a led frame"

    broken = _Lead(raise_in_update=True)
    apply_led(_nissan_ci(), CS, CC, CC_SP, 0, broken, _boost())
  except Exception as e:
    return False, "card apply: %s: %s" % (type(e).__name__, str(e)[:160])
  return True, "card apply ok, led %+.0f deg" % LEAD_DEG

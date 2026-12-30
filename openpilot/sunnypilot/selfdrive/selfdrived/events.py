"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import openpilot.cereal.messaging as messaging
from openpilot.cereal import log, custom
from opendbc.car.structs import car
from openpilot.common.constants import CV
from openpilot.sunnypilot.selfdrive.selfdrived.events_base import EventsBase, Priority, ET, Alert, \
  NoEntryAlert, ImmediateDisableAlert, EngagementAlert, AlertCallbackType, wrong_car_mode_alert
from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit import PCM_LONG_REQUIRED_MAX_SET_SPEED, CONFIRM_SPEED_THRESHOLD
from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit.helpers import compare_cluster_target
from openpilot.common.hardware import HARDWARE

AlertSize = log.SelfdriveState.AlertSize
AlertStatus = log.SelfdriveState.AlertStatus
VisualAlert = car.CarControl.HUDControl.VisualAlert
AudibleAlert = car.CarControl.HUDControl.AudibleAlert
AudibleAlertSP = custom.SelfdriveStateSP.AudibleAlert
EventNameSP = custom.OnroadEventSP.EventName


# get event name from enum
EVENT_NAME_SP = {v: k for k, v in EventNameSP.schema.enumerants.items()}

IS_MICI = HARDWARE.get_device_type() == 'mici'


def speed_limit_adjust_alert(CP: car.CarParams, CS: car.CarState, sm: messaging.SubMaster, metric: bool, soft_disable_time: int, personality) -> Alert:
  speedLimit = sm['longitudinalPlanSP'].speedLimit.resolver.speedLimit
  speed = round(speedLimit * (CV.MS_TO_KPH if metric else CV.MS_TO_MPH))
  message = f'Adjusting to {speed} {"km/h" if metric else "mph"} speed limit'
  return Alert(
    message,
    "",
    AlertStatus.normal, AlertSize.small,
    Priority.LOW, VisualAlert.none, AudibleAlert.none, 4.)


def speed_limit_pre_active_alert(CP: car.CarParams, CS: car.CarState, sm: messaging.SubMaster, metric: bool, soft_disable_time: int, personality) -> Alert:
  speed_conv = CV.MS_TO_KPH if metric else CV.MS_TO_MPH
  v_cruise_cluster = CS.vCruiseCluster
  set_speed = sm['controlsState'].deprecated.vCruise if v_cruise_cluster == 0.0 else v_cruise_cluster

  speed_limit_final_last = sm['longitudinalPlanSP'].speedLimit.resolver.speedLimitFinalLast
  speed_limit_final_last_conv = round(speed_limit_final_last * speed_conv)
  alert_1_str = ""
  alert_size = AlertSize.small

  if CP.openpilotLongitudinalControl and CP.pcmCruise:
    # PCM long
    cst_low, cst_high = PCM_LONG_REQUIRED_MAX_SET_SPEED[metric]
    pcm_long_required_max = cst_low if speed_limit_final_last_conv < CONFIRM_SPEED_THRESHOLD[metric] else cst_high
    pcm_long_required_max_set_speed_conv = round(pcm_long_required_max * speed_conv)
    speed_unit = "km/h" if metric else "mph"

    alert_1_str = f"Speed Limit Assist: set to {pcm_long_required_max_set_speed_conv} {speed_unit} to engage"
  else:
    if IS_MICI:
      req_plus, req_minus = compare_cluster_target(set_speed * CV.KPH_TO_MS, speed_limit_final_last, metric)
      if req_plus:
        alert_1_str = "Press + to confirm speed limit"
      elif req_minus:
        alert_1_str = "Press - to confirm speed limit"
    else:
      alert_size = AlertSize.none

  return Alert(
    alert_1_str,
    "",
    AlertStatus.normal, alert_size,
    Priority.LOW, VisualAlert.none, AudibleAlertSP.promptSingleLow, .1)


_lc_reader = None


def canopy_lane_change_alert(CP: car.CarParams, CS: car.CarState, sm: messaging.SubMaster, metric: bool, soft_disable_time: int, personality) -> Alert:
  # Canopy announce (lc_announce.py): the countdown before a lane change Canopy starts, from modeld's live file
  global _lc_reader
  from openpilot.sunnypilot.canopy.lc_announce import CueReader, countdown_text
  if _lc_reader is None:
    _lc_reader = CueReader()
  _lc_reader.poll()
  d = _lc_reader.data or {}
  head, sub = countdown_text(d)
  sound = AudibleAlertSP.canopyLaneChangeLeft if d.get("side", "left") == "left" else AudibleAlertSP.canopyLaneChangeRight
  return Alert(
    head,
    sub,
    AlertStatus.userPrompt, AlertSize.mid,
    Priority.MID, VisualAlert.none, sound, .1)


class EventsSP(EventsBase):
  def __init__(self):
    super().__init__()
    self.event_counters = dict.fromkeys(EVENTS_SP.keys(), 0)

  def get_events_mapping(self) -> dict[int, dict[str, Alert | AlertCallbackType]]:
    return EVENTS_SP

  def get_event_name(self, event: int):
    return EVENT_NAME_SP[event]

  def get_event_msg_type(self):
    return custom.OnroadEventSP.Event


EVENTS_SP: dict[int, dict[str, Alert | AlertCallbackType]] = {
  # sunnypilot
  EventNameSP.lkasEnable: {
    ET.ENABLE: EngagementAlert(AudibleAlert.engage),
  },

  EventNameSP.lkasDisable: {
    ET.USER_DISABLE: EngagementAlert(AudibleAlert.disengage),
  },

  EventNameSP.manualSteeringRequired: {
    ET.USER_DISABLE: Alert(
      "Automatic Lane Centering is OFF",
      "Manual Steering Required",
      AlertStatus.normal, AlertSize.mid,
      Priority.LOW, VisualAlert.none, AudibleAlert.disengage, 1.),
  },

  EventNameSP.manualLongitudinalRequired: {
    ET.WARNING: Alert(
      "Smart/Adaptive Cruise Control: OFF",
      "Manual Speed Control Required",
      AlertStatus.normal, AlertSize.mid,
      Priority.LOW, VisualAlert.none, AudibleAlert.none, 1.),
  },

  EventNameSP.silentLkasEnable: {
    ET.ENABLE: EngagementAlert(AudibleAlert.none),
  },

  EventNameSP.silentLkasDisable: {
    ET.USER_DISABLE: EngagementAlert(AudibleAlert.none),
  },

  EventNameSP.silentBrakeHold: {
    ET.WARNING: EngagementAlert(AudibleAlert.none),
    ET.NO_ENTRY: NoEntryAlert("Brake Hold Active"),
  },

  EventNameSP.silentWrongGear: {
    ET.WARNING: Alert(
      "",
      "",
      AlertStatus.normal, AlertSize.none,
      Priority.LOWEST, VisualAlert.none, AudibleAlert.none, 0.),
    ET.NO_ENTRY: Alert(
      "Gear not D",
      "openpilot Unavailable",
      AlertStatus.normal, AlertSize.mid,
      Priority.LOW, VisualAlert.none, AudibleAlert.none, 0.),
  },

  EventNameSP.silentReverseGear: {
    ET.PERMANENT: Alert(
      "Reverse\nGear",
      "",
      AlertStatus.normal, AlertSize.full,
      Priority.LOWEST, VisualAlert.none, AudibleAlert.none, .2, creation_delay=0.5),
    ET.NO_ENTRY: NoEntryAlert("Reverse Gear"),
  },

  EventNameSP.silentDoorOpen: {
    ET.WARNING: Alert(
      "",
      "",
      AlertStatus.normal, AlertSize.none,
      Priority.LOWEST, VisualAlert.none, AudibleAlert.none, 0.),
    ET.NO_ENTRY: NoEntryAlert("Door Open"),
  },

  EventNameSP.silentSeatbeltNotLatched: {
    ET.WARNING: Alert(
      "",
      "",
      AlertStatus.normal, AlertSize.none,
      Priority.LOWEST, VisualAlert.none, AudibleAlert.none, 0.),
    ET.NO_ENTRY: NoEntryAlert("Seatbelt Unlatched"),
  },

  EventNameSP.silentParkBrake: {
    ET.WARNING: Alert(
      "",
      "",
      AlertStatus.normal, AlertSize.none,
      Priority.LOWEST, VisualAlert.none, AudibleAlert.none, 0.),
    ET.NO_ENTRY: NoEntryAlert("Parking Brake Engaged"),
  },

  EventNameSP.controlsMismatchLateral: {
    ET.IMMEDIATE_DISABLE: ImmediateDisableAlert("Controls Mismatch: Lateral"),
    ET.NO_ENTRY: NoEntryAlert("Controls Mismatch: Lateral"),
  },

  EventNameSP.wrongCarModeAlertOnly: {
    ET.WARNING: wrong_car_mode_alert,
  },

  EventNameSP.pedalPressedAlertOnly: {
    ET.WARNING: NoEntryAlert("Pedal Pressed")
  },

  EventNameSP.laneTurnLeft: {
    ET.WARNING: Alert(
      "Turning Left",
      "",
      AlertStatus.normal, AlertSize.small,
      Priority.LOW, VisualAlert.none, AudibleAlert.none, 1.),
  },

  EventNameSP.laneTurnRight: {
    ET.WARNING: Alert(
      "Turning Right",
      "",
      AlertStatus.normal, AlertSize.small,
      Priority.LOW, VisualAlert.none, AudibleAlert.none, 1.),
  },

  EventNameSP.speedLimitActive: {
    ET.WARNING: Alert(
      "Auto adjusting to speed limit",
      "",
      AlertStatus.normal, AlertSize.small,
      Priority.LOW, VisualAlert.none, AudibleAlertSP.promptSingleHigh, 5.),
  },

  EventNameSP.speedLimitChanged: {
    ET.WARNING: Alert(
      "Set speed changed",
      "",
      AlertStatus.normal, AlertSize.small,
      Priority.LOW, VisualAlert.none, AudibleAlertSP.promptSingleHigh, 5.),
  },

  EventNameSP.speedLimitPreActive: {
    ET.WARNING: speed_limit_pre_active_alert,
  },

  EventNameSP.speedLimitPending: {
    ET.WARNING: Alert(
      "Auto adjusting to last speed limit",
      "",
      AlertStatus.normal, AlertSize.small,
      Priority.LOW, VisualAlert.none, AudibleAlertSP.promptSingleHigh, 5.),
  },

  # Canopy prompts: a chime and a short line, shown whether or not openpilot is engaged
  EventNameSP.canopyRampMeter: {
    ET.PERMANENT: Alert(
      "Ramp meter ahead",
      "Watch the light, holding speed",
      AlertStatus.userPrompt, AlertSize.mid,
      Priority.MID, VisualAlert.none, AudibleAlertSP.canopyRampMeter, 4.),
  },

  EventNameSP.canopyMoveOver: {
    ET.PERMANENT: Alert(
      "On-ramp merging ahead",
      "Left lane is clear, tap the blinker to move over",
      AlertStatus.userPrompt, AlertSize.mid,
      Priority.LOW, VisualAlert.none, AudibleAlertSP.canopyMoveOver, 4.),
  },

  EventNameSP.canopyLaneDrop: {
    ET.PERMANENT: Alert(
      "Right lane ends ahead",
      "Tap the left blinker to move over when it's clear",
      AlertStatus.userPrompt, AlertSize.mid,
      Priority.LOW, VisualAlert.none, AudibleAlertSP.canopyLaneDrop, 4.),
  },

  EventNameSP.canopyClosureLeft: {
    ET.PERMANENT: Alert(
      "Right lane closed ahead",
      "Tap the left blinker and Canopy moves over",
      AlertStatus.userPrompt, AlertSize.mid,
      Priority.LOW, VisualAlert.none, AudibleAlertSP.canopyLaneDrop, 4.),
  },

  EventNameSP.canopyClosureRight: {
    ET.PERMANENT: Alert(
      "Left lane closed ahead",
      "Tap the right blinker and Canopy moves over",
      AlertStatus.userPrompt, AlertSize.mid,
      Priority.LOW, VisualAlert.none, AudibleAlertSP.canopyLaneDrop, 4.),
  },

  EventNameSP.canopyClosureTakeOver: {
    ET.PERMANENT: Alert(
      "Lane closed ahead",
      "Your move: Canopy won't change lanes for this one",
      AlertStatus.userPrompt, AlertSize.mid,
      Priority.LOW, VisualAlert.none, AudibleAlertSP.canopyLaneDrop, 4.),
  },

  EventNameSP.canopyLaneExit: {
    ET.PERMANENT: Alert(
      "Right lane exits ahead",
      "Tap the left blinker to stay on the freeway",
      AlertStatus.userPrompt, AlertSize.mid,
      Priority.LOW, VisualAlert.none, AudibleAlertSP.canopyLaneDrop, 4.),
  },

  EventNameSP.canopyRedLight: {
    ET.PERMANENT: Alert(
      "Red light ahead",
      "ProPILOT won't stop for it, brake",
      AlertStatus.userPrompt, AlertSize.mid,
      Priority.HIGH, VisualAlert.none, AudibleAlertSP.canopyRedLight, 4.),
  },

  EventNameSP.canopyBlinkerOff: {
    ET.PERMANENT: Alert(
      "Lane change done, turn the blinker off",
      "",
      AlertStatus.normal, AlertSize.small,
      Priority.LOW, VisualAlert.none, AudibleAlertSP.canopyBlinkerOff, 3.),
  },

  # Zia says "Merge left." / "Merge right." as each lane change starts. Sound only, so the stock
  # lane change alert keeps the screen.
  EventNameSP.canopyMergeLeft: {
    ET.PERMANENT: Alert(
      "",
      "",
      AlertStatus.normal, AlertSize.none,
      Priority.MID, VisualAlert.none, AudibleAlertSP.canopyMergeLeft, 1.6),
  },

  # A right change started while the blind spot reads occupied. Warns only (Mark checks his right);
  # the 0x3F0 read can't yet tell which side, so the words say "blind spot", not "right lane".
  EventNameSP.canopyRightBlindspot: {
    ET.PERMANENT: Alert(
      "Blind spot warning",
      "Merging right, check your mirror",
      AlertStatus.userPrompt, AlertSize.mid,
      Priority.HIGH, VisualAlert.none, AudibleAlertSP.canopyRightBlindspot, 2.5),
  },

  EventNameSP.canopyParkingStart: {
    ET.PERMANENT: Alert(
      "",
      "",
      AlertStatus.normal, AlertSize.none,
      Priority.MID, VisualAlert.none, AudibleAlertSP.canopyParking, 2.),
  },

  EventNameSP.canopyParkingEnd: {
    ET.PERMANENT: Alert(
      "",
      "",
      AlertStatus.normal, AlertSize.none,
      Priority.MID, VisualAlert.none, AudibleAlertSP.canopyParkingEnd, 2.),
  },

  # A place he has taken the wheel back 2+ times: chime and Zia's heads-up; the banner carries the words
  EventNameSP.canopyTroubleSpot: {
    ET.PERMANENT: Alert(
      "",
      "",
      AlertStatus.normal, AlertSize.none,
      Priority.MID, VisualAlert.none, AudibleAlertSP.canopyTroubleSpot, 3.),
  },

  # A learned hand-back corner: chime and Zia "Your turn." as steering lets go of that one turn
  EventNameSP.canopyCornerHandBack: {
    ET.PERMANENT: Alert(
      "",
      "",
      AlertStatus.normal, AlertSize.none,
      Priority.MID, VisualAlert.none, AudibleAlertSP.canopyCornerHandBack, 3.),
  },

  # Lot mode: the nose reached the point he stopped at last time in this bay. One chime, no words.
  EventNameSP.canopyLotFull: {
    ET.PERMANENT: Alert(
      "",
      "",
      AlertStatus.normal, AlertSize.none,
      Priority.MID, VisualAlert.none, AudibleAlertSP.canopyLotFull, 1.6),
  },

  # Curve regen: even e-Pedal regen can't get down to the curve's speed in time. One chime per curve.
  EventNameSP.canopyCurveWarn: {
    ET.PERMANENT: Alert(
      "",
      "",
      AlertStatus.normal, AlertSize.none,
      Priority.MID, VisualAlert.none, AudibleAlertSP.canopyCurveWarn, 1.6),
  },

  # Curve regen: a cancel showed weak regen, e-Pedal is off. Once per drive.
  EventNameSP.canopyRegenOff: {
    ET.PERMANENT: Alert(
      "",
      "",
      AlertStatus.normal, AlertSize.none,
      Priority.MID, VisualAlert.none, AudibleAlertSP.canopyRegenOff, 1.6),
  },

  EventNameSP.canopyMergeRight: {
    ET.PERMANENT: Alert(
      "",
      "",
      AlertStatus.normal, AlertSize.none,
      Priority.MID, VisualAlert.none, AudibleAlertSP.canopyMergeRight, 1.6),
  },

  EventNameSP.canopyGreenLight: {
    ET.PERMANENT: Alert(
      "",
      "",
      AlertStatus.normal, AlertSize.none,
      Priority.MID, VisualAlert.none, AudibleAlertSP.canopyGreenLight, 3.),
  },

  # Canopy announce, pause, then move (Mark, Dec 19): the countdown with the chime (Zia's line once the slot file is
  # on the comma), "Staying in lane" when he cancels, and a chime alone for a change his own nudge starts.
  EventNameSP.canopyLaneChangeLeft: {
    ET.PERMANENT: canopy_lane_change_alert,
  },

  EventNameSP.canopyLaneChangeRight: {
    ET.PERMANENT: canopy_lane_change_alert,
  },

  EventNameSP.canopyLaneChangeStay: {
    ET.PERMANENT: Alert(
      "Staying in lane",
      "",
      AlertStatus.normal, AlertSize.small,
      Priority.MID, VisualAlert.none, AudibleAlertSP.canopyLaneChangeStay, 2.),
  },

  EventNameSP.canopyLaneChangeChime: {
    ET.PERMANENT: Alert(
      "",
      "",
      AlertStatus.normal, AlertSize.none,
      Priority.MID, VisualAlert.none, AudibleAlertSP.promptSingleHigh, 1.),
  },

  # Canopy merge v2 (Mark, Dec 29, merge_v2.py): the go tone a beat before the move, the cancel tone when the move is
  # pulled back or he cancels the held signal, the expired tone when a held signal runs out.
  EventNameSP.canopyMergeGo: {
    ET.PERMANENT: Alert(
      "",
      "",
      AlertStatus.normal, AlertSize.none,
      Priority.MID, VisualAlert.none, AudibleAlertSP.canopyMergeGo, 1.),
  },

  EventNameSP.canopyMergeCancel: {
    ET.PERMANENT: Alert(
      "Merge cancelled",
      "",
      AlertStatus.normal, AlertSize.small,
      Priority.MID, VisualAlert.none, AudibleAlertSP.canopyMergeCancel, 2.),
  },

  # Canopy drowsy cue (drowsy.py, Dec 29): the sound only; the words ("Eyes closed", "Take a break") are the Canopy banner,
  # so stock driver monitoring's own alerts keep the screen when they show. Again every 4 s while his eyes read closed.
  EventNameSP.canopyDrowsy: {
    ET.PERMANENT: Alert(
      "",
      "",
      AlertStatus.normal, AlertSize.none,
      Priority.MID, VisualAlert.none, AudibleAlertSP.canopyDrowsy, 1.6),
  },

  EventNameSP.canopyMergeExpired: {
    ET.PERMANENT: Alert(
      "Signal expired",
      "Signal again to merge",
      AlertStatus.normal, AlertSize.small,
      Priority.MID, VisualAlert.none, AudibleAlertSP.canopyMergeExpired, 2.),
  },

  EventNameSP.e2eChime: {
    ET.PERMANENT: Alert(
      "",
      "",
      AlertStatus.normal, AlertSize.none,
      Priority.MID, VisualAlert.none, AudibleAlert.prompt, 3.),
  },

  EventNameSP.laneChangeRoadEdge: {
    ET.WARNING: Alert(
      "Lane Change Unavailable: Road Edge",
      "",
      AlertStatus.userPrompt, AlertSize.small,
      Priority.LOW, VisualAlert.none, AudibleAlert.prompt, 0.1),
  },

  EventNameSP.bigModelReady: {
    ET.PERMANENT: Alert(
      "Big Model Ready",
      "",
      AlertStatus.normal, AlertSize.small,
      Priority.LOW, VisualAlert.none, AudibleAlert.prompt, 2.),
  },
}

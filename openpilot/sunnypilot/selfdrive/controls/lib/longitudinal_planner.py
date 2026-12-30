"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""

from openpilot.cereal import messaging, custom
from opendbc.car import structs
from openpilot.common.constants import CV
from openpilot.selfdrive.car.cruise import V_CRUISE_MAX
from openpilot.selfdrive.controls.lib.accel_boost import AccelBoost
from openpilot.sunnypilot.selfdrive.controls.lib.accel_boost import AccelBoostSP
from openpilot.sunnypilot.selfdrive.controls.lib.e2e_alerts_helper import E2EAlertsHelper
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control.smart_cruise_control import SmartCruiseControl
from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit.speed_limit_assist import SpeedLimitAssist
from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit.speed_limit_resolver import SpeedLimitResolver
from openpilot.sunnypilot.selfdrive.selfdrived.events import EventsSP
from openpilot.sunnypilot.models.helpers import get_active_bundle
from openpilot.sunnypilot.canopy.move_over import MoveOver
from openpilot.sunnypilot.canopy.lane_drop import LaneDrop
from openpilot.sunnypilot.canopy.closure_move import PromptReader as ClosurePrompts
from openpilot.sunnypilot.canopy.red_light import RedLight
from openpilot.sunnypilot.canopy.parking import Parking
from openpilot.sunnypilot.canopy.auto_resume import AutoResumeShadow
from openpilot.sunnypilot.canopy.lane_hold import LaneHold
from openpilot.sunnypilot.canopy.trouble_spot import TroubleSpots
from openpilot.sunnypilot.canopy.curve_regen import CurveRegen
from openpilot.sunnypilot.canopy.lc_announce import CueReader as LaneChangeCues
from openpilot.sunnypilot.canopy.drowsy import LIVE_PATH as DROWSY_LIVE_PATH, DrowsySlow
from openpilot.common.swaglog import cloudlog

LongitudinalPlanSource = custom.LongitudinalPlanSP.LongitudinalPlanSource


class LongitudinalPlannerSP:
  def __init__(self, CP: structs.CarParams, CP_SP: structs.CarParamsSP, mpc):
    self.events_sp = EventsSP()
    self.resolver = SpeedLimitResolver()
    self.scc = SmartCruiseControl()
    self.resolver = SpeedLimitResolver()
    self.sla = SpeedLimitAssist(CP, CP_SP)
    self.generation = int(model_bundle.generation) if (model_bundle := get_active_bundle()) else None
    self.source = LongitudinalPlanSource.cruise
    self.e2e_alerts_helper = E2EAlertsHelper()
    self.move_over = MoveOver()
    self.lane_drop = LaneDrop()
    self.closure_prompts = ClosurePrompts()
    self.lane_hold = LaneHold()
    self.lc_cues = LaneChangeCues()
    self.drowsy_cues = LaneChangeCues(DROWSY_LIVE_PATH)
    self.drowsy_slow = DrowsySlow()
    self.red_light = RedLight()
    self.parking = Parking()
    self.auto_resume = AutoResumeShadow()
    self.trouble = TroubleSpots()
    self.curve_regen = CurveRegen()
    self.accel_boost_sp = AccelBoostSP()
    self.openpilot_longitudinal = CP.openpilotLongitudinalControl

    self.output_v_target = 0.
    self.output_a_target = 0.

  def update_targets(self, sm: messaging.SubMaster, v_ego: float, a_ego: float, v_cruise: float) -> tuple[float, float]:
    CS = sm['carState']
    v_cruise_cluster_kph = min(CS.vCruiseCluster, V_CRUISE_MAX)
    v_cruise_cluster = v_cruise_cluster_kph * CV.KPH_TO_MS

    long_enabled = sm['carControl'].enabled
    long_override = sm['carControl'].cruiseControl.override

    # Smart Cruise Control
    self.scc.update(sm, long_enabled, long_override, v_ego, a_ego, v_cruise)

    # Speed Limit Resolver
    self.resolver.update(v_ego, sm)

    # Speed Limit Assist
    has_speed_limit = self.resolver.speed_limit_valid or self.resolver.speed_limit_last_valid
    # Canopy: one chime as a ramp meter's light comes up (ProPILOT won't stop for it on its own)
    if self.resolver.ramp_meter.chime:
      self.events_sp.add(custom.OnroadEventSP.EventName.canopyRampMeter)

    # Canopy: right lane at an on-ramp merge, left clear: one chime to move over (his blinker tap does it)
    try:
      map_data = sm['liveMapDataSP']
      gps = sm[self.resolver._gps_location_service]
      map_limit = map_data.speedLimit if map_data.speedLimitValid else 0.
      if self.move_over.update(gps, sm['modelV2'], CS, v_ego, map_limit):
        self.events_sp.add(custom.OnroadEventSP.EventName.canopyMoveOver)
      # Canopy: right lane ends or turns into an exit ahead: one chime ~20 s out
      if self.lane_drop.update(gps, sm['modelV2'], CS, v_ego, map_limit):
        self.events_sp.add(custom.OnroadEventSP.EventName.canopyLaneExit if self.lane_drop.kind == LaneDrop.EXITS
                           else custom.OnroadEventSP.EventName.canopyLaneDrop)
    except Exception:  # a prompt must never take the planner down
      cloudlog.exception("canopy lane prompts failed")

    # Canopy: a lane closed ahead on the route (closure_move in modeld decides; this plays its prompt once)
    try:
      kind = self.closure_prompts.poll()
      if kind is not None:
        self.events_sp.add({"left": custom.OnroadEventSP.EventName.canopyClosureLeft,
                            "right": custom.OnroadEventSP.EventName.canopyClosureRight}.get(
                            kind, custom.OnroadEventSP.EventName.canopyClosureTakeOver))
    except Exception:
      cloudlog.exception("canopy closure prompt failed")

    # Canopy: announce, pause, then move (lc_announce in modeld decides): the countdown while the pause runs,
    # "Staying in lane" once on a cancel, and the chime once when his own nudge starts a change
    try:
      cue, countdown = self.lc_cues.poll()
      if countdown is not None:
        self.events_sp.add(custom.OnroadEventSP.EventName.canopyLaneChangeLeft if countdown.get("side") == "left"
                           else custom.OnroadEventSP.EventName.canopyLaneChangeRight)
      if cue is not None and cue[0] == "cancel":
        self.events_sp.add(custom.OnroadEventSP.EventName.canopyLaneChangeStay)
      elif cue is not None and cue[0] == "chime":
        self.events_sp.add(custom.OnroadEventSP.EventName.canopyLaneChangeChime)
      elif cue is not None and cue[0] in ("merge_go", "merge_cancel", "merge_expired"):
        # Canopy merge v2 (Dec 29): the three tones, once each, through the same cue file
        self.events_sp.add({"merge_go": custom.OnroadEventSP.EventName.canopyMergeGo,
                            "merge_cancel": custom.OnroadEventSP.EventName.canopyMergeCancel,
                            "merge_expired": custom.OnroadEventSP.EventName.canopyMergeExpired}[cue[0]])
    except Exception:
      cloudlog.exception("canopy lane change announce failed")

    # Canopy drowsy cue (dmonitoringd's canopy/drowsy.py decides): the sound once per cue file write, the banner carries the words
    try:
      cue, _ = self.drowsy_cues.poll()
      if cue is not None and cue[0] == "drowsy":
        self.events_sp.add(custom.OnroadEventSP.EventName.canopyDrowsy)
    except Exception:
      cloudlog.exception("canopy drowsy cue failed")

    # Canopy: hold-to-merge toward the route's exit lane, and a chime when a lane change is done but
    # the blinker is still on
    try:
      if self.lane_hold.update(sm[self.resolver._gps_location_service], sm['modelV2'], CS, v_ego):
        self.events_sp.add(custom.OnroadEventSP.EventName.canopyBlinkerOff)
        cloudlog.event("canopy_blinker_off", in_zone=self.lane_hold.in_zone, at_edge=self.lane_hold.at_edge)
      if self.lane_hold.merge_cue == "left":
        self.events_sp.add(custom.OnroadEventSP.EventName.canopyMergeLeft)
      elif self.lane_hold.merge_cue == "right":
        if CS.rightBlindspot:
          self.events_sp.add(custom.OnroadEventSP.EventName.canopyRightBlindspot)
        else:
          self.events_sp.add(custom.OnroadEventSP.EventName.canopyMergeRight)
    except Exception:
      cloudlog.exception("canopy lane hold failed")

    # Canopy: red light ahead with cruise on and nobody to stop behind: one chime so he brakes
    try:
      if self.red_light.update(sm[self.resolver._gps_location_service], sm['modelV2'], CS, sm['radarState'].leadOne, v_ego):
        self.events_sp.add(custom.OnroadEventSP.EventName.canopyRedLight)
        cloudlog.event("canopy_red_light", signal=self.red_light.signal, distance=round(self.red_light.distance, 1),
                       v_ego=round(v_ego, 2))
    except Exception:
      cloudlog.exception("canopy red light warning failed")

    # Canopy: Parking Mode, one mode for the home spot, a lot, or a tap on the car screen: amber
    # banner and dashed path on the comma screen, a cue as it starts and ends (Reverse ends it at
    # once). Shadow only: nothing steers.
    try:
      lane = None
      try:
        probs = sm['modelV2'].laneLineProbs
        lane = float(max(probs)) if len(probs) else None
      except Exception:
        lane = None
      road = None
      try:
        if sm.updated['liveMapDataSP']:
          road = sm['liveMapDataSP'].roadName or None
      except Exception:
        road = None
      if self.parking.update(sm[self.resolver._gps_location_service], CS, CS.vEgo, lane_prob=lane,
                             road_name=road) and self.parking.last_event:
        kind, info = self.parking.last_event
        cloudlog.event(f"canopy_parking_{kind}", **info)
        self.events_sp.add(custom.OnroadEventSP.EventName.canopyParkingStart if kind == "start"
                           else custom.OnroadEventSP.EventName.canopyParkingEnd)
      if self.parking.cue is not None:
        # He is as far into this bay as he was the last time he parked here: one chime, no words.
        cue, info = self.parking.cue
        self.parking.cue = None
        cloudlog.event("canopy_parking_cue", cue=cue, **info)
        self.events_sp.add(custom.OnroadEventSP.EventName.canopyLotFull)
    except Exception:
      cloudlog.exception("canopy parking mode failed")

    # Canopy: auto-resume from a stop, SHADOW ONLY. Logs where it would press RES (car ahead pulled
    # away, engaged, no pedals) and each green light read, next to when he actually moved off.
    try:
      px = sm['modelV2'].position.x
      if self.auto_resume.update(CS, sm['radarState'].leadOne, bool(sm['selfdriveState'].enabled),
                                 px[len(px) - 1] if len(px) else None) and self.auto_resume.last_row:
        cloudlog.event("canopy_resume_shadow", **self.auto_resume.last_row)
    except Exception:
      cloudlog.exception("canopy auto resume shadow failed")

    # Canopy: trouble spot ahead (a place he keeps taking the wheel back): chime + Zia heads-up live;
    # the set-speed trim going in is SHADOW ONLY (logged, never added to the targets below).
    try:
      lm = sm['liveMapDataSP']
      limit = lm.speedLimit if lm.speedLimitValid and lm.speedLimit > 0 else None
      if self.trouble.update(sm[self.resolver._gps_location_service], CS, v_ego, bool(sm['selfdriveState'].enabled),
                             bool(sm['carControl'].latActive), v_cruise_cluster, limit):
        self.events_sp.add(custom.OnroadEventSP.EventName.canopyTroubleSpot)
        cloudlog.event("canopy_trouble_spot", **self.trouble.last_fire)
      if self.trouble.last_row:
        cloudlog.event("canopy_trouble_shadow", **self.trouble.last_row)
    except Exception:
      cloudlog.exception("canopy trouble spot failed")

    # Canopy: curve regen. Curves are SHADOW ONLY: plans set speed down or a cruise cancel (e-Pedal regen) for
    # the curve ahead and checks every cancel's regen; logs and publishes. Turns are live (turn_slow): for a
    # learned turn on the route its set speed goes in the targets below (canopyTurn), which ICBM chases.
    # e-Pedal off sounds (once per drive); can't make this curve is logged only.
    try:
      self.curve_regen.update_sm(sm, v_cruise_cluster)
      if self.curve_regen.last_check:
        cloudlog.event("canopy_curve_regen_check", **self.curve_regen.last_check)
      if self.curve_regen.check.chime:
        self.curve_regen.check.chime = False
        cloudlog.event("canopy_curve_regen_epedal_off")
        self.events_sp.add(custom.OnroadEventSP.EventName.canopyRegenOff)
      if self.curve_regen.warn_chime:
        self.curve_regen.warn_chime = False
        # muted while shadow (Mark, Dec 10): re-enable canopyCurveWarn when curve_regen goes live
        cloudlog.event("canopy_curve_warn_shadow")
    except Exception:
      cloudlog.exception("canopy curve regen failed")

    self.sla.update(long_enabled, long_override, v_ego, a_ego, v_cruise_cluster, self.resolver.speed_limit,
                    self.resolver.speed_limit_final_last, has_speed_limit, self.resolver.distance, self.events_sp)

    targets = {
      LongitudinalPlanSource.cruise: (v_cruise, a_ego),
      LongitudinalPlanSource.sccVision: (self.scc.vision.output_v_target, self.scc.vision.output_a_target),
      LongitudinalPlanSource.sccMap: (self.scc.map.output_v_target, self.scc.map.output_a_target),
      LongitudinalPlanSource.speedLimitAssist: (self.sla.output_v_target, self.sla.output_a_target),
    }
    turn_v = self.curve_regen.turn_slow.set_speed_out
    if turn_v is not None:
      targets[LongitudinalPlanSource.canopyTurn] = (turn_v, a_ego)

    # Canopy drowsy slow (Mark, Dec 29: "the shift in G should jolt me awake"): while the drowsy cue's sustained stage
    # holds (dmonitoringd's live file says slow) his set speed minus 10 mph, never under 45, with cruise on above 50 mph,
    # goes in as canopyDrowsySlow for ICBM to chase, the same way as a turn's; the cue's end takes it away and ICBM brings
    # his set speed back. His pedal, cruise off or his own set speed change lets go for the cue. Never a brake request.
    try:
      slow_v = self.drowsy_slow.update(v_ego, v_cruise, CS)
      if self.drowsy_slow.guard.event is not None:
        cloudlog.event("canopy_drowsy_slow", **self.drowsy_slow.guard.event)
      if slow_v is not None:
        targets[LongitudinalPlanSource.canopyDrowsySlow] = (slow_v, a_ego)
    except Exception:
      cloudlog.exception("canopy drowsy slow failed")

    self.source = min(targets, key=lambda k: targets[k][0])
    self.output_v_target, self.output_a_target = targets[self.source]
    self.sla.note_plan_target(self.output_v_target)
    return self.output_v_target, self.output_a_target

  def update(self, sm: messaging.SubMaster) -> None:
    if self.accel_boost_sp.update_params():
      self.accel_boost = self.accel_boost_sp if self.accel_boost_sp.enabled and self.openpilot_longitudinal else AccelBoost()

    self.events_sp.clear()
    self.e2e_alerts_helper.update(sm, self.events_sp)

  def publish_longitudinal_plan_sp(self, sm: messaging.SubMaster, pm: messaging.PubMaster) -> None:
    plan_sp_send = messaging.new_message('longitudinalPlanSP')

    plan_sp_send.valid = sm.all_checks(service_list=['carState', 'controlsState'])

    longitudinalPlanSP = plan_sp_send.longitudinalPlanSP
    longitudinalPlanSP.longitudinalPlanSource = self.source
    longitudinalPlanSP.vTarget = float(self.output_v_target)
    longitudinalPlanSP.aTarget = float(self.output_a_target)
    longitudinalPlanSP.events = self.events_sp.to_msg()

    # Smart Cruise Control
    smartCruiseControl = longitudinalPlanSP.smartCruiseControl
    # Vision Control
    sccVision = smartCruiseControl.vision
    sccVision.state = self.scc.vision.state
    sccVision.vTarget = float(self.scc.vision.output_v_target)
    sccVision.aTarget = float(self.scc.vision.output_a_target)
    sccVision.currentLateralAccel = float(self.scc.vision.current_lat_acc)
    sccVision.maxPredictedLateralAccel = float(self.scc.vision.max_pred_lat_acc)
    sccVision.enabled = self.scc.vision.is_enabled
    sccVision.active = self.scc.vision.is_active
    # Map Control
    sccMap = smartCruiseControl.map
    sccMap.state = self.scc.map.state
    sccMap.vTarget = float(self.scc.map.output_v_target)
    sccMap.aTarget = float(self.scc.map.output_a_target)
    sccMap.enabled = self.scc.map.is_enabled
    sccMap.active = self.scc.map.is_active

    # Speed Limit
    speedLimit = longitudinalPlanSP.speedLimit
    resolver = speedLimit.resolver
    resolver.speedLimit = float(self.resolver.speed_limit)
    resolver.speedLimitLast = float(self.resolver.speed_limit_last)
    resolver.speedLimitFinal = float(self.resolver.speed_limit_final)
    resolver.speedLimitFinalLast = float(self.resolver.speed_limit_final_last)
    resolver.speedLimitValid = self.resolver.speed_limit_valid
    resolver.speedLimitLastValid = self.resolver.speed_limit_last_valid
    resolver.speedLimitOffset = float(self.resolver.speed_limit_offset)
    resolver.distToSpeedLimit = float(self.resolver.distance)
    resolver.source = self.resolver.source
    assist = speedLimit.assist
    assist.state = self.sla.state
    assist.enabled = self.sla.is_enabled
    assist.active = self.sla.is_active
    assist.vTarget = float(self.sla.output_v_target)
    assist.aTarget = float(self.sla.output_a_target)

    # E2E Alerts
    e2eAlerts = longitudinalPlanSP.e2eAlerts
    e2eAlerts.greenLightAlert = self.e2e_alerts_helper.green_light_alert
    e2eAlerts.leadDepartAlert = self.e2e_alerts_helper.lead_depart_alert

    pm.send('longitudinalPlanSP', plan_sp_send)

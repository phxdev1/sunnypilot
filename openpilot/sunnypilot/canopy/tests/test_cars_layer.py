"""car_positions: the leads placed on the ground for the car map (canopy/hudd.py publish_cars)."""
import math

from openpilot.sunnypilot.canopy.cars import MS_TO_MPH, car_positions, with_body

LAT, LON = 33.4, -111.9


def test_north_heading_puts_a_car_ahead_to_the_north():
  [c] = car_positions([(20.0, 0.0, 12.0)], LAT, LON, 0.0)
  assert c["lat"] > LAT and abs(c["lon"] - LON) < 1e-5
  assert c["mph"] == round(12.0 * MS_TO_MPH, 1)
  assert c["kind"] == "car"


def test_east_heading_puts_a_car_ahead_to_the_east():
  [c] = car_positions([(20.0, 0.0, 0.0)], LAT, LON, 90.0)
  assert c["lon"] > LON and abs(c["lat"] - LAT) < 1e-5


def test_a_car_on_the_right_is_drawn_to_the_right():
  [c] = car_positions([(20.0, 3.0, 0.0)], LAT, LON, 0.0)  # y is right positive
  assert c["lon"] < LON  # heading north, so right is west


def test_distance_and_bearing_are_geography_not_screen_space():
  [c] = car_positions([(30.0, 0.0, 0.0)], LAT, LON, 45.0)
  dy = (c["lat"] - LAT) * 111320.0
  dx = (c["lon"] - LON) * 111320.0 * math.cos(math.radians(LAT))
  assert abs(math.hypot(dx, dy) - 30.0) < 0.5
  assert abs(math.degrees(math.atan2(dx, dy)) - 45.0) < 0.5


def test_nonsense_is_dropped_rather_than_placed():
  assert car_positions([(0.0, 0.0, 1.0), (-4.0, 0.0, 1.0), (300.0, 0.0, 1.0),
                        (10.0, 40.0, 1.0), (10.0, -40.0, 1.0)], LAT, LON, 0.0) == []


def test_at_most_three_cars_and_the_nearest_win():
  cars = car_positions([(80.0, 0.0, 0.0), (9.0, 0.0, 0.0), (30.0, 0.0, 0.0), (50.0, 0.0, 0.0)], LAT, LON, 0.0)
  assert len(cars) == 3
  assert [c["id"] for c in cars] == ["0", "1", "2"]


def test_the_classified_lead_gets_its_body_type():
  leads = [(12.0, 0.2, 8.0), (40.0, -3.0, 4.0)]
  cars = car_positions(leads, LAT, LON, 0.0)
  with_body(cars, leads, 12.3, 0.1, "pickup", 0.81)
  assert cars[0]["kind"] == "pickup" and cars[0]["conf"] == 0.81
  assert cars[1]["kind"] == "car"


def test_a_body_type_with_no_lead_near_it_is_not_guessed():
  leads = [(12.0, 0.0, 8.0)]
  cars = car_positions(leads, LAT, LON, 0.0)
  with_body(cars, leads, 60.0, 0.0, "van", 0.9)  # the classifier's lead is not one of these cars
  assert cars[0]["kind"] == "car"


def test_semi_is_drawn_as_a_truck():
  leads = [(15.0, 0.0, 6.0)]
  cars = car_positions(leads, LAT, LON, 0.0)
  with_body(cars, leads, 15.0, 0.0, "semi", 0.7)
  assert cars[0]["kind"] == "truck"

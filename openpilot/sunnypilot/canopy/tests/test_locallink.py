from openpilot.sunnypilot.canopy import locallink as ll


def test_token_is_made_once_and_kept(tmp_path):
  p = str(tmp_path / "t")
  a = ll.token(p)
  assert len(a) >= 32 and ll.token(p) == a


def test_loopback_is_allowed_and_others_need_the_token():
  t = "x" * 48
  assert ll.allowed("127.0.0.1", {}, t)
  assert not ll.allowed("192.168.43.20", {}, t)
  assert not ll.allowed("192.168.43.20", {ll.HEADER: "nope"}, t)
  assert ll.allowed("192.168.43.20", {ll.HEADER: t}, t)


def test_beacon_carries_the_port_and_a_token_id_not_the_token():
  t = "y" * 48
  b = ll.beacon_payload(8870, t).decode()
  assert '"port":8870' in b and ll.token_id(t) in b and t not in b


def test_beacon_loop_sends_and_survives_a_dead_network():
  sent, n = [], {"i": 0}

  class Sock:
    def setsockopt(self, *a):
      pass

    def sendto(self, payload, addr):
      n["i"] += 1
      if n["i"] == 1:
        raise OSError("no network")
      sent.append(addr)

    def close(self):
      pass

  ll.beacon_loop(8870, "z" * 48, stop=lambda: n["i"] >= 3, sleep=lambda s: None, make_sock=Sock)
  assert sent and sent[0] == ("255.255.255.255", ll.BEACON_PORT)

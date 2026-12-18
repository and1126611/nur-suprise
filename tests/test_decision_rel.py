import numpy as np
import pandas as pd

from nursurp.v2 import decision_rel as DR


def test_parse_location():
    l = DR.parse_location("36 m in front, same lane")
    assert l["dist"] == 36 and l["front"] and l["same_lane"] and not l["rear"]
    l = DR.parse_location("Front right, nearby on the crosswalk")
    assert l["dist"] is None and l["range"] == (0, 20) and l["right"]
    l = DR.parse_location("12 m ahead in the left lane")
    assert l["lane_side"] == "left"


def test_match_frame_picks_consistent_track():
    cands = pd.DataFrame({"track_id": ["a", "b", "c"], "lx": [36.0, 20.0, -30.0], "ly": [0.3, 0.0, 0.0]})
    ents = [{"name": "Vehicle 1", "loc": "36 m in front, same lane", "behavior": ""}]
    r = DR.match_frame(cands, ents)
    assert r[0]["track_id"] == "a" and r[0]["status"] == "수용"
    # 뒤쪽이라고 했는데 앞쪽 후보만 있으면 거부
    r = DR.match_frame(cands.iloc[:2], [{"name": "Vehicle 1", "loc": "35 m behind", "behavior": ""}])
    assert r[0]["status"] == "거부"
    # 거의 같은 두 후보 → 모호
    c2 = pd.DataFrame({"track_id": ["a", "b"], "lx": [36.0, 36.5], "ly": [0.2, -0.2]})
    r = DR.match_frame(c2, ents)
    assert r[0]["status"] == "모호"

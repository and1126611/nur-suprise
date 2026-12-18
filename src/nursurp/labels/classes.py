"""행동 클래스 정의 (설계서 5장). 모델은 agent 유형별로 따로 적합한다."""
from enum import IntEnum


class VEH(IntEnum):
    STOP = 0
    KEEP = 1
    TURN_L = 2
    TURN_R = 3
    # LANE_CHANGE(4) 는 설계서 5.4 에 따라 KEEP 에 병합 (Day 1: 지도 확인 시에만 정확한데 0.27% 로 희소).
    # 라벨러는 지도로 확인된 차선 변경에 flags 'lane_change' 를 남긴다.


class PED(IntEnum):
    STOP = 0
    KEEP = 1
    TURN = 2
    CROSS_START = 3


CLASSES = {
    "vehicle": [c.name for c in VEH],
    "pedestrian": [c.name for c in PED],
}
N_CLASSES = {k: len(v) for k, v in CLASSES.items()}


def class_name(agent_type: str, label: int) -> str:
    return CLASSES[agent_type][int(label)]

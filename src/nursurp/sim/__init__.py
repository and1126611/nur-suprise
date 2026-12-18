"""nuReasoning 미니 폐루프 시뮬레이터 (reports/miniloop_plan.md).

ego 는 플래너를 따라 움직이고, 다른 객체는 로그를 재생하되 ego 가 자기 경로 앞을 막으면 경로를 따라
진행 속도만 IDM 으로 줄인다(nuPlan IDM 반응형 상대와 같은 원칙, 경로는 지도 차로 대신 로그 궤적).
렌더링 없이 정답 객체 상태만 쓴다.
"""

"""베이스라인 정의 (설계서 9.1). 클립 점수 자체는 score/aggregate.clip_scores 가 함께 계산한다.

M  : js         — max JS(p_prior ‖ p_cue)
B0 : random_i   — 균등 난수 (시드별)
B1 : cue_nll    — max −log p_cue(y_true)   (미래를 보므로 M 보다 유리한 강한 베이스라인)
B2 : speed_var  — max 5초 창 속도 분산
B3 : prior_nll  — max −log p_prior(y_true) (보고만)
"""
METHODS = ["js", "random_0", "cue_nll", "speed_var"]
REPORT_ONLY = ["prior_nll"]

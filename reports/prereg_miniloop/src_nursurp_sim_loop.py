"""폐루프 한 번 굴리기와 클립 지표.

0.1 초 단계, replan_every 단계마다 다시 계획(기본 0.5 초). ego 는 계획 궤적을 그대로 따른다(완벽 추종).
ego 속도는 한 단계 구간 거리 / 0.1 초(구간 평균 속도). (구간 거리에서 플래너 의도 속도를 거꾸로 되살리는 방식은
계획 경로가 꺾일 때 진동해 Day 2 개발 실행에서 되돌렸다.)
물리적으로 어색한 ego 움직임(계획 경로가 꺾이는 재계획)은 implausible 지표로 표시한다.
상대 객체는 agents.py 의 반응형 로그 재생. 플래너는 observe.py 가 만든 관측 Clip 만 받는다.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from nursurp.planning.interaction import EGO_L, EGO_REAR, EGO_W, box
from nursurp.sim.agents import AgentParams, Agents
from nursurp.sim.observe import History, ego_state_like, observation_clip
from nursurp.sim.world import DT, World

TTC_THR = 1.5          # 근접 사건·TET 기준 (설계 2.6)
GAP_THR = 0.5
NEAR_R = 40.0          # 이 거리 안 객체만 간격·TTC 계산
TTC_STEPS = np.arange(0.25, TTC_THR + 1e-9, 0.25)
OFF = EGO_L / 2 - EGO_REAR
IMPLAUSIBLE_DECEL = 8.0       # m/s² (구간 평균 속도 기준)
IMPLAUSIBLE_YAW_STEP = 0.3    # rad / 0.1 초


@dataclass
class SimParams:
    replan_every: int = 5
    ego_mode: str = "planner"          # 'planner' | 'replay' (로그 ego 를 그대로 따라감: 점검용)
    agents: AgentParams = field(default_factory=AgentParams)


def _center(x, y, yaw):
    return x + OFF * math.cos(yaw), y + OFF * math.sin(yaw)


def rollout(world: World, policy, sp: SimParams) -> dict:
    """policy(view: Clip, ego_state, f, mission_goal, statics) → (N, 3) 계획 궤적 (0.1 초 격자, N > replan_every).
    ego_mode='replay' 이면 policy 를 부르지 않는다. 반환: ego 궤적 (x, y, yaw, v, a), 기록, 재계획 정보."""
    K, n = world.key, world.n_steps
    ag = Agents(world.tracks, sp.agents)
    ag.reset(K)
    hist = History(world)
    e0 = world.ego_state0
    ex, ey, eyaw = (float(e0.pose["x"]), float(e0.pose["y"]), float(e0.pose["yaw"]))
    vel = e0.velocity if isinstance(e0.velocity, dict) else {}
    acc = e0.acceleration if isinstance(getattr(e0, "acceleration", None), dict) else {}
    ev, ea = math.hypot(float(vel.get("vx", 0.0)), float(vel.get("vy", 0.0))), float(acc.get("ax", 0.0))
    ego = [(ex, ey, eyaw, ev, ea)]
    n_plans, buf, bi = 0, None, 0
    t_plan = 0.0
    for k in range(n):
        f = K + k
        if sp.ego_mode == "planner" and k % sp.replan_every == 0:
            view = observation_clip(hist, f)
            es = e0 if k == 0 else ego_state_like(ex, ey, eyaw, ev, ea)
            t1 = time.perf_counter()
            buf = np.asarray(policy(view, es, f, world.missions[f], world.statics), float)
            t_plan += time.perf_counter() - t1
            bi = 0
            n_plans += 1
        if sp.ego_mode == "replay":
            nx, ny, nyaw = world.ego_log[f + 1]
            nv = math.hypot(nx - ex, ny - ey) / DT
        else:
            bi += 1
            nx, ny, nyaw = buf[min(bi, len(buf) - 1)]
            nv = math.hypot(nx - ex, ny - ey) / DT
        na = (nv - ev) / DT
        cx, cy = _center(ex, ey, eyaw)
        ncx, ncy = _center(nx, ny, nyaw)
        ag.step(f, box(cx, cy, EGO_L, EGO_W, eyaw), (cx, cy), ((ncx - cx) / DT, (ncy - cy) / DT))
        ex, ey, eyaw, ev, ea = float(nx), float(ny), float(nyaw), nv, na
        ego.append((ex, ey, eyaw, ev, ea))
        rec = {}
        for tid in world.tracks:
            st = ag.state(tid, f + 1)
            if st is not None:
                s = ag.st[tid]
                rec[tid] = (*st, s.delayed, s.tau if s.delayed else float(f + 1))
        hist.record(f + 1, (ex, ey, eyaw, ev * math.cos(eyaw), ev * math.sin(eyaw)), rec)
    return {"world": world, "ego": np.array(ego), "hist": hist, "agents": ag, "policy": policy,
            "t_plan": t_plan, "n_plans": n_plans}


def _ttc(ego_c, ego_h, ego_v, ego_poly, ax, ay, ayaw, avx, avy, al, aw) -> float:
    """nuPlan 식 TTC: ego 와 객체를 현재 속도로 등속 투영해 박스가 처음 겹치는 시각 (TTC_THR 안, 없으면 inf).
    ego 가 정지했거나 객체가 ego 뒤쪽이면 inf (nuPlan time_to_collision 과 같은 제외)."""
    if ego_v < 0.05:
        return math.inf
    dx, dy = ax - ego_c[0], ay - ego_c[1]
    if dx * math.cos(ego_h) + dy * math.sin(ego_h) < -EGO_L / 2:
        return math.inf
    if math.hypot(dx, dy) > (ego_v + math.hypot(avx, avy)) * TTC_THR + 8.0:
        return math.inf
    evx, evy = ego_v * math.cos(ego_h), ego_v * math.sin(ego_h)
    for t in TTC_STEPS:
        ep = box(ego_c[0] + evx * t, ego_c[1] + evy * t, EGO_L, EGO_W, ego_h)
        if ep.intersects(box(ax + avx * t, ay + avy * t, al, aw, ayaw)):
            return float(t)
    return math.inf


def clip_metrics(ro: dict, targets: set | None = None) -> dict:
    """설계 2.6 의 지표.
    targets: 채점용 대상 객체(키 프레임 뒤 3초 동안 실제로 예상 밖 행동을 한 객체, 변형과 무관). 주면 대상 지표도.
    충돌의 ego 책임은 devkit 규칙을 단순화한 근사(정지 중·후방 추돌은 책임 없음).
    events: 객체별 첫 근접 사건 시각(M3 진단용)."""
    from nursurp.planning.nps import driveable_area
    w, ego, hist = ro["world"], ro["ego"], ro["hist"]
    K = w.key
    n = len(ego) - 1
    targets = targets or set()
    cxy = np.array([_center(x, y, h) for x, y, h in ego[:, :3]])
    polys = [box(c[0], c[1], EGO_L, EGO_W, h) for c, h in zip(cxy, ego[:, 2])]
    stat_polys = [box(x, y, l, wd, yw) for x, y, l, wd, yw in w.statics]
    pol = ro.get("policy")
    flagged_ever = set().union(*[r["used"] for r in pol.flag_log]) if getattr(pol, "flag_log", None) else set()
    collided, cols, events = set(), [], {}
    g_min = {"all": np.inf, "tgt": np.inf, "flag": np.inf}
    ttc_min = {"all": math.inf, "tgt": math.inf}
    tet = {"all": 0.0, "tgt": 0.0}
    near_steps = {"all": 0, "tgt": 0}
    for k in range(1, n + 1):
        f = K + k
        step_ttc = {"all": math.inf, "tgt": math.inf}
        step_near = {"all": False, "tgt": False}
        h, v = ego[k, 2], ego[k, 3]
        for tid, st in hist.frames[f]["agents"].items():
            x, y, yaw, vx, vy = st[:5]
            if math.hypot(x - cxy[k, 0], y - cxy[k, 1]) > NEAR_R:
                continue
            tr = w.tracks[tid]
            ap = box(x, y, tr.length, tr.width, yaw)
            g = float(polys[k].distance(ap))
            tt = 0.0 if g <= 0 else _ttc(cxy[k], h, v, polys[k], x, y, yaw, vx, vy, tr.length, tr.width)
            lx = (x - cxy[k, 0]) * math.cos(h) + (y - cxy[k, 1]) * math.sin(h)
            front = lx >= -EGO_L / 2
            near = (g < GAP_THR and front and v >= 0.05) or tt < TTC_THR
            groups = ["all"] + (["tgt"] if tid in targets else [])
            for gname in groups:
                g_min[gname] = min(g_min[gname], g)
                step_ttc[gname] = min(step_ttc[gname], tt)
                step_near[gname] |= near
            if tid in flagged_ever:
                g_min["flag"] = min(g_min["flag"], g)
            if near and tid not in events:
                events[tid] = f
            if g <= 0 and tid not in collided:
                collided.add(tid)
                stopped = v < 0.05
                rear = lx < -EGO_L / 4
                cols.append({"frame": f, "track_id": tid, "agent_type": tr.agent_type, "ego_v": float(v),
                             "agent_delayed": bool(st[5]), "kind": "stopped_ego" if stopped else ("rear" if rear else "active"),
                             "at_fault": not (stopped or rear), "target": tid in targets})
        for i, sp_ in enumerate(stat_polys):
            if ("static", i) not in collided and polys[k].intersects(sp_):
                collided.add(("static", i))
                cols.append({"frame": f, "track_id": f"static_{i}", "agent_type": "static", "ego_v": float(v),
                             "agent_delayed": False, "kind": "static", "at_fault": v >= 0.05, "target": False})
        for gname in ("all", "tgt"):
            ttc_min[gname] = min(ttc_min[gname], step_ttc[gname])
            if step_ttc[gname] < TTC_THR:
                tet[gname] += DT
            near_steps[gname] += int(step_near[gname])
    da = driveable_area(w.clip)
    off = sum(1 for p in polys[1:] if da is not None and not da.contains(p))
    lg = w.ego_log[K:K + n + 1]
    lc = [(_center(x, y, hh)) for x, y, hh in lg]
    log_off = sum(1 for (cx_, cy_), hh in zip(lc[1:], lg[1:, 2])
                  if da is not None and np.isfinite(cx_) and not da.contains(box(cx_, cy_, EGO_L, EGO_W, hh)))
    step = np.hypot(np.diff(ego[:, 0]), np.diff(ego[:, 1]))
    log_prog = float(np.nansum(np.hypot(np.diff(lg[:, 0]), np.diff(lg[:, 1]))))
    jerk = np.diff(ego[1:, 4]) / DT if n > 2 else np.zeros(1)
    dev = np.hypot(ego[:, 0] - lg[:, 0], ego[:, 1] - lg[:, 1])
    ag = ro["agents"]
    delays = [(K + n) - s.tau for s in ag.st.values() if s.delayed]
    at_fault = [c for c in cols if c["at_fault"]]
    dyn_fault = [c for c in at_fault if c["agent_type"] != "static"]
    fin = lambda x: float(x) if np.isfinite(x) else np.nan  # noqa: E731
    return {
        "clip_token": w.clip.token, "location": w.clip.location, "key_frame": K, "n_steps": n,
        "collision": bool(cols), "collision_at_fault": bool(at_fault), "collision_at_fault_dynamic": bool(dyn_fault),
        "collision_unrealistic": any(c["agent_delayed"] and c["kind"] == "active" for c in cols),
        "n_collisions": len(cols), "collisions": cols,
        "near_event": near_steps["all"] > 0 or bool(dyn_fault), "near_steps": near_steps["all"],
        "near_event_tgt": near_steps["tgt"] > 0 or any(c["target"] for c in dyn_fault),
        "min_gap": fin(g_min["all"]), "min_gap_tgt": fin(g_min["tgt"]), "min_gap_flagged": fin(g_min["flag"]),
        "min_ttc": fin(ttc_min["all"]), "min_ttc_tgt": fin(ttc_min["tgt"]), "tet": tet["all"], "tet_tgt": tet["tgt"],
        "n_targets": len(targets), "n_flagged_ever": len(flagged_ever), "events": events,
        "progress": float(step.sum()), "log_progress": log_prog,
        "progress_ratio": float(step.sum() / log_prog) if log_prog > 1.0 else np.nan,
        "max_decel": float(max(0.0, -ego[1:, 4].min())) if n else 0.0,
        "max_abs_jerk": float(np.abs(jerk).max()) if len(jerk) else 0.0,
        "max_yaw_step": float(np.abs(np.diff(np.unwrap(ego[:, 2]))).max()) if n else 0.0,
        "implausible": bool((max(0.0, -ego[1:, 4].min()) if n else 0.0) > IMPLAUSIBLE_DECEL
                            or (np.abs(np.diff(np.unwrap(ego[:, 2]))).max() if n else 0.0) > IMPLAUSIBLE_YAW_STEP),
        "offroad_frac": off / max(n, 1), "log_offroad_frac": log_off / max(n, 1), "max_log_dev": float(np.nanmax(dev)),
        "n_agents_reacted": sum(1 for s in ag.st.values() if s.react_steps > 0),
        "max_agent_delay_s": float(max(delays) * DT) if delays else 0.0,
        "t_plan_s": ro["t_plan"], "n_plans": ro["n_plans"],
    }

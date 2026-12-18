import json

from nursurp.monitor.collect import collect_run, list_runs


def test_collect_empty_and_partial_run(tmp_path):
    runs, cache = tmp_path / "runs", tmp_path / "cache"
    (runs / "r1").mkdir(parents=True)
    (runs / "r1" / "h1a_prior.csv").write_text("agent_type,model,diff,ci_lo,ci_hi,ece,pass\nvehicle,prior,-0.1,-0.2,-0.05,0.01,True\n")
    (runs / "r1" / "h1b_cue.csv").write_text("agent_type,model,diff,ci_lo,ci_hi,ece,pass\nvehicle,cue,-0.3,-0.4,-0.2,0.01,True\n")
    (runs / "r1" / "loco_seeds.csv").write_text("agent_type,h5_pass,G_prior_between,G_cue_between,seed\n"
                                                 "vehicle,True,0.01,0.002,0\nvehicle,False,0.012,0.003,1\n")
    (runs / "empty").mkdir()
    assert [r["name"] for r in list_runs(runs)] == ["r1"]       # 빈 폴더는 목록에서 뺀다
    d = collect_run(runs, cache, "r1")
    json.dumps(d)                                               # JSON 으로 보낼 수 있어야 한다 (NaN 없음)
    gates = {g["title"]: g["status"] for g in d["gates"]}
    assert gates["H1 사전확률·단서"] == "pass"
    assert gates["H5 도시 LOCO"] == "fail"                      # 통과 비율 50% < 80%
    assert gates["데이터 확보"] == "pending"
    assert d["loco_summary"][0]["h5_pass_rate"] == 0.5
    assert d["eval2"] is None


def test_reports_and_blind_guard(tmp_path):
    import pandas as pd
    from nursurp.monitor.collect import _review, collect_reports
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "a.md").write_text("# 제목 A\n본문")
    (tmp_path / "reports" / "SUMMARY.md").write_text("# 요약\n")
    rs = collect_reports(tmp_path / "reports")
    assert [r["file"] for r in rs] == ["SUMMARY.md", "a.md"] and rs[1]["title"] == "제목 A"
    run = tmp_path / "run"; run.mkdir()
    pd.DataFrame({"review_id": [1, 2], "verdict": ["2", ""], "category": ["맥락 위반", ""],
                  "key_agent": "", "ego_relevant": "", "note": ""}).to_csv(run / "review.csv", index=False)
    rv = _review(run)
    assert rv["n_done"] == 1 and not rv["complete"] and rv["interim"] == []

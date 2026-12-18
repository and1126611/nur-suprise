"""클립 단위 병렬 실행 (macOS spawn 방식 전제).

- 작업자 1개 = 클립 1개. fn 은 모듈 최상위 함수여야 한다 (spawn 은 pickle 로 전달).
- 호출 스크립트는 반드시 `if __name__ == "__main__":` 가드 안에서 실행한다.
- 작업자 안에서는 BLAS 스레드를 1로 고정해 과구독을 막는다.
- Python 3.10 호환: max_tasks_per_child(3.11+)는 쓰지 않는다.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Iterable

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(x, **k):
        return x

_BLAS_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def _init_worker():
    for k in _BLAS_VARS:
        os.environ[k] = "1"


def _timed(fn, arg):
    t = time.time()
    out = fn(arg)
    return out, time.time() - t


def run_per_clip(fn: Callable, items: Iterable, workers: int = 8,
                 failure_log: str | Path | None = None, desc: str = "") -> list:
    """fn(item) 결과 목록. 실패한 항목은 failure_log(jsonl)에 기록하고 계속 진행."""
    items = list(items)
    results, failed, times = [], [], []
    if workers <= 1:
        for it in tqdm(items, desc=desc):
            try:
                out, dt = _timed(fn, it)
                results.append(out)
                times.append(dt)
            except Exception as e:  # noqa: BLE001
                failed.append({"item": str(it), "error": repr(e), "tb": traceback.format_exc()})
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(workers, mp_context=ctx, initializer=_init_worker) as ex:
            futs = {ex.submit(_timed, fn, it): it for it in items}
            for f in tqdm(as_completed(futs), total=len(futs), desc=desc):
                try:
                    out, dt = f.result()
                    results.append(out)
                    times.append(dt)
                except Exception as e:  # noqa: BLE001
                    failed.append({"item": str(futs[f]), "error": repr(e)})
    if failed and failure_log:
        p = Path(failure_log)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="utf-8") as f:
            for r in failed:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if times:
        import numpy as np
        print(f"[{desc}] ok={len(results)} failed={len(failed)} "
              f"sec/item median={np.median(times):.2f} p90={np.percentile(times, 90):.2f}")
    return results

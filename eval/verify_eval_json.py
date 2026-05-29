"""
verify_eval_json.py — 快速檢查 eval JSON 之分數有效性

用法:
  python eval/verify_eval_json.py outputs/eval_text2sql_test_v2_header.json
  python eval/verify_eval_json.py outputs/eval_text2sql_test_v2_*.json

健全性檢查 (6 項):
  1. 樣本數 = 2052 (test_v2) 或 預期值
  2. 無 .ckpt 殘留 (代表正常收尾)
  3. EX 評估全部完成 (none_ex == 0)
  4. 預測非空率 >= 95% (推論未 OOM / crash)
  5. EX 非極端值 (0 < EX < 100%)
  6. EX 是否達 90% 企業可用門檻

Wilson 95% CI: 對總 EX 額外輸出區間估計, 報告時用 "EX = X% (95% CI: A%-B%)"

Exit code: 0 全 PASS / 1 有任何 FAIL / 2 檔案問題
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for binomial proportion (95% CI by default)."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def verify(path: str) -> int:
    p = Path(path)
    if not p.exists():
        print(f"[FAIL] 檔案不存在: {path}")
        return 2

    ckpt = p.with_suffix(p.suffix + ".ckpt")
    with open(p, encoding="utf-8") as f:
        d = json.load(f)

    details = d.get("details", [])
    n = len(details)
    ex = sum(1 for x in details if x.get("ex_correct") is True)
    em = sum(1 for x in details if x.get("em_correct") is True)
    empty = sum(1 for x in details if not x.get("pred_sql"))
    none_ex = sum(1 for x in details if x.get("ex_correct") is None)
    cfg = d.get("eval_config", {})
    t = d.get("inference_timing", {})
    summary = d.get("summary", {})

    ex_lo, ex_hi = wilson_ci(ex, n) if n > 0 else (0.0, 0.0)

    print(f"\n========== {p.name} ==========")
    print(f"[config]")
    print(f"  mode:   {cfg.get('prompt_mode')}")
    print(f"  gold:   {cfg.get('gold_path')}")
    print(f"  model:  {cfg.get('model_path')}")
    print(f"[timing]")
    print(f"  total:  {t.get('total_min')} min ({t.get('total_sec')} s)")
    print(f"  mean:   {t.get('mean_sec')} s/筆  |  p95: {t.get('p95_sec')} s  |  max: {t.get('max_sec')} s")
    if summary:
        print(f"[summary (from JSON)]")
        for k_, v_ in summary.items():
            print(f"  {k_}: {v_}")
    print(f"[手算驗證]")
    print(f"  筆數:        {n}")
    print(f"  EX:          {ex}  ({ex/n*100:.2f}%)" if n else "  EX: n/a")
    print(f"  EM:          {em}  ({em/n*100:.2f}%)" if n else "  EM: n/a")
    print(f"  預測為空:    {empty}  ({empty/n*100:.2f}%)" if n else "  預測為空: n/a")
    print(f"  EX=None:     {none_ex}")
    print(f"  Wilson 95% CI for EX: [{ex_lo*100:.2f}%, {ex_hi*100:.2f}%]")

    expected_n = 2052 if "test_v2" in p.name or "val_v2" in p.name else None

    print(f"[健全性]")
    checks = []
    if expected_n is not None:
        ok = n == expected_n
        checks.append(ok)
        print(f"  [{'OK' if ok else 'FAIL'}] 樣本數 == {expected_n} (實際 {n})")
    ok = not ckpt.exists()
    checks.append(ok)
    print(f"  [{'OK' if ok else 'FAIL'}] 無 .ckpt 殘留 ({'存在' if ckpt.exists() else '已清除'})")
    ok = none_ex == 0
    checks.append(ok)
    print(f"  [{'OK' if ok else 'FAIL'}] EX 評估全完成 (ex_correct=None: {none_ex})")
    ok = n > 0 and empty / n < 0.05
    checks.append(ok)
    print(f"  [{'OK' if ok else 'WARN'}] 預測非空率 ≥ 95% (空率 {empty/n*100:.2f}%)" if n else "")
    ok = n > 0 and 0 < ex < n
    checks.append(ok)
    print(f"  [{'OK' if ok else 'FAIL'}] EX 非極端值 (0 < EX < 100%)")
    if n > 0:
        ok = ex / n >= 0.9
        print(f"  [{'PASS' if ok else 'BELOW'}] EX ≥ 90% 企業可用門檻 ({ex/n*100:.2f}%)")

    return 0 if all(checks) else 1


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2

    rc = 0
    for arg in sys.argv[1:]:
        rc = max(rc, verify(arg))
    return rc


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
aggregate_eval.py
SAMPLE_ERP Text-to-SQL 評估彙總腳本 — 讀取 outputs/eval_text2sql_*.json，
輸出 stdout 對照表 + Markdown 彙總（outputs/eval_text2sql_summary.md）。

主要表格：
  1. test 切分 × 4 prompt modes（EX / EM / 平均 prompt token / 平均推論時間）
     → 對應論文 §3.6.4 prompt 模式消融
  2. 跨切分對照（header mode）：test / val 之 EX / EM
     → 對應論文 §3.6.5 過擬合驗證之「驗證集／測試集差距」檢查
  3. test (header) by view
  4. test (header) by difficulty

執行流程：
  bash eval/run_eval_batch.sh        # 跑完 5 個 eval run，產出 5 個 JSON
  python eval/aggregate_eval.py      # 本腳本：把 5 個 JSON 彙總成 4 個表格
"""

# ─── 標準函式庫 ────────────────────────────────────────────────
import glob              # 用 glob 找 outputs/eval_text2sql_*.json
import json
import os
import re                # 從檔名 / SQL 文字擷取 short_name 與 view 名稱
from collections import defaultdict


# ─── 路徑常數 ──────────────────────────────────────────────────
OUT_DIR = "outputs"
SUMMARY_MD = "outputs/eval_text2sql_summary.md"   # Markdown 彙總輸出


def load_eval(path):
    """讀 eval JSON。失敗時讓 caller 用 try/except 處理（不在這裡 catch）。"""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def parse_filename(path):
    """從檔名擷取 (short_name, mode)，依約定的 eval_text2sql_<short>_<mode>.json 格式。

    範例：
      eval_text2sql_test_header.json   → ("test", "header")
      eval_text2sql_val_header.json    → ("val", "header")
      eval_text2sql_test_rules.json    → ("test", "rules")
      不符合格式者 → (None, None)，由 caller 跳過
    """
    # 支援 eval_text2sql_<short>_<mode>.json
    m = re.search(r"eval_text2sql_([^_]+)_(header|rules|schema|full)\.json$", path)
    if not m:
        return None, None
    return m.group(1), m.group(2)


def fmt_pct(num, den):
    """把 num/den 格式化成 'XX.XX%'；分母為 0 時回傳 '—'（避免除零）。"""
    if den == 0:
        return "—"
    return f"{100*num/den:5.2f}%"


def overall_stats(data):
    """從 eval JSON 抽出整體統計：n（題數）、ex（EX 通過數）、em（EM 通過數）、
    avg_time（平均推論時間）、prompt_tok（prompt token 平均數）。

    為何要看 'ex_correct' 與 'execution_correct' 兩個 key？
      → eval__9views_v0409_deid 與後續腳本的 details 欄位命名略有差異，
        這裡同時支援兩種命名以兼容歷史 eval JSON。
    """
    # details 是逐筆評估結果；舊版用 'results' 命名，新版用 'details'
    details = data.get("details", []) or data.get("results", [])
    n = len(details)
    if n == 0:
        return {"n": 0, "ex": 0, "em": 0}
    # EX = 預測 SQL 在 DB 執行的結果集與 gold 完全一致的筆數
    ex = sum(1 for d in details if d.get("ex_correct") or d.get("execution_correct"))
    # EM = 預測 SQL 字面（正規化後）與 gold 完全一致的筆數
    em = sum(1 for d in details if d.get("em_correct") or d.get("exact_match"))
    # 計算平均推論時間（若 details 內有 elapsed_sec 或 inference_time 欄位）
    times = [d.get("elapsed_sec") or d.get("inference_time") for d in details if d.get("elapsed_sec") or d.get("inference_time")]
    avg_time = sum(times) / len(times) if times else None
    # prompt token 平均數從 eval_config 取（evaluate_prompt_modes.py 寫入）
    prompt_tok = data.get("eval_config", {}).get("prompt_token_mean")
    return {"n": n, "ex": ex, "em": em, "avg_time": avg_time, "prompt_tok": prompt_tok}


def by_view(data):
    """依檢視表（V_SalesOrder / V_PurchaseOrder / ...）分組統計 EX/EM。

    對應論文表 4-2「逐檢視表 EX 表現」之資料來源。
    從 gold_sql 用 regex 擷取 'dbo.V_xxxx' 為 view 名稱；找不到的歸為 'OTHER'。
    """
    details = data.get("details", []) or data.get("results", [])
    # defaultdict 自動初始化每個 view 為 {n, ex, em} 計數器
    g = defaultdict(lambda: {"n": 0, "ex": 0, "em": 0})
    for d in details:
        # 取 gold SQL 文字（多種 key 名都支援）
        sql = d.get("gold_sql") or d.get("gold") or d.get("query") or ""
        # 從 SQL 中擷取 V_xxx 形式的 View 名稱
        m = re.search(r"dbo\.(V_\w+)", sql)
        view = m.group(1) if m else "OTHER"
        g[view]["n"] += 1
        if d.get("ex_correct") or d.get("execution_correct"):
            g[view]["ex"] += 1
        if d.get("em_correct") or d.get("exact_match"):
            g[view]["em"] += 1
    return g


def by_difficulty(data):
    """依難度（easy / medium / hard / extra）分組統計 EX/EM。

    對應論文表 4-3「各難度 EX 表現」之資料來源；
    用於 §3.6.5 第 2 項過擬合檢查（驗證難度分布是否單調崩潰）。
    difficulty 由訓練資料源（en_v21）已標註好，這裡直接讀 details 之 difficulty 欄位。
    """
    details = data.get("details", []) or data.get("results", [])
    g = defaultdict(lambda: {"n": 0, "ex": 0, "em": 0})
    for d in details:
        diff = d.get("difficulty") or "?"   # 缺少 difficulty 標記者歸為 '?'
        g[diff]["n"] += 1
        if d.get("ex_correct") or d.get("execution_correct"):
            g[diff]["ex"] += 1
        if d.get("em_correct") or d.get("exact_match"):
            g[diff]["em"] += 1
    return g


def main():
    """主流程：glob 收集 → parse 檔名 → 載入 → 計算 4 張表 → 印 stdout + 寫 MD。"""
    # ─── 1. Glob 收集所有符合命名的 eval JSON ───
    files = sorted(glob.glob(f"{OUT_DIR}/eval_text2sql_*.json"))
    if not files:
        print(f"[ERROR] {OUT_DIR}/eval_text2sql_*.json 找不到任何檔案 — 先跑 eval/run_eval_batch.sh")
        return

    # ─── 2. 載入每個檔案，分別計算 overall / by_view / by_diff ───
    # all_results: dict[(short, mode)] → {path, data, overall, by_view, by_diff}
    all_results = {}
    for path in files:
        short, mode = parse_filename(path)
        if not short:
            continue                    # 不符檔名規則：跳過（不視為錯誤）
        try:
            data = load_eval(path)
        except Exception as e:
            # JSON 解析失敗：印出原因但繼續處理其他檔案（不終止）
            print(f"[skip] {path}: {e}")
            continue
        key = (short, mode)
        all_results[key] = {
            "path": path,
            "data": data,
            "overall": overall_stats(data),
            "by_view": by_view(data),
            "by_diff": by_difficulty(data),
        }

    # md_lines 累積 Markdown 內容，最後寫入 SUMMARY_MD
    md_lines = ["# SAMPLE_ERP Text-to-SQL Eval Summary\n"]

    # ─── TABLE 1：test 切分 × 4 prompt modes ───
    # 對應論文 §3.6.4 prompt 模式消融（表 4-5）
    # 用途：驗證 header（裸提示）EX 與其他模式接近，證明資料結構已內化於參數
    print("\n" + "=" * 80)
    print("  TABLE 1 — test set × 4 prompt modes (prompt sensitivity)")
    print("=" * 80)
    md_lines.append("\n## Table 1 — test set × 4 prompt modes\n")
    header = f"{'Mode':<10} {'N':>5} {'EX':>10} {'EM':>10} {'AvgTime(s)':>12} {'PromptTok':>10}"
    print(header)
    print("-" * len(header))
    md_lines.append("| Mode | N | EX | EM | Avg Time (s) | Prompt Token (avg) |")
    md_lines.append("|---|---:|---:|---:|---:|---:|")
    # 依固定順序 header → rules → schema → full 列出
    for mode in ["header", "rules", "schema", "full"]:
        r = all_results.get(("test", mode))
        if not r:
            # 缺檔：印「缺」並在 MD 表格用 '—' 占位（讓對照表結構完整）
            print(f"{mode:<10} 缺")
            md_lines.append(f"| {mode} | — | — | — | — | — |")
            continue
        o = r["overall"]
        # EX/EM 格式：絕對數 + 百分比（例：1904/2052 (92.79%)）
        ex_s = f"{o['ex']}/{o['n']} ({fmt_pct(o['ex'], o['n'])})"
        em_s = f"{o['em']}/{o['n']} ({fmt_pct(o['em'], o['n'])})"
        t_s = f"{o['avg_time']:.2f}" if o["avg_time"] else "—"
        p_s = f"{o['prompt_tok']:.0f}" if o["prompt_tok"] else "—"
        print(f"{mode:<10} {o['n']:>5} {ex_s:>10} {em_s:>10} {t_s:>12} {p_s:>10}")
        md_lines.append(f"| {mode} | {o['n']} | {ex_s} | {em_s} | {t_s} | {p_s} |")

    # ─── TABLE 2：跨切分 EX/EM 對照（test vs val，header mode）───
    # 對應論文 §3.6.5 第 1 項過擬合檢查：驗證集與測試集 EX 差距 < 3 pp 視為健康
    print("\n" + "=" * 80)
    print("  TABLE 2 — Cross-split EX/EM (header mode)")
    print("=" * 80)
    md_lines.append("\n## Table 2 — Cross-split EX/EM (header mode)\n")
    header = f"{'Set':<14} {'N':>5} {'EX':>14} {'EM':>14}"
    print(header)
    print("-" * len(header))
    md_lines.append("| Set | N | EX | EM |")
    md_lines.append("|---|---:|---:|---:|")
    for short in ["test", "val"]:
        r = all_results.get((short, "header"))
        if not r:
            print(f"{short:<14} 缺")
            md_lines.append(f"| {short} | — | — | — |")
            continue
        o = r["overall"]
        ex_s = f"{o['ex']}/{o['n']} ({fmt_pct(o['ex'], o['n'])})"
        em_s = f"{o['em']}/{o['n']} ({fmt_pct(o['em'], o['n'])})"
        print(f"{short:<14} {o['n']:>5} {ex_s:>14} {em_s:>14}")
        md_lines.append(f"| {short} | {o['n']} | {ex_s} | {em_s} |")

    # ─── TABLE 3：test (header) by view ───
    # 對應論文表 4-2「逐檢視表 EX 表現」
    # 用途：§3.6.5 第 3 項過擬合檢查 — 任一檢視表低於整體 −10 pp 須回饋至資料層
    print("\n" + "=" * 80)
    print("  TABLE 3 — test (header) by view")
    print("=" * 80)
    md_lines.append("\n## Table 3 — test (header) by view\n")
    r = all_results.get(("test", "header"))
    if r:
        bv = r["by_view"]
        header = f"{'View':<20} {'N':>5} {'EX':>14} {'EM':>14}"
        print(header)
        print("-" * len(header))
        md_lines.append("| View | N | EX | EM |")
        md_lines.append("|---|---:|---:|---:|")
        # 按 view 名字母順序列出（便於跨版本比對）
        for view in sorted(bv.keys()):
            x = bv[view]
            ex_s = f"{x['ex']}/{x['n']} ({fmt_pct(x['ex'], x['n'])})"
            em_s = f"{x['em']}/{x['n']} ({fmt_pct(x['em'], x['n'])})"
            print(f"{view:<20} {x['n']:>5} {ex_s:>14} {em_s:>14}")
            md_lines.append(f"| {view} | {x['n']} | {ex_s} | {em_s} |")

    # ─── TABLE 4：test (header) by difficulty ───
    # 對應論文表 4-3「各難度 EX 表現」
    # 用途：§3.6.5 第 2 項過擬合檢查 — 不應出現 easy ≫ medium ≫ hard ≫ extra 的單調崩潰
    print("\n" + "=" * 80)
    print("  TABLE 4 — test (header) by difficulty")
    print("=" * 80)
    md_lines.append("\n## Table 4 — test (header) by difficulty\n")
    if r:
        bd = r["by_diff"]
        header = f"{'Difficulty':<12} {'N':>5} {'EX':>14} {'EM':>14}"
        print(header)
        print("-" * len(header))
        md_lines.append("| Difficulty | N | EX | EM |")
        md_lines.append("|---|---:|---:|---:|")
        # 按 Spider 標準難度順序列出：easy → medium → hard → extra
        for diff in ["easy", "medium", "hard", "extra"]:
            if diff not in bd:
                continue
            x = bd[diff]
            ex_s = f"{x['ex']}/{x['n']} ({fmt_pct(x['ex'], x['n'])})"
            em_s = f"{x['em']}/{x['n']} ({fmt_pct(x['em'], x['n'])})"
            print(f"{diff:<12} {x['n']:>5} {ex_s:>14} {em_s:>14}")
            md_lines.append(f"| {diff} | {x['n']} | {ex_s} | {em_s} |")

    # ─── 寫 Markdown 彙總（給論文寫作直接拷貝表格用）───
    with open(SUMMARY_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))
    print(f"\n[OK] Markdown 彙總已存：{SUMMARY_MD}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
evaluate_prompt_modes.py
SAMPLE_ERP Text-to-SQL 推論與評估腳本 — 支援四種 prompt 模式

支援之 --prompt-mode：
  - header : HEADER only（與訓練 E3、預設推論一致）
  - rules  : HEADER + BUSINESS_RULES（從 training_info.system_prompt_epoch2 取得）
  - schema : HEADER + FULL_SCHEMA（由 epoch1 - epoch2 之 RULES 區段衍生）
  - full   : HEADER + FULL_SCHEMA + BUSINESS_RULES（從 system_prompt_epoch1 取得）

Schema 與 Rules 直接由 training_info.json 載入，不在本腳本中複製貼上，
避免訓練端規則更新時 eval 端漏同步。

用途：論文 §3.6.4 prompt 模式消融 — 同一 final_model 跑四種 mode，比較
  (a) EX/EM 分數變化、(b) prompt token 數膨脹、(c) 平均推論時間，
  驗證「Schema 已內化」之主張。

每筆推論的 elapsed seconds 與 gen_tokens 一併寫入 details；
eval_config 包含 prompt_mode、prompt_token、inference time 統計
（mean / median / p95 / max / total）。

繼承：eval__9views_v0409_deid 之 SQL parser、EM/EX 評估、checkpoint 工具

用法（搭配 train_text2sql.py 之輸出）：
  # 主測試集 × header（推薦先跑這個）
  python eval/evaluate_prompt_modes.py \
      --model outputs/models/SAMPLE_ERP_text2sql/final_model \
      --gold data/sample_erp/split/split_811_test.json \
      --output outputs/eval_text2sql_test_header.json \
      --db-trusted

  # rules / schema / full 模式只改 --prompt-mode 與 --output 即可
  # 整批 4 mode + 跨切分對照請用 eval/run_eval_batch.sh
"""

# ─── 標準函式庫 ────────────────────────────────────────────────
import argparse        # 解析 --model / --gold / --prompt-mode 等 CLI 旗標
import gc              # 推論過程中每 50 筆做一次 GC，釋放 KV-cache 等暫存
import json            # 讀 gold / training_info、寫 eval 結果與 checkpoint
import os              # 路徑組合、目錄建立
import statistics      # 計算 inference time 的 mean/median
import sys             # 異常時 sys.exit；路徑插入
import time            # 每筆推論計時

# 重用 v0409_deid 的 SQL parser、EM/EX/component 評估、checkpoint 工具
# 這是繼承自 9-view 時代的舊 eval 模組，已驗證可靠，沿用避免重新實作 EX 比對邏輯
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from eval__9views_v0409_deid import (  # noqa: E402
    extract_sql_from_output,   # 從模型自由文字輸出擷取乾淨 SQL（regex 找 SELECT/WITH）
    save_checkpoint, load_checkpoint, remove_checkpoint,   # 中斷續跑用
    evaluate,                  # 核心 EX/EM 比對 → 回傳 details + 統計
)


# ============================================================
# Prompt 常數（與 train__*.py 之 HEADER 對齊）
# rules / full 模式之 prompt 改自 training_info.json 載入，不在此寫死
# ============================================================
# ★ HEADER 必須與 train_text2sql.py 之 HEADER 完全一致（字面比對）
# 因為 schema-only 模式要從 epoch1 字串中扣除 RULES_TAIL，靠 HEADER 為錨點
HEADER = (
    "You are an expert T-SQL assistant for SAMPLE_ERP database (SQL Server). "
    "Generate ONLY the SQL query. Do not explain."
)

# Alpaca 提示詞模板，與訓練時一致（§3.4.2 提示詞格式）
ALPACA_TEMPLATE = "### Instruction:\n{sys}\n\n### Input:\n{q}\n\n### Response:\n"
# 停止字串：當模型生成出新一輪 ### Instruction:（不該發生但偶爾會）就截斷
ALPACA_STOP_STRINGS = ["### Instruction:", "\n### ", "</s>"]

DEFAULT_BASE_MODEL = "meta-llama/Llama-3.1-8B"
MAX_NEW_TOKENS     = 200    # ★ 從 300 縮減：實測 SAMPLE_ERP gold SQL 95th percentile < 180 tokens

PROMPT_MODES = ("header", "rules", "schema", "full")
# 各 mode 對應 training_info.json 內的 prompt 欄位名稱
MODE_TO_INFO_KEY = {
    "header": "system_prompt_epoch3",   # E3 訓練用：HEADER only
    "rules":  "system_prompt_epoch2",   # E2 訓練用：HEADER + RULES
    "schema": None,                     # 沒有對應訓練階段，需要 derive
    "full":   "system_prompt_epoch1",   # E1 訓練用：HEADER + SCHEMA + RULES
}


def _derive_schema_only(epoch1: str, epoch2: str) -> str:
    """從 epoch1（HEADER+SCHEMA+RULES）扣除 epoch2 中的 RULES 區段，
    得到 HEADER+SCHEMA（schema-only）prompt。

    假設：
      epoch1 = HEADER + sep + SCHEMA + sep + RULES_TAIL
      epoch2 = HEADER + sep + RULES_TAIL
    其中 RULES_TAIL 為兩者共同的尾段（業務規則）。

    作法：取出 epoch2 之 HEADER 之後內容（即 RULES_TAIL），
    從 epoch1 中尋找此 RULES_TAIL 並移除，剩下即為 HEADER + SCHEMA。

    為何要 derive 而不是直接存進 training_info？因為 schema-only 沒有對應的訓練階段，
    若硬塞進 training_info 會誤導後續讀取者。本研究的「四模式消融」中，schema 模式
    是純推論時的人工合成，用來隔離資料結構顯式提示的邊際貢獻。
    """
    # 找 epoch2 中 HEADER 之後的內容（RULES_TAIL，去除前後空白）
    if not epoch2.startswith(HEADER):
        # fallback：HEADER 可能不在最開頭（例如後續修改格式），以子串搜尋為錨點
        idx = epoch2.find(HEADER)
        if idx < 0:
            raise RuntimeError("schema mode: HEADER 未出現於 epoch2，無法萃取 RULES_TAIL")
        rules_tail = epoch2[idx + len(HEADER):].lstrip("\n").strip()
    else:
        rules_tail = epoch2[len(HEADER):].lstrip("\n").strip()

    # 從 epoch1 移除 rules_tail（含其前置分隔換行）
    # 嘗試多種分隔符常見組合，因 build_system_prompt_* 使用 "\n\n".join 拼接
    for sep in ("\n\n" + rules_tail, "\n" + rules_tail, rules_tail):
        if sep in epoch1:
            schema_only = epoch1.replace(sep, "").rstrip()
            return schema_only
    # 找不到 rules_tail：可能訓練端與 eval 端 HEADER 不一致，直接 raise 強迫修正
    raise RuntimeError(
        "schema mode: 無法在 epoch1 中找到 epoch2 之 RULES_TAIL，無法衍生 schema-only prompt。\n"
        f"  epoch1 length={len(epoch1)}, epoch2 length={len(epoch2)}, rules_tail length={len(rules_tail)}"
    )


def resolve_system_prompt(mode: str, info: dict) -> str:
    """依 mode 從 training_info.json 解析 system prompt。

    header 模式為了向下相容（訓練腳本可能漏存 epoch3），優先用 HEADER 常數，
    再退回 info['system_prompt_inference'] / info['system_prompt']。
    rules / full 模式必須能從 training_info.json 取得對應 epoch 字串，否則 error。
    schema 模式：由 epoch1（含 schema+rules）扣除 epoch2 之 rules 區段衍生。
    """
    # header 模式：直接用本檔的 HEADER 常數，避免 training_info 缺失
    if mode == "header":
        return HEADER

    # schema 模式：從 epoch1 與 epoch2 衍生（沒有直接存的 schema-only 欄位）
    if mode == "schema":
        epoch1 = info.get("system_prompt_epoch1")
        epoch2 = info.get("system_prompt_epoch2")
        if not (epoch1 and epoch2):
            raise RuntimeError(
                "prompt-mode=schema 需要 training_info.json 同時提供 "
                "'system_prompt_epoch1' 與 'system_prompt_epoch2'，但未找到。\n"
                f"  可用 keys: {[k for k in info if 'prompt' in k.lower()]}"
            )
        return _derive_schema_only(epoch1, epoch2)

    # rules / full 模式：從 MODE_TO_INFO_KEY 查表，直接讀 training_info.json
    info_key = MODE_TO_INFO_KEY[mode]
    sp = info.get(info_key)
    if not sp:
        # 找不到對應欄位：通常是訓練腳本太舊（v0417 之前未存 epoch1/2 prompt）
        raise RuntimeError(
            f"prompt-mode={mode} 需要 training_info.json 提供 {info_key!r}，但未找到。\n"
            f"  請確認模型目錄 training_info.json 是否由 v0417c+ 訓練腳本產出。\n"
            f"  可用 keys: {[k for k in info if 'prompt' in k.lower()]}"
        )
    return sp


# ============================================================
# Inference — 多 prompt 模式 + 每筆計時
# 主要流程：
#   1. 載入 base model（4-bit NF4 量化）+ adapter（PeftModel）
#   2. 對 test_data 逐筆生成 SQL（greedy decoding，max_new_tokens=200）
#   3. 計時每筆 elapsed_sec、gen_tokens、prompt_tokens
#   4. 每 100 筆存 checkpoint，支援中斷續跑
# ============================================================
def run_inference(model_path: str, test_data: list, prompt_mode: str,
                  output_path: str = None, resume: bool = False,
                  base_model_override: str = None):
    """回傳 (predictions, inference_meta)，後者為與 predictions 等長的 list[dict]，
    每筆含 elapsed_sec 與 gen_tokens。"""
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import PeftModel

    # ─── 1. Checkpoint resume：若指定 --resume 且存在 checkpoint，繼續未完成的部分 ───
    existing_preds = []
    existing_meta = []
    start_idx = 0
    if resume and output_path:
        existing_preds, existing_meta = _load_checkpoint_with_meta(output_path)
        if existing_preds:
            start_idx = len(existing_preds)
            print(f"\n  [RESUME] 從 checkpoint 恢復: 已有 {start_idx}/{len(test_data)} 筆")
            # 如果 checkpoint 已涵蓋全部樣本，直接回傳（不必再載入模型）
            if start_idx >= len(test_data):
                return existing_preds, existing_meta

    print(f"\n載入模型: {model_path} ...")

    # ─── 2. 讀取 training_info.json：取 base_model 路徑與三個 epoch 的 system_prompt ───
    info_path = os.path.join(model_path, "training_info.json")
    if os.path.exists(info_path):
        with open(info_path, encoding="utf-8") as f:
            info = json.load(f)
    else:
        print("  [WARN] training_info.json not found, using defaults")
        info = {}

    # base_model 優先順序：CLI 旗標 > training_info > 預設 Llama-3.1-8B
    base_model = base_model_override or info.get("base_model", DEFAULT_BASE_MODEL)
    # 依 mode 解析 system_prompt（header 直接用常數、rules/full 從 info 讀、schema 衍生）
    system_prompt = resolve_system_prompt(prompt_mode, info)

    print(f"  Base model:    {base_model}")
    print(f"  Prompt format: alpaca (forced)")
    print(f"  Prompt mode:   {prompt_mode}")
    print(f"  System prompt: {len(system_prompt)} chars "
          f"({MODE_TO_INFO_KEY[prompt_mode] if prompt_mode != 'header' else 'HEADER constant'})")

    # ─── 3. Tokenizer + Model 載入 ───
    # ★ 推論優化：bf16 載入 + adapter merge → 速度 ~10x（避開 4-bit dequantize + DoRA forward overhead）
    # ★ 若 VRAM 不足（>14GB）回退到 8-bit；4-bit 僅留作極端 fallback
    try:
        # 優先從 adapter 目錄載入 tokenizer（與訓練時一致）
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    except (ValueError, OSError):
        # adapter 目錄沒存 tokenizer → 退回從 base model 載入
        print(f"  [WARN] Tokenizer from {model_path} failed, loading from base: {base_model}")
        tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token   # 與訓練一致

    # 強制釋放殘留 CUDA cache，最大化可用 VRAM
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()                    # 確保所有 CUDA 操作完成才量測 VRAM

    free_gb = torch.cuda.mem_get_info()[0] / 1024**3 if torch.cuda.is_available() else 0
    print(f"  Free VRAM: {free_gb:.1f} GB (after cache clear)")

    # 推論策略：5070 Ti 16 GB 物理上裝不下 bf16 8B（需 ~16.8 GB 含 KV cache + CUDA ctx）
    # 統一走 4-bit NF4 + bnb_compute=bf16 + adapter merge：
    #   - 4-bit 量化權重壓到 ~5 GB
    #   - DoRA adapter 合併進量化基座 → 消除 adapter forward overhead
    #   - bnb_compute=bf16 確保 matmul 精度
    print(f"  Strategy: 4-bit NF4 + DoRA merge (forced, due to 16 GB VRAM constraint)")
    # 量化配置與訓練時相同，確保 EX 比對的環境一致性
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_cfg,
        device_map={"": 0},                         # 全部放 GPU 0；推論不需要 device_map="auto"
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    # 把 DoRA adapter 掛回 base model；推論時不需要 is_trainable=True
    model = PeftModel.from_pretrained(base, model_path)
    # ★ 不做 merge_and_unload：PEFT 對 4-bit + DoRA 的 merge 在當前版本會靜默
    # 失效（dequant→merge→requant 過程抹除 DoRA 的 m 向量效果），
    # 導致 adapter 完全不起作用、模型退回 base zero-shot 行為。
    # 保留 PeftModel forward 路徑：速度約 45 s/筆，但 EX 結果可信。
    # 這是論文 §4.1.4 提到的「推論延遲 41 秒／筆」之根本原因之一
    print("  Using PeftModel directly (DoRA adapter forward path; ~45 s/筆 but correct)")

    model.eval()                                    # 切換到推論模式（關閉 dropout 等）
    # 推論時要啟用 KV-cache（與訓練時的 use_cache=False 相反）
    if hasattr(model, "config"):
        model.config.use_cache = True
    if hasattr(model, "generation_config"):
        model.generation_config.use_cache = True

    # ─── 4. 預先 tokenize 一筆樣本 prompt，回報長度給使用者參考 ───
    sample_q = test_data[0]["question"]
    sample_prompt = ALPACA_TEMPLATE.format(sys=system_prompt, q=sample_q)
    sample_tokens = len(tokenizer(sample_prompt)["input_ids"])
    print(f"\n模型載入完成，開始推論 {len(test_data)} 筆 ...")
    print(f"  Sample prompt tokens: {sample_tokens}, max_new_tokens: {MAX_NEW_TOKENS}")
    if start_idx > 0:
        print(f"  從第 {start_idx + 1} 筆繼續（前 {start_idx} 筆從 checkpoint 恢復）")

    # ─── 5. 偵測 transformers 版本是否支援 generate(stop_strings=...) ───
    # 4.39.0+ 引入 stop_strings 參數，可在生成時即時中斷；舊版只能事後切字串
    gen_supports_stop_strings = False
    try:
        import transformers
        from packaging import version as _pkgv
        gen_supports_stop_strings = (
            _pkgv.parse(getattr(transformers, "__version__", "0.0.0"))
            >= _pkgv.parse("4.39.0")
        )
    except Exception:
        gen_supports_stop_strings = False
    print(f"  Alpaca stop_strings support: {gen_supports_stop_strings}")

    # ─── 6. 主迴圈：逐筆推論 ───
    predictions = list(existing_preds)              # 從 checkpoint 恢復的部分（若無則空）
    inference_meta = list(existing_meta)
    error_count = 0
    CHECKPOINT_INTERVAL = 100                       # 每 100 筆寫一次 checkpoint（中斷可續跑）
    CACHE_CLEAR_INTERVAL = 50                       # 每 50 筆做 gc + empty_cache 避免 OOM

    for i in range(start_idx, len(test_data)):
        question = test_data[i]["question"]
        gen_tokens = 0
        prompt_tokens = 0
        t0 = time.time()                            # 該筆計時起點

        try:
            # 6a. 組 prompt 並 tokenize
            prompt = ALPACA_TEMPLATE.format(sys=system_prompt, q=question)
            inputs = tokenizer(prompt, return_tensors="pt",
                               add_special_tokens=True).to(model.device)
            prompt_tokens = inputs["input_ids"].shape[1]

            # 6b. 設定生成參數：greedy decoding（do_sample=False），保證可重現
            gen_kwargs = dict(
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,                    # greedy；論文 EX 評估的標準作法
                pad_token_id=tokenizer.eos_token_id,
            )
            # 新版 transformers 支援 stop_strings 即時中斷，可節省 ~10–20% 推論時間
            if gen_supports_stop_strings:
                gen_kwargs["stop_strings"] = ALPACA_STOP_STRINGS
                gen_kwargs["tokenizer"] = tokenizer

            # 6c. 模型生成（no_grad 避免不必要的梯度計算）
            with torch.no_grad():
                outputs = model.generate(**inputs, **gen_kwargs)

            # 6d. 統計生成 token 數：output 總長度 - prompt 長度
            gen_tokens = outputs[0].shape[0] - inputs["input_ids"].shape[1]
            # 只取生成的部分（去掉 prompt）
            generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
            raw_output = tokenizer.decode(generated_ids,
                                          skip_special_tokens=True).strip()

            # 6e. 後處理：若模型開始新的 Instruction turn（少數 Base 模型行為），切掉
            # 這是新版 transformers 沒支援 stop_strings 時的補救
            for stop in ["### Instruction:", "\n### "]:
                idx = raw_output.find(stop)
                if idx > 0:
                    raw_output = raw_output[:idx].strip()

            # 6f. 用 extract_sql_from_output 把 raw_output 切成乾淨 SQL（regex 找 SELECT/WITH）
            pred_sql = extract_sql_from_output(raw_output)
            predictions.append(pred_sql)
            # 明確 del 釋放 tensor（PEFT + 4bit 場景對 VRAM 緊張，越早釋放越好）
            del inputs, outputs, generated_ids
        except Exception as e:
            # 推論異常時不終止整批，記為空 SQL（EX/EM 必然 0），繼續下一筆
            error_count += 1
            predictions.append("")
            print(f"\n  [ERROR] 第 {i+1} 筆推論失敗: {type(e).__name__}: {e}")
            print(f"    Q: {question[:80]}")
            # 異常路徑下變數可能未定義，try/except 包起來避免 secondary exception
            try:
                del inputs
            except NameError:
                pass
            try:
                del outputs
            except NameError:
                pass

        # 該筆計時結束、記錄 meta 資料
        elapsed = time.time() - t0
        inference_meta.append({
            "elapsed_sec":   round(elapsed, 3),
            "gen_tokens":    int(gen_tokens),
            "prompt_tokens": int(prompt_tokens),
        })

        # 6g. 進度顯示：每筆都印（讓使用者掌握進度），第 1 筆額外估剩餘時間
        print(f"  第 {i+1}/{len(test_data)} 筆: {elapsed:.1f}s, prompt {prompt_tokens} tk, 生成 {gen_tokens} tk", flush=True)
        if i == start_idx:
            remaining = len(test_data) - start_idx
            est = elapsed * remaining / 60
            print(f"  預估剩餘時間: {est:.1f} 分鐘")
        # 每 20 筆印一次「近 20 筆平均」做為穩定性指標
        if (i + 1) % 20 == 0 or (i + 1) == len(test_data):
            recent = [m["elapsed_sec"] for m in inference_meta[-20:]]
            avg = sum(recent) / len(recent) if recent else 0.0
            print(f"  已推論: {i+1}/{len(test_data)} (近 20 筆平均 {avg:.1f}s)"
                  + (f" [errors: {error_count}]" if error_count else ""),
                  flush=True)

        # 6h. 每 50 筆清一次 CUDA cache，避免 KV-cache 累積導致 OOM
        if (i + 1) % CACHE_CLEAR_INTERVAL == 0:
            torch.cuda.empty_cache()
            gc.collect()

        # 6i. 每 100 筆寫 checkpoint（含 inference_meta），中斷時可從此點續跑
        if output_path and (i + 1) % CHECKPOINT_INTERVAL == 0:
            ckpt_path = _save_checkpoint_with_meta(predictions, inference_meta, output_path)
            print(f"  [CHECKPOINT] 已儲存 {len(predictions)} 筆至 {ckpt_path}")

    # 推論全部完成：刪除 checkpoint（最終結果由上層儲存）
    if output_path:
        remove_checkpoint(output_path)

    if error_count:
        print(f"\n  [WARN] 推論過程中 {error_count} 筆失敗，以空字串記錄")

    return predictions, inference_meta


# ============================================================
# Checkpoint with timing meta
# checkpoint 機制設計目的：50 筆/小時 × 2,052 筆 ≈ 23 小時，
# 中途斷電 / Windows 自動更新 / 過熱保護觸發都不能讓 23 小時的工作付諸東流
# ============================================================
def _checkpoint_path(output_path: str) -> str:
    """從 output_path 衍生 checkpoint 路徑：xxx.json → xxx_checkpoint.json。"""
    base, ext = os.path.splitext(output_path)
    return f"{base}_checkpoint{ext}"


def _save_checkpoint_with_meta(predictions: list, meta: list, output_path: str) -> str:
    """擴充版 checkpoint：同時保留 inference timing。

    與舊版只存 predictions 的 save_checkpoint 不同，此版本連帶把每筆的 elapsed_sec
    存進去；resume 後仍能算正確的時間統計（不會因為斷點而漏掉前段時間）。
    """
    ckpt_path = _checkpoint_path(output_path)
    with open(ckpt_path, "w", encoding="utf-8") as f:
        json.dump({
            "predictions":    predictions,
            "inference_meta": meta,
            "count":          len(predictions),
        }, f, ensure_ascii=False)
    return ckpt_path


def _load_checkpoint_with_meta(output_path: str):
    """回傳 (predictions, meta)。若舊版 checkpoint 無 meta，meta 補空 dict。"""
    ckpt_path = _checkpoint_path(output_path)
    if not os.path.exists(ckpt_path):
        return [], []
    with open(ckpt_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    preds = data.get("predictions", [])
    meta = data.get("inference_meta")
    # 向下相容：舊版只存 predictions 沒有 meta，補上空 dict 占位以維持長度一致
    if meta is None or len(meta) != len(preds):
        meta = [{"elapsed_sec": None, "gen_tokens": None, "prompt_tokens": None}
                for _ in preds]
    return preds, meta


# ============================================================
# Timing summary
# 把 inference_meta 列表彙整成 mean / median / p95 / max / total 等統計
# 對應論文表 4-4「主基準推論時間統計」之資料來源
# ============================================================
def summarize_timing(meta: list) -> dict:
    """從 meta 列表算出 inference time 的描述性統計（用於 eval_config）。"""
    times = [m["elapsed_sec"] for m in meta if m.get("elapsed_sec") is not None]
    gen   = [m["gen_tokens"] for m in meta if m.get("gen_tokens") is not None]
    if not times:
        return {"n": 0}
    sorted_t = sorted(times)
    # P95 計算：樣本數 < 20 時退化為 max（百分位數的小樣本不穩定）
    p95 = sorted_t[int(len(sorted_t) * 0.95)] if len(sorted_t) >= 20 else sorted_t[-1]
    return {
        "n":              len(times),
        "total_sec":      round(sum(times), 1),
        "total_min":      round(sum(times) / 60, 2),
        "mean_sec":       round(statistics.mean(times), 3),
        "median_sec":     round(statistics.median(times), 3),
        "p95_sec":        round(p95, 3),                          # 95% 樣本快於此值
        "max_sec":        round(max(times), 3),
        "min_sec":        round(min(times), 3),
        "gen_tokens_mean":   round(statistics.mean(gen), 1) if gen else None,
        "gen_tokens_median": int(statistics.median(gen)) if gen else None,
        "gen_tokens_max":    max(gen) if gen else None,
    }


# ============================================================
# Main
# CLI 進入點：解析參數 → 取得 predictions（推論／載入既有預測／重評）→ EX/EM 評估 → 存 JSON
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description="10-view prompt-mode 評估（含每筆推論計時）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # ─── CLI 旗標 ───
    parser.add_argument("--gold",      required=True, help="Gold 測試集 / 驗證集 JSON")
    parser.add_argument("--prompt-mode", choices=PROMPT_MODES, default="header",
                        help="header=HEADER only / rules=HEADER+RULES (E2) / schema=HEADER+SCHEMA / full=HEADER+SCHEMA+RULES (E1)")
    # 三種輸入模式（互斥）：
    #   --model          → 載入模型實際推論
    #   --pred           → 從既有預測 JSON 載入（跳過推論，直接 eval）
    #   --re-eval        → 從既有 eval JSON 載入（更新評分邏輯時用）
    parser.add_argument("--pred",      default=None, help="已有的預測 JSON（跳過推論）")
    parser.add_argument("--re-eval",   default=None, help="從已有的 eval JSON 重新評分")
    parser.add_argument("--model",     default=None, help="DoRA adapter 路徑")
    parser.add_argument("--base-model", default=None,
                        help=f"覆寫 base model（預設讀 training_info 或 {DEFAULT_BASE_MODEL}）")
    parser.add_argument("--resume",    action="store_true")     # 從 checkpoint 續跑
    parser.add_argument("--db-host",   default=r"SHANE\SQLEXPRESS")
    parser.add_argument("--db-name",   default="SAMPLE_ERP")
    parser.add_argument("--db-trusted", action="store_true")    # 啟用 EX 評估（需連 SQL Server）
    parser.add_argument("--output",    default="eval_10views_result.json")
    args = parser.parse_args()

    # ─── 讀取 Gold（測試集／驗證集）───
    with open(args.gold, "r", encoding="utf-8") as f:
        gold_data = json.load(f)
    print(f"Gold 資料: {len(gold_data)} 筆 ({args.gold})")
    print(f"Prompt mode: {args.prompt_mode}")

    inference_meta = None

    # ─── 三條分支：取得 predictions ───
    if args.re_eval:
        # 分支 A：從既有 eval JSON 重新評分（不用重跑推論）
        # 使用情境：EM 比對邏輯更新、EX 連線參數變更，但 predictions 本身可重用
        with open(args.re_eval, "r", encoding="utf-8") as f:
            old_eval = json.load(f)
        predictions = [d["pred_sql"] for d in old_eval["details"]]
        # 同時提取 inference time meta（若舊 eval JSON 有的話）
        inference_meta = [
            {"elapsed_sec":   d.get("inference_time_sec"),
             "gen_tokens":    d.get("gen_tokens"),
             "prompt_tokens": d.get("prompt_tokens")}
            for d in old_eval["details"]
        ]
        print(f"從 {args.re_eval} 提取預測: {len(predictions)} 筆")
    elif args.pred:
        # 分支 B：從預測 JSON 載入（給其他人提交的 predictions 做評分）
        with open(args.pred, "r", encoding="utf-8") as f:
            pred_raw = json.load(f)
        # 容錯：predictions 可能是 list[str]、list[{pred_sql: ...}] 或其他
        if isinstance(pred_raw, list) and pred_raw:
            if isinstance(pred_raw[0], str):
                predictions = pred_raw
            elif isinstance(pred_raw[0], dict):
                predictions = [p.get("pred_sql", "") for p in pred_raw]
            else:
                predictions = [str(p) for p in pred_raw]
        else:
            predictions = []
        print(f"載入預測: {len(predictions)} 筆")
    elif args.model:
        # 分支 C：實際載入模型推論（最常用，主要評估流程）
        predictions, inference_meta = run_inference(
            args.model, gold_data, args.prompt_mode,
            output_path=args.output, resume=args.resume,
            base_model_override=args.base_model,
        )
    else:
        print("ERROR: 需要 --model 或 --pred 或 --re-eval")
        sys.exit(1)

    # ─── Sanity check：predictions 與 gold 必須等長 ───
    assert len(predictions) == len(gold_data), \
        f"predictions ({len(predictions)}) != gold ({len(gold_data)})"

    # ─── DB 連線：若 --db-trusted 旗標啟用，建立 SQL Server 連線供 EX 比對使用 ───
    cursor = None
    if args.db_trusted:
        try:
            import pyodbc
            # Trusted_Connection=yes：使用 Windows 整合驗證（不用打帳密）
            # ODBC Driver 17 for SQL Server 為 Windows 上的標準驅動程式
            conn_str = (
                f"DRIVER={{ODBC Driver 17 for SQL Server}};"
                f"SERVER={args.db_host};"
                f"DATABASE={args.db_name};"
                f"Trusted_Connection=yes;"
            )
            conn = pyodbc.connect(conn_str, timeout=10)
            cursor = conn.cursor()
            print(f"DB 連線: {args.db_host}/{args.db_name} (Trusted)")
        except Exception as e:
            # DB 連線失敗不終止，只是 EX 結果會缺（仍可算 EM）
            print(f"[WARN] DB 連線失敗: {e}. 跳過 EX 評估。")

    # ─── 核心評分：呼叫繼承自 v0409 的 evaluate() ───
    # evaluate 內部會：
    #   1. 對每筆 (pred, gold) 做 EM 比對（字面正規化後字串相等）
    #   2. 若 cursor 不為 None，做 EX 比對（兩條 SQL 都執行，比結果集是否相同）
    #   3. 彙整為 details 列表 + 整體統計（ex_count、em_count、ex_pct、em_pct 等）
    result = evaluate(gold_data, predictions, cursor=cursor)

    # ─── 把 inference timing 注入每筆 details（讓最終 eval JSON 含完整資訊）───
    if inference_meta and len(inference_meta) == len(result.get("details", [])):
        for d, m in zip(result["details"], inference_meta):
            d["inference_time_sec"] = m.get("elapsed_sec")
            d["gen_tokens"]         = m.get("gen_tokens")
            d["prompt_tokens"]      = m.get("prompt_tokens")

    # ─── eval_config 區段：紀錄本次 eval 的所有設定，供 aggregate_eval.py 讀取 ───
    timing = summarize_timing(inference_meta) if inference_meta else {"n": 0}
    result["eval_config"] = {
        "prompt_mode":          args.prompt_mode,
        "prompt_format":        "alpaca",
        "max_new_tokens":       MAX_NEW_TOKENS,
        "gold_path":            args.gold,
        "model_path":           args.model,
    }
    result["inference_timing"] = timing

    # ─── 摘要列印：讓使用者立即看到本次推論的時間統計 ───
    print("\n" + "=" * 60)
    print(f"  Inference timing summary (mode={args.prompt_mode})")
    print("=" * 60)
    if timing.get("n", 0) > 0:
        print(f"  推論筆數:     {timing['n']}")
        print(f"  總耗時:       {timing['total_min']} min ({timing['total_sec']} s)")
        print(f"  平均/筆:      {timing['mean_sec']} s")
        print(f"  中位數/筆:    {timing['median_sec']} s")
        print(f"  P95/筆:       {timing['p95_sec']} s")
        print(f"  最慢/筆:      {timing['max_sec']} s")
        print(f"  最快/筆:      {timing['min_sec']} s")
        if timing.get("gen_tokens_mean") is not None:
            print(f"  生成 tokens:  mean={timing['gen_tokens_mean']}, "
                  f"median={timing['gen_tokens_median']}, max={timing['gen_tokens_max']}")
    else:
        print("  （無推論計時資料 — 可能來自 --pred / --re-eval 模式）")

    # ─── 儲存最終 eval JSON ───
    # 結構：{eval_config, inference_timing, details: [{question, gold_sql, pred_sql,
    #         ex_correct, em_correct, inference_time_sec, gen_tokens, ...}, ...],
    #         summary: {ex_count, em_count, ex_pct, em_pct, ...}}
    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n評估結果: {args.output}")


if __name__ == "__main__":
    main()

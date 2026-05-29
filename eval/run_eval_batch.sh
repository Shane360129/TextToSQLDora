#!/usr/bin/env bash
# ============================================================
# SAMPLE_ERP Text-to-SQL 批次評估腳本
#
# 對應論文 §3.6 評估方法：
#   A. test × 4 prompt modes（§3.6.4 prompt 模式消融）
#   B. val × header        （§3.6.5 過擬合驗證之驗證-測試差距檢查）
#
# 整體設計：
#   1. 先輪詢等待 final_model 完工（訓練可能還在跑、此腳本可預先啟動）
#   2. 依序執行 5 個 evaluation run，每個 ~23 小時
#   3. 已存在的 output 檔自動 skip（中斷續跑 / 局部重跑友善）
#   4. 每個 run 的詳細 log 存到 outputs/logs/，stdout 只顯示最後一行 + 統計
#
# 用法：
#   bash eval/run_eval_batch.sh
#   bash eval/run_eval_batch.sh 2>&1 | tee outputs/logs/eval_batch.log
#
# 中斷後續跑：腳本會 skip 已存在的輸出檔，刪除對應 JSON 即可重跑該 run
# ============================================================

# set -u：未定義變數視為錯誤（防止 typo）；不用 set -e，因為單筆失敗不應終止整批
set -u

# ─── 路徑常數 ───
# 模型路徑（11K balanced v2 主訓練輸出）
MODEL="outputs/models/SAMPLE_ERP_text2sql_balanced1500_v2/final_model"
# 用 adapter_model.safetensors 作為「訓練完工」的偵測檔
ADAPTER="$MODEL/adapter_model.safetensors"
# 測試集與驗證集 gold JSON（v2 切分，含 paraphrase 改寫之自然語句）
TEST_GOLD="data/sample_erp/split/split_811_test_v2.json"
VAL_GOLD="data/sample_erp/split/split_811_val_v2.json"
# 輸出目錄與 log 目錄
OUT_DIR="outputs"
LOG_DIR="outputs/logs"
mkdir -p "$OUT_DIR" "$LOG_DIR"

# ─── 等待 final_model 完工（輪詢 adapter_model.safetensors）───
# 設計目的：訓練腳本與評估腳本可以在不同的 PowerShell 視窗同時啟動，
# 評估腳本會等到訓練產出 final_model/adapter 才開始跑
WAIT_INTERVAL=60      # 每 60s 檢查一次
WAIT_MAX_HOURS=8      # 最多等 8 小時（超過則視為訓練異常終止）
MAX_TRIES=$((WAIT_MAX_HOURS * 3600 / WAIT_INTERVAL))   # 計算最大檢查次數

if [[ ! -f "$ADAPTER" ]]; then
  echo "============================================================"
  echo "  等待 final_model 完工 → $ADAPTER"
  echo "  輪詢間隔 ${WAIT_INTERVAL}s，最長 ${WAIT_MAX_HOURS}h"
  echo "  $(date '+%Y-%m-%d %H:%M:%S')"
  echo "============================================================"
  tries=0
  while [[ ! -f "$ADAPTER" ]]; do
    tries=$((tries+1))
    # 超過 max_tries 視為訓練異常終止，fatal exit
    if [[ $tries -gt $MAX_TRIES ]]; then
      echo "[FATAL] 等了 ${WAIT_MAX_HOURS}h 仍未看到 $ADAPTER — 訓練可能異常終止"
      exit 1
    fi
    # 每 10 次（= 10 分鐘）印一次進度，避免無聲等待
    if (( tries % 10 == 0 )); then
      echo "  [waiting] $(date '+%H:%M:%S')  tries=${tries}/${MAX_TRIES}"
    fi
    sleep $WAIT_INTERVAL
  done
  echo ""
  echo "[OK] 偵測到 final_model，等 30s 確認檔案寫入完成 ..."
  # 額外 sleep 30s：避免 adapter 寫一半就被讀取（safetensors 寫入是兩步：寫 .safetensors.tmp → rename）
  sleep 30
  echo "[OK] 開始 eval batch"
  echo ""
fi

# ─── Sanity check ───
if [[ ! -d "$MODEL" ]]; then
  echo "[FATAL] $MODEL 不是目錄"
  exit 1
fi

# ─── 5 個 evaluation run 的設定清單 ───
# 格式：(gold_path|prompt_mode|short_name)，三欄用 | 分隔
# short_name 用於組成輸出檔名：eval_text2sql_${short}_${mode}.json
RUNS=(
  # A 組：test × 4 modes（prompt sensitivity 消融，§3.6.4）
  "$TEST_GOLD|header|test_v2"   # 主基準（HEADER only）
  "$TEST_GOLD|rules|test_v2"    # HEADER + RULES（E2 對齊）
  "$TEST_GOLD|schema|test_v2"   # HEADER + SCHEMA（OOD 控制條件，訓練未見之組合）
  "$TEST_GOLD|full|test_v2"     # HEADER + SCHEMA + RULES（E1 對齊，全資訊上限）

  # B 組：val × header（§3.6.5 驗證-測試差距檢查；驗證集只跑 header 即可）
  "$VAL_GOLD|header|val_v2"
)

# ─── 批次啟動橫幅 ───
echo "============================================================"
echo "  SAMPLE_ERP Text-to-SQL Eval Batch — ${#RUNS[@]} runs"
echo "  Model : $MODEL"
echo "  Test  : $TEST_GOLD"
echo "  Val   : $VAL_GOLD"
echo "  Time  : $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================================"

# ─── 計數器：用於最後總結 ───
total=${#RUNS[@]}
i=0
ok=0
skipped=0
failed=0

# ─── 主迴圈：逐 run 跑評估 ───
for entry in "${RUNS[@]}"; do
  i=$((i+1))
  # 把 entry 用 '|' 切成 (gold, mode, short) 三個變數
  IFS='|' read -r gold mode short <<< "$entry"
  # 組合輸出檔名：eval_text2sql_<short>_<mode>.json
  out="$OUT_DIR/eval_text2sql_${short}_${mode}.json"

  echo ""
  echo "[$i/$total] gold=${short}  mode=${mode}"
  echo "          out=${out}"

  # 已存在輸出檔 → skip（中斷續跑友善：刪除對應 JSON 才會重跑該 run）
  if [[ -f "$out" ]]; then
    echo "          [SKIP] 已存在，跳過（要重跑請先刪除此檔）"
    skipped=$((skipped+1))
    continue
  fi

  # 該 run 計時起點
  start=$(date +%s)
  # 實際呼叫 evaluate_prompt_modes.py
  # 用 tee 把完整 stdout 寫 log 檔，但只用 tail -n 1 把最後一行顯示出來（避免淹沒終端）
  python eval/evaluate_prompt_modes.py \
    --model "$MODEL" \
    --gold "$gold" \
    --prompt-mode "$mode" \
    --output "$out" \
    --db-trusted \
    --resume \
    2>&1 | tee "$LOG_DIR/eval_text2sql_${short}_${mode}.log" \
    | tail -n 1
  # ★ PIPESTATUS[0] 是 pipeline 中第一個 command (python) 的 exit code
  #   不能用 $? 因為那是最後一個 (tail) 的 exit code，永遠是 0
  rc=${PIPESTATUS[0]}
  end=$(date +%s)
  dur=$((end-start))

  # 成功條件：python 回傳 0 且輸出檔確實生成
  if [[ $rc -eq 0 && -f "$out" ]]; then
    echo "          [OK] 耗時 ${dur}s"
    ok=$((ok+1))
  else
    # 失敗：印出 rc + 對應 log 路徑（提示使用者去看詳細錯誤）
    echo "          [FAIL] rc=$rc 耗時 ${dur}s — 詳見 $LOG_DIR/eval_text2sql_${short}_${mode}.log"
    failed=$((failed+1))
  fi
done

# ─── 最終總結 ───
echo ""
echo "============================================================"
echo "  Batch 完成：成功 ${ok} / 跳過 ${skipped} / 失敗 ${failed}（共 ${total}）"
echo "  彙總請執行："
echo "    python eval/aggregate_eval.py"
echo "============================================================"

# train_text2sql.py
# ============================================================
# SAMPLE_ERP Text-to-SQL 主訓練腳本（論文第三章 §3.5 主訓練腳本）
#
# 採用 split_811_train_balanced1500_v2.json（11,773 筆、1500/View 平衡分布抽樣）
# 進行三階段提示遞減訓練。
#
# 配套：
#   - 訓練資料：data/sample_erp/split/split_811_train_balanced1500_v2.json
#               （11,773 筆，依檢視表×困難度雙鍵分層、4 個高頻檢視表上限 1500 筆）
#   - 切分檔：data/sample_erp/split/split_811_{val,test}_v2.json
#   - 輸出目錄：outputs/models/SAMPLE_ERP_text2sql_balanced1500_v2/
#               含 stage_e1 / stage_e2 / stage_e3 / final_model
#
# 訓練規模：
#   - 每階段 step 數：11,773 / 8 ≈ 1,472（effective batch=8）
#   - 三階段合計 ~4,416 step
#   - 實測訓練時長：E1 ~17.6 h、E2 ~10.9 h、E3 ~5.0 h（合計 ~33.5 h，
#     不含階段間 checkpoint 寫入 + 模型重新載入之 gap）
#

# 方法配置（對應論文章節）：
#   - 基底模型：Llama-3.1-8B Base                       — §3.4.1
#   - PEFT：DoRA r=32 / α=64 / dropout=0.05             — §2.3.3 + §3.4.3
#   - 量化：4-bit NF4 + Double Quantization              — §2.3.4
#   - 訓練優化：NEFTune α=5、Loss Masking (PLW=0)       — §2.3.6 + §2.3.7
#   - 課程：三階段提示遞減（Decreasing-Prompt）          — §2.1.4 + §3.5
#       E1: HEADER + FULL_SCHEMA + BUSINESS_RULES (max_seq=2304)
#       E2: HEADER + BUSINESS_RULES                (max_seq=1152)
#       E3: HEADER only                            (max_seq=384)
# ============================================================

# ─── 標準函式庫 ────────────────────────────────────────────────
import argparse           # 解析 CLI 旗標（--resume-from、--skip-stages 等）
import gc                 # 三段獨立 Trainer 之間做 GC，釋放前一段 Trainer 佔用記憶體
import json               # 讀寫訓練資料、切分檔、loss_history.json、training_info.json
import os                 # 路徑組合、目錄建立、環境變數設定
import random             # 分層抽樣與驗證集子集的可重現亂數
import re                 # 從 SQL 文本擷取 View 名稱、SQL 文本正規化
import statistics         # 計算 token 長度的 mean/median（用於診斷輸出）
import sys                # 切分檔缺失時以 sys.exit(1) 終止
import time               # 訓練計時、過熱降溫等待

from collections import Counter, defaultdict  # defaultdict 用於分層抽樣的群組桶

# ─── 深度學習與 LLM 工具鏈 ───────────────────────────────────────
import torch
from torch.utils.data import Dataset as TorchDataset

# Hugging Face 工具鏈（論文 §2.2.3 提及之 Transformers/PEFT 生態系）
from transformers import (
    AutoModelForCausalLM,      # 自動載入 Llama 等因果語言模型
    AutoTokenizer,             # 自動載入對應的 BPE 分詞器
    BitsAndBytesConfig,        # 4-bit NF4 量化配置（QLoRA 的基礎）
    Trainer,                   # 標準 SFT trainer；三段獨立各建立一個實例
    TrainerCallback,           # 自訂回呼基底類別；用於熱度監控
    TrainingArguments,         # 學習率／批次／排程等超參數容器
)

# PEFT（Parameter-Efficient Fine-Tuning）套件：LoRA / DoRA 實作來源
from peft import LoraConfig, PeftModel, TaskType, get_peft_model


# ============================================================
# CUDA setup
# 設定 GPU 計算精度與記憶體配置，整個訓練流程啟動前呼叫一次。
# ============================================================
def setup_cuda():
    """初始化 CUDA 環境：偵測 GPU、啟用 TF32、顯示 VRAM 概況。

    對應論文 §3.4.4「硬體與軟體環境」說明的 RTX 5070 Ti + Blackwell 架構初始化。
    TF32 與 cuDNN benchmark 是 Blackwell 第 5 代 Tensor Core 的標配優化。
    """
    if not torch.cuda.is_available():
        print("WARNING: CUDA not available")
        return
    # 取得 GPU 型號、Compute Capability、總 VRAM 大小做為紀錄
    gpu_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)             # Blackwell 為 CC 12.0
    vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"  GPU: {gpu_name} (CC {cc[0]}.{cc[1]}, {vram:.1f} GB VRAM)")
    print(f"  CUDA: {torch.version.cuda}, PyTorch: {torch.__version__}")

    # 啟用 TF32 加速（matmul 與 cuDNN）；新版 PyTorch 改用 fp32_precision 介面，
    # 舊版仍用 allow_tf32，因此用 try/except 雙路徑兼容。
    try:
        torch.backends.cudnn.conv.fp32_precision = "tf32"
        torch.backends.cuda.matmul.fp32_precision = "tf32"
    except AttributeError:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # cuDNN benchmark：對固定輸入形狀自動挑選最快算子（首步較慢、後續加速）
    torch.backends.cudnn.benchmark = True

    # expandable_segments 讓 caching allocator 在記憶體緊張時不至於碎片化崩潰，
    # 對 4-bit 量化下的 PEFT 訓練特別重要。
    # 2026-05-15 還原為與 5K 訓練腳本完全一致設定（PA 額外設定實測僅 0.3% 效益且為新增變數）
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    # 清空 cache 並重設峰值統計（後續可印 VRAM 用量做驗證）
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    free_mem = torch.cuda.mem_get_info(0)[0] / 1024**3
    print(f"  TF32 + cuDNN benchmark, Free VRAM: {free_mem:.1f} GB")


def setup_liger_kernel(model):
    """套用 Liger Kernel（NVIDIA 提供的融合算子）。

    Liger 把 RMSNorm、SwiGLU、Cross Entropy 等運算融合成單一 CUDA kernel，
    可降低 15–20% VRAM 與少量訓練時間。失敗時靜默跳過（不阻斷訓練）。
    """
    try:
        from liger_kernel.transformers import apply_liger_kernel_to_llama
        apply_liger_kernel_to_llama(model)              # 原地替換 model 內部算子
        print("  ★ Liger Kernel: applied")
        return True
    except Exception as e:
        # Windows + Triton 工具鏈相容性問題會在此跳過；Linux 上一般成功
        print(f"  Liger Kernel skipped: {e}")
        return False


# ============================================================
# GPU Temperature Monitor
# 16 GB 消費級單卡長時間訓練（10+ 小時）有過熱風險，必須軟體降溫。
# ============================================================
def get_gpu_temp():
    """透過 nvidia-smi 取得當前 GPU 溫度（單位 °C）；失敗時回傳 None。"""
    try:
        import subprocess
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        return int(r.stdout.strip())
    except Exception:
        return None


class ThermalMonitorCallback(TrainerCallback):
    """每 N 步檢查 GPU 溫度，過熱時暫停訓練直到降溫。

    閾值設計：
        warn_temp=80°C   : 警告但不中斷
        pause_temp=85°C  : 暫停訓練、輪詢等待
        cooldown_target=72°C : 降至此值才恢復訓練
    Blackwell 在 90°C+ 開始 thermal throttling，85°C 設為 hard stop 留 5°C 緩衝。
    """
    def __init__(self, check_interval=20, warn_temp=80, pause_temp=85, cooldown_target=72):
        self.check_interval = check_interval
        self.warn_temp = warn_temp
        self.pause_temp = pause_temp
        self.cooldown_target = cooldown_target

    def on_log(self, args, state, control, logs=None, **kwargs):
        # 每 N step 取樣一次溫度（避免 nvidia-smi 呼叫開銷拖慢訓練）
        if state.global_step % self.check_interval != 0:
            return
        temp = get_gpu_temp()
        if temp is None:
            return
        # 過熱時阻塞等待降溫；忙等而非 sleep 退避是為了能即時恢復
        if temp >= self.pause_temp:
            print(f"\n  ⚠ GPU {temp}°C >= {self.pause_temp}°C — 暫停降溫至 {self.cooldown_target}°C ...")
            while True:
                time.sleep(15)
                t = get_gpu_temp()
                if t is None or t <= self.cooldown_target:
                    print(f"  [OK] GPU 降溫至 {t}°C，繼續")
                    break
                print(f"    ... GPU {t}°C，繼續等待")
        elif temp >= self.warn_temp:
            print(f"  [Thermal] GPU {temp}°C (warn > {self.warn_temp}°C)")


# ============================================================
# Settings
# 訓練超參數集中於此，CLI 旗標只覆蓋少數（lr、output-name、resume）。
# ============================================================
MODEL_PATH   = "meta-llama/Llama-3.1-8B"   # Base 版本，非 Instruct（依 §3.4.1）

# 訓練資料：split_811_train_balanced1500_v2.json（11,773 筆，1500/View 平衡分布抽樣）
SPLIT_TRAIN_PATH = r"data\sample_erp\split\split_811_train_balanced1500_v2.json"
SPLIT_SEED       = 42      # val 子集抽樣的隨機種子；論文中固定為 42 以確保可重現

# Val/Test 切分：80/10/10 分層切分之 v2 版本（test 11 筆已做 TEST-only sanitize 修正洩漏）
SPLIT_VAL_PATH  = r"data\sample_erp\split\split_811_val_v2.json"
SPLIT_TEST_PATH = r"data\sample_erp\split\split_811_test_v2.json"

# 額外 held-out：split_811 已涵蓋全部 val/test 設計，不需額外排除
EXTRA_HELDOUT_PATHS = []

# ─── DoRA 超參數（§3.4.3 表 3-7）────────────────────────────────
LORA_R        = 32          # 低秩矩陣的秩；r=32 為論文選定值（高於常見 r=8/16）
LORA_ALPHA    = 64          # 縮放因子；α/r=2 為 LoRA 論文 [10] 的推薦比例
LORA_DROPOUT  = 0.05        # DoRA 內部 dropout；對 5K 樣本量適度抑制過擬合
USE_DORA      = True        # True=DoRA（方向／大小分解，§2.3.3）；False 退化為 LoRA

# ─── 訓練超參數 ────────────────────────────────────────────────
BATCH_SIZE    = 1           # per-device 批次；4-bit 量化下仍需 per_device=1 才不爆 16 GB
GRAD_ACCUM    = 8           # 梯度累積；effective batch=BATCH_SIZE×GRAD_ACCUM=8
LEARNING_RATE = 2e-5        # 2e-5 為 §3.4.3 表 3-7 設定值
MAX_SEQ_LEN   = 2304        # 16 條業務規則下 E1 prompt 實測 max=2177，設 2304 保留 100% 樣本
LR_SCHEDULER  = "cosine"    # cosine 退火（無 restart），標準 LLM 微調設定
WARMUP_RATIO  = 0.06        # 6% warmup；穩定 LoRA 初期的學習率
WEIGHT_DECAY  = 0.01        # AdamW 的 L2 正則化強度
MAX_GRAD_NORM = 1.0         # 梯度裁切閾值；防止 4-bit 量化引發的大梯度

# ─── NEFTune 噪聲強度（§2.3.7、§3.4.3）─────────────────────────
NEFTUNE_ALPHA = 5.0         # 沿用論文 [15] 預設值；不列入消融變因（§5.2.4）

# Stage max seq lengths（依 traindata_clean/measure_e1/e2_token_len.py 實測值設定，
# 不可僅憑直覺；過低會導致樣本被 silent skip → dataset=0 → trainer 啟動才崩潰。
# 對應論文 §3.5.2「序列長度的實測必要性」與表 3-9）
MAX_SEQ_LEN_E1 = 2304   # 實測 5000 樣本 max=2177，留 6% buffer
MAX_SEQ_LEN_E2 = 1152   # 實測 5000 樣本 max=1086，留 6% buffer（原 768 → 0% 通過）
MAX_SEQ_LEN_E3 = 384

# ─── Eval ─────────────────────────────────────────────────────
VAL_EVAL_MAX = 100          # 每階段只用 100 筆驗證集做訓練中 eval，控制 eval 開銷

# ─── Alpaca prompt 格式（§3.4.2）────────────────────────────────
PROMPT_FORMAT = "alpaca"
ALPACA_TEMPLATE = "### Instruction:\n{sys}\n\n### Input:\n{q}\n\n### Response:\n"
RESPONSE_MARKER = "### Response:\n"   # tokenizer 切分點；之前為 prompt（label=-100）


# ============================================================
# Schema / Rules
# 系統提示詞的三個語意區塊（§3.4.2 提示詞格式）：
#   HEADER          — 必要指令；E1/E2/E3 三階段都包含
#   FULL_SCHEMA     — 10 個檢視表的完整定義；只在 E1 使用
#   BUSINESS_RULES  — 16 條業務規則；E1/E2 使用、E3 移除
# ============================================================
FULL_SCHEMA = (
    # 開頭聲明：T-SQL 語法、表前綴、Unicode 字串標記
    "-- SAMPLE_ERP (SQL Server T-SQL). Prefix: SAMPLE_ERP.dbo.<View>. Chinese: N'str'.\n\n"
    # 以下每個 View 一行：(欄位列表) -- 用途/業務語意說明
    # 每行末尾的「-- ...」是給模型理解業務語意的關鍵提示
    "V_Receivable(seq, recvOrderId, recvDate, amount, remark, staffId, isDeleted, detailSeq, salesOrderId, salesAmtTotal, dtlIsDeleted, custSeq, custId, custName, prodId, prodBarcode, prodName, prodShortName, salesDtlAmt, salesDtlQty, salesDtlAmtTotal, detailDiscount, discountAlloc, headerDiscount, headerDiscountAlloc)"
    " -- Receivable. LEFT(recvOrderId,8)=date. isDeleted+dtlIsDeleted.\n"
    "V_Payable(seq, payOrderId, payDate, amount, transAmount, remark, staffId, staffName, isDeleted, detailSeq, purchaseId, detailAmt, qty, amtTotal, dtlIsDeleted, prodId, prodName, prodShortName, prodBarcode, vendId, vendName, vendShortName, vendSeq, vendDiscount, purchaseAmt, purchaseAmtTotal, payMethod)"
    " -- Payable. LEFT(payOrderId,8)=date. isDeleted+dtlIsDeleted.\n"
    "V_PurchaseOrder(purchaseId, purchaseDate, vendSeq, amount, taxAmt, amtBeforeTax, isTax, isDeleted, staffId, staffName, payMethod, payLeft, detailSeq, prodId, prodName, prodShortName, prodBarcode, prodCode, qty, stdPrice, detailAmt, amtTotal, dtlAmtNoneTax, dtlIsTax, dtlIsDeleted, vendId, vendName, vendShortName, vendPhone, contactPhone, whSeq, whId, whName, saleStatus, costInitial, prodCatId)"
    " -- Purchase/Inbound. LEFT(purchaseId,8)=date. isDeleted+dtlIsDeleted. isTax='Y' for tax-inclusive.\n"
    "V_SalesOrder(seq, salesOrderId, salesDate, amount, taxAmt, amtBeforeTax, isDeleted, staffId, staffName, remark, custSeq, custId, custName, orderType, detailSeq, prodId, qty, detailAmt, amtTotal, dtlIsDeleted, detailAvgCost, detailStdCost, detailDiscount, discountPct, discountAlloc, prodName, prodBarcode, unitName, stdCost, headerDiscount, headerDiscountAlloc, custPhone, custCityName, custDistName)"
    " -- Sales/Outbound. LEFT(salesOrderId,8)=date. isDeleted+dtlIsDeleted.\n"
    "V_Transfer(seq, transferId, staffId, detailSeq, srcWhSeq, srcWhId, srcWhName, destWhSeq, destWhId, destWhName, transferDate, prodId, qty, prodName, prodShortName, prodBarcode, prodCode, isDeleted, dtlIsDeleted, avgCost)"
    " -- Transfer. LEFT(transferId,8)=date. isDeleted+dtlIsDeleted. srcWhName=source, destWhName=dest.\n"
    "V_Inventory(whSeq, whId, whName, prodId, prodName, prodShortName, prodBarcode, prodUnit, unitName, stdPrice, minPrice, memberPrice, batchPrice, stdCost, avgCost, saleStatus, vendName, vendShortName, totalQty, vendSeq, safetyQty, qty)"
    " -- Inventory. NO isDeleted. NO date. saleStatus: 0=normal, 1=stop-purchase, 2=stop-sale, 3=stop-both.\n"
    "V_Product(prodId, prodName, prodShortName, prodBarcode, prodCode, prodUnit, unitName, stdPrice, minPrice, memberPrice, batchPrice, isVendDiscount, saleStatus, stdCost, avgCost, vendSeq, vendId, vendName, vendShortName, totalQty, safetyQty, vendDiscount)"
    " -- Product. NO isDeleted. NO date.\n"
    "V_Supplier(seq, vendId, vendName, vendShortName, vendCatId, vendOwner, vendPhone, vendCityId, vendDistId, vendCity, vendDist, vendAddr, contactName, contactPhone, vendFax, vendEmail, taxRegNo, isStopped, invoiceTitle, bankId, bankName, bankAcctNo, bankAcctHolder, remark, vendCatName, vendDiscount)"
    " -- Supplier. NO isDeleted. isStopped=N/Y. SELECT vendId (not vendSeq).\n"
    "V_Deposit(seq, custId, custName, isStopped, staffId, isDeleted, amount, expiryDate, salesOrderId)"
    " -- Member deposit. isDeleted=N for active. expiryDate=expiry. "
    "amount>0 = deposit (儲值); amount<0 = consumption (消費); SUM(amount) = net balance (餘額).\n"
    "V_BundleItem(seq, prodId, prodName, prodShortName, prodBarcode, stdPrice, updateStock, subProdId, subQty, isDeleted, comboType, createdAt, updatedAt, subProdName, subProdShortName, subProdBarcode, subStdPrice, subUnitName, subIsTax, subStdCost)"
    " -- Combo product. prodId=main, subProdId=sub."
)

# 16 條業務規則（§3.3.4 表 3-6 之完整版）：
# R1–R3 軟刪除與狀態旗標；R4–R6, R13 聚合／計數正確性；
# R7, R8, R11, R12 T-SQL 與輸出格式；R9, R10, R14, R15 檢視表專用規則
BUSINESS_RULES = (
    "Rules:\n"
    "1. isDeleted views: isDeleted='N' header, +dtlIsDeleted='N' detail (if exists).\n"
    "2. No-isDeleted views (Inventory/Product): NEVER add isDeleted. saleStatus: 0/1/2/3. Sellable=IN('0','1'). Non-sellable=IN('2','3').\n"
    "3. Supplier: isStopped='N'. SELECT vendId (not vendSeq). Filter by city: vendCity=N'X' (NOT vendAddr LIKE).\n"
    "4. SUM/AVG header amount: SELECT SUM(amount) FROM (SELECT DISTINCT xxxId, amount ...) sub.\n"
    "5. NEVER SUM(DISTINCT) or AVG(DISTINCT); use subquery dedup.\n"
    "6. Count rule: count DISTINCT orders/transactions = COUNT(DISTINCT xxxId); count detail items inside a single order (e.g. 'how many detail items in receivable order NNNN') = COUNT(*) WHERE xxxId='NNNN'.\n"
    "7. Date: LEFT(xxxId,8)='YYYYMMDD'. Only isDeleted views.\n"
    "8. T-SQL: TOP N not LIMIT. N'str' for Chinese.\n"
    "9. Deposit: expiryDate>GETDATE() for active. amount>0=deposit, amount<0=consumption, SUM(amount)=balance.\n"
    "10. BundleItem: prodId=main combo, subProdId=sub. Sub-product attributes (subStdPrice/subStdCost/subQty/subUnitName/subIsTax) filter by subProdName=N'X' OR subProdId=NNN. Combo attributes filter by prodName=N'X' OR prodId=NNN. \"Is X part of any combo\" = SELECT DISTINCT prodName WHERE subProdName=N'X'. NEVER route sub-product queries to V_Product. V_BundleItem has NO dtlIsDeleted column — never add it.\n"
    "11. Output full SQL starting with SELECT/WITH. Always use SAMPLE_ERP.dbo.<View> prefix.\n"
    "12. Never use SELECT *; enumerate specific columns.\n"
    "13. Stock columns: V_Inventory.qty = per-warehouse stock; V_Inventory.totalQty = product-level total (repeated across rows of same prodId); V_Product.totalQty = product-master total. \"Stock value\" queries always use V_Inventory.qty * avgCost (NOT totalQty * avgCost, which double-counts across warehouses). \"Total stock count from supplier\" (no monetary) = SUM(totalQty) FROM V_Product.\n"
    "14. Cross-view subquery: each view's isDeleted obligation is independent — main query (e.g. V_SalesOrder) takes its own isDeleted='N'; subquery on V_Product/V_Inventory (no-isDeleted views) does NOT add isDeleted. Example: SELECT SUM(detailAmt) FROM V_SalesOrder WHERE prodName IN (SELECT DISTINCT prodName FROM V_Product WHERE vendName=N'X') AND isDeleted='N'.\n"
    "15. V_PurchaseOrder projection rules:\n"
    "    (a) Header-level (list multiple purchase orders, e.g. 'list purchases from vendor X', 'show purchase orders between dates'): 9 cols canonical = purchaseId, purchaseDate, vendName, prodName, qty, stdPrice, detailAmt, amtTotal, whName.\n"
    "    (b) Detail-level (line items inside a single order, e.g. 'list items in purchase \\'NNN\\'', 'show product details for purchase \\'NNN\\''): 4 cols = prodName, qty, stdPrice, detailAmt; WHERE purchaseId=NNN.\n"
    "    (c) Vendor-contact subset for a specific purchase: SELECT DISTINCT vendName, vendPhone, contactPhone WHERE purchaseId=NNN.\n"
    "    (d) Aggregation queries (SUM/COUNT/AVG): use proper subquery dedup per Rule 4.\n"
    "16. V_Transfer warehouse filter uses srcWhName= (source) / destWhName= (destination). NEVER invent column names like transferFromName."
)

# HEADER：三階段都會用到的最簡指令（純 SQL 輸出、無解釋）
HEADER = (
    "You are an expert T-SQL assistant for SAMPLE_ERP database (SQL Server). "
    "Generate ONLY the SQL query. Do not explain."
)


def build_system_prompt_epoch1():
    """E1 階段系統提示詞 = HEADER + FULL_SCHEMA + BUSINESS_RULES（最長，含全部資訊）。"""
    return "\n\n".join([HEADER, FULL_SCHEMA, BUSINESS_RULES])


def build_system_prompt_epoch2():
    """E2 階段系統提示詞 = HEADER + BUSINESS_RULES（移除 schema，保留規則）。"""
    return "\n\n".join([HEADER, BUSINESS_RULES])


def build_system_prompt_epoch3():
    """E3 階段系統提示詞 = HEADER（裸提示詞；推論時亦使用此格式）。"""
    return HEADER


# ============================================================
# Utils
# 與訓練資料有關的工具函式：擷取 View、SQL 正規化、CoT 前綴生成。
# ============================================================
def extract_view_from_sql(sql):
    """從 SQL 文本擷取主表檢視表名稱（例如 'V_SalesOrder'）。

    優先比對 SAMPLE_ERP.dbo.<View>；若用中括號形式（[SAMPLE_ERP].[dbo].[<View>]）則退而求其次。
    分層抽樣與 CoT prefix 生成都依賴此函式。
    """
    m = re.search(r'SAMPLE_ERP\.dbo\.(\w+)', sql)
    if m:
        return m.group(1)
    m = re.search(r'\[SAMPLE_ERP\]\.\[dbo\]\.\[(\w+)\]', sql)
    return m.group(1) if m else ""


def normalize_query(sql):
    """正規化 SQL 字串：去尾分號 + 統一空白 + 全大寫，用於去重比對。

    僅做字面層級的粗略正規化（不解析語法樹），目的是抓出「肉眼相同」的重複樣本。
    """
    s = sql.strip().rstrip(';').strip()
    s = re.sub(r'\s+', ' ', s)   # 任意連續空白統一為單一空格
    return s.upper()


# 給 CoT prefix 用的「View → 自然語言業務用途」對照表
VIEW_PURPOSE = {
    "V_Receivable": "accounts receivable (V_Receivable)",
    "V_Payable":    "accounts payable (V_Payable)",
    "V_SalesOrder": "sales/outbound (V_SalesOrder)",
    "V_Transfer":   "transfers (V_Transfer)",
    "V_Inventory":  "inventory (V_Inventory)",
    "V_Product":    "product catalog (V_Product)",
    "V_Supplier":   "supplier (V_Supplier)",
    "V_Deposit":    "member deposits (V_Deposit)",
    "V_BundleItem": "combo products (V_BundleItem)",
}


def generate_cot_prefix(sql, view):
    """為訓練樣本的目標 SQL 之前加入一行「-- Think: ...」推理痕跡（CoT prefix）。

    這是訓練資料層級的 chain-of-thought 提示，由 gold SQL 自動推導（規則式擷取
    isDeleted、LEFT()、GROUP BY、聚合函式等線索），讓模型學會「先說推理再產 SQL」的習慣。
    對應論文 §2.1.3 的「微調時內化」路徑。
    """
    parts = [f"Query {VIEW_PURPOSE.get(view, view)}"]
    su = sql.upper()
    # 以下每個 if 對應一種常見子句／規則，逐項加入推理線索
    if "ISDELETED" in su:    parts.append("filter isDeleted='N'")
    if "DTLISDELETED" in su: parts.append("dtlIsDeleted='N'")
    if "LEFT(" in su:        parts.append("date filter via LEFT()")
    if "GROUP BY" in su:     parts.append("GROUP BY")
    aggs = [fn for fn in ["SUM", "COUNT", "AVG", "MAX", "MIN"] if f"{fn}(" in su]
    if aggs:                 parts.append(f"use {'/'.join(aggs)}")
    if "DISTINCT" in su:     parts.append("DISTINCT")
    if "ORDER BY" in su:     parts.append("ORDER BY")
    if "TOP " in su:         parts.append("TOP N")
    return "-- Think: " + "; ".join(parts) + ".\n"


# ============================================================
# Alpaca tokenization
# 將 (system_prompt, question, sql) 三元組轉為模型可吃的 token id 序列。
# 重點：以 prompt_len 為界，將 prompt 部分的 label 設為 -100（損失遮蔽）。
# 對應論文 §2.3.6 與 §3.5.4「損失遮蔽於三階段之一致應用」。
# ============================================================
def tokenize_alpaca(system_prompt, question, sql, tokenizer, max_len):
    """把單筆樣本 tokenize 為 (input_ids, labels, attention_mask, prompt_len)。

    流程：
      1. 用 ALPACA_TEMPLATE 把 system_prompt + question 拼成 prompt 文本
      2. 在 SQL 之前加入 CoT prefix（"-- Think: ..."），組成 completion 文本
      3. 分別 tokenize prompt 與 completion，並前置 BOS（若 tokenizer 有定義）
      4. 若超過 max_len 則回傳 None（讓上層 silent skip）；§3.5.2 為何要實測 max_len
      5. 將 prompt 部分的 label 設為 -100（PyTorch CE loss 會跳過）—— 這就是「損失遮蔽」
    """
    view = extract_view_from_sql(sql)
    cot = generate_cot_prefix(sql, view) if view else ""

    prompt_text = ALPACA_TEMPLATE.format(sys=system_prompt, q=question)
    completion_text = cot + sql + tokenizer.eos_token   # EOS 標記讓模型學會何時停止生成

    # add_special_tokens=False：手動控制 BOS 添加，避免重複插入
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    completion_ids = tokenizer(completion_text, add_special_tokens=False)["input_ids"]

    # 拼接 BOS + prompt + completion；prompt_len 用來標記遮蔽邊界
    bos = tokenizer.bos_token_id
    if bos is None:
        full_ids = prompt_ids + completion_ids
        prompt_len = len(prompt_ids)
    else:
        full_ids = [bos] + prompt_ids + completion_ids
        prompt_len = 1 + len(prompt_ids)               # +1 是因為 BOS 也算 prompt

    # 超長就 silent skip：上層 build_ds 會 print 跳過數量，並非導致崩潰
    if len(full_ids) > max_len:
        return None

    # ★ 損失遮蔽：prompt 部分 label=-100，CE loss 只算 SQL 部分
    labels = [-100] * prompt_len + full_ids[prompt_len:]
    return {
        "input_ids":      full_ids,
        "labels":         labels,
        "attention_mask": [1] * len(full_ids),
        "prompt_len":     prompt_len,                  # 紀錄遮蔽邊界，便於診斷
    }


# ============================================================
# Stratified sampling
# 從訓練池抽出固定數量樣本，按 (View, difficulty) 分層保持分布。
# 對應論文 §3.3.5「訓練／驗證／測試切分」說明的分層原則。
# ============================================================
def stratified_sample(data, sample_size, seed=42):
    """按 (View, difficulty) 雙鍵分層抽樣 sample_size 筆。

    步驟：
      1. 用 defaultdict 把樣本依 (View, difficulty) 分組
      2. 每組按比例取樣（round(group_size / total * sample_size)，最小 1 筆）
      3. 若湊出筆數略多／略少於 sample_size，做最後修正：超過則截斷、不足則隨機補
      4. 固定 seed=42 確保可重現（§3.3.5）
    """
    rng = random.Random(seed)
    groups = defaultdict(list)
    for item in data:
        view = extract_view_from_sql(item.get("query", ""))
        diff = item.get("difficulty", "unknown")
        groups[(view, diff)].append(item)

    total = len(data)
    sampled = []
    # 對 groups.items() 排序（sorted(...)），確保抽樣順序與 seed 對應的結果一致
    for _, items in sorted(groups.items()):
        rng.shuffle(items)
        n = max(1, round(len(items) / total * sample_size))  # 至少抽 1 筆，避免稀有組合被刪除
        sampled.extend(items[:n])

    rng.shuffle(sampled)
    # 修正抽樣後筆數誤差（四捨五入可能讓總和略偏離 sample_size）
    if len(sampled) > sample_size:
        sampled = sampled[:sample_size]
    elif len(sampled) < sample_size:
        # 用未被抽到的剩餘樣本補齊；以 id() 判斷是否重複
        seen_ids = set(id(s) for s in sampled)
        remaining = [s for s in data if id(s) not in seen_ids]
        rng.shuffle(remaining)
        sampled.extend(remaining[:sample_size - len(sampled)])
    return sampled


# ============================================================
# Dataset / Collator
# 將 tokenize 結果包成 PyTorch Dataset；PadCollator 處理變長序列的 batch padding。
# ============================================================
class PreTokenizedDataset(TorchDataset):
    """簡單包裝：把 tokenize_alpaca 產生的 dict 列表暴露為 PyTorch Dataset 介面。

    不在 __getitem__ 裡做 tokenize（已預先 tokenize），確保訓練步只做模型計算。
    """
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        # 注意：prompt_len 不傳給 Trainer（模型不需要），但保留在 self.items 內備查
        return {
            "input_ids":      it["input_ids"],
            "labels":         it["labels"],
            "attention_mask": it["attention_mask"],
        }


class PadCollator:
    """把不等長的 batch 樣本 pad 到 batch 內最長長度，組成 batched tensor。

    為何不用 transformers 內建的 DataCollatorForLanguageModeling？
      - 它會自動把 labels 設為 input_ids 的副本（不適用我們已做遮蔽的場景）
      - 自訂 collator 能確保 -100 標記隨樣本傳入，跨 Trainer 實例不會漂移（§3.5.4）
    """
    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, features):
        # 計算 batch 內最長序列；以此為 padding 目標
        max_len = max(len(f["input_ids"]) for f in features)
        bs = len(features)

        # 建立 padded tensor，分別用 pad_token_id / -100 / 0 填滿
        # labels=-100：CE loss 對 pad 位置不計算
        # attention_mask=0：模型內部 attention 不關注 pad 位置
        input_ids = torch.full((bs, max_len), self.pad_token_id, dtype=torch.long)
        labels = torch.full((bs, max_len), -100, dtype=torch.long)
        attention_mask = torch.zeros(bs, max_len, dtype=torch.long)
        for i, f in enumerate(features):
            L = len(f["input_ids"])
            input_ids[i, :L] = torch.tensor(f["input_ids"], dtype=torch.long)
            labels[i, :L] = torch.tensor(f["labels"], dtype=torch.long)
            attention_mask[i, :L] = 1
        return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}


# ============================================================
# Data loading
# 主要進入點：直接讀 split_811_train_balanced1500_v2.json 全 11,773 筆 → 三階段 tokenize。
# ============================================================
def load_data(tokenizer):
    """讀取 split_811_train_balanced1500_v2.json（11,773 筆）並建立 E1/E2/E3 三組 tokenized 訓練／驗證 dataset。

    回傳順序：train_e1, train_e2, train_e3, val_e1, val_e2, val_e3, n_samples
    其中 val_eX 可能為 None（驗證集為空時），由上層判斷是否做 eval。

    說明：
      - 直接使用 split_811_train_balanced1500_v2.json 全部 11,773 筆作為訓練資料
      - split 已從去重集分出（依檢視表×困難度雙鍵分層、4 個高頻檢視表 1500 筆上限抽樣）
      - split 已與 val/test 不重複（按 question 分割，且 v2 已做 TEST-only sanitize 修正洩漏）
      - 不做分層抽樣（SAMPLE_SIZE 不再使用；balanced 1500 已於資料側完成）
    """
    # 1. 直接載入 80/10/10 切分中的 train 段（已去重、已與 val/test 不重複）
    if not os.path.exists(SPLIT_TRAIN_PATH):
        print(f"  [ERROR] Train split not found: {SPLIT_TRAIN_PATH}")
        sys.exit(1)
    with open(SPLIT_TRAIN_PATH, "r", encoding="utf-8") as f:
        train_data = json.load(f)
    print(f"  Loaded train split: {SPLIT_TRAIN_PATH} ({len(train_data)} samples)")

    # 2. 載入 val/test 切分（用於訓練中 eval）
    if not (os.path.exists(SPLIT_VAL_PATH) and os.path.exists(SPLIT_TEST_PATH)):
        print(f"  [ERROR] Expected val/test splits not found")
        sys.exit(1)
    with open(SPLIT_VAL_PATH, "r", encoding="utf-8") as f:
        val_data = json.load(f)
    with open(SPLIT_TEST_PATH, "r", encoding="utf-8") as f:
        test_data = json.load(f)
    print(f"  val={len(val_data)}, test={len(test_data)}")
    print(f"  Train data (full, no subsample): {len(train_data)}")

    # 8. 三階段 tokenize：每階段以不同 system_prompt + max_seq_len 重新 tokenize
    # 因為 prompt 長度與內容不同，必須分別建立資料集（不可共用一份）
    def build_ds(samples, label, system_prompt, max_len):
        """把 samples tokenize 成 list of dict；超長者 silent skip 並紀錄到 skipped。"""
        items = []
        skipped = 0
        tok_lens, prompt_lens = [], []
        for s in samples:
            q = s.get("question", "")
            sql = s.get("query", "").strip().rstrip(';').strip()
            if not q or not sql:
                skipped += 1
                continue
            tok = tokenize_alpaca(system_prompt, q, sql, tokenizer, max_len)
            if tok is None:                # max_len 不足以容納，silent skip
                skipped += 1
                continue
            items.append(tok)
            tok_lens.append(len(tok["input_ids"]))
            prompt_lens.append(tok["prompt_len"])
        if items:
            # 印出 tokenize 後的長度統計，協助驗證 max_seq_len 設定合理（§3.5.2）
            print(f"  {label}: {len(items)} (skipped {skipped}), "
                  f"tokens mean={statistics.mean(tok_lens):.0f} max={max(tok_lens)}, "
                  f"prompt mean={statistics.mean(prompt_lens):.0f}")
        return items

    # 訓練集分三階段 tokenize：E1 含 schema+rules、E2 只含 rules、E3 只含 header
    print(f"\n  === Tokenizing Stage 1 (schema + rules, max={MAX_SEQ_LEN_E1}) ===")
    train_e1 = build_ds(train_data, "Train E1", build_system_prompt_epoch1(), MAX_SEQ_LEN_E1)
    print(f"\n  === Tokenizing Stage 2 (rules only, max={MAX_SEQ_LEN_E2}) ===")
    train_e2 = build_ds(train_data, "Train E2", build_system_prompt_epoch2(), MAX_SEQ_LEN_E2)
    print(f"\n  === Tokenizing Stage 3 (minimal, max={MAX_SEQ_LEN_E3}) ===")
    train_e3 = build_ds(train_data, "Train E3", build_system_prompt_epoch3(), MAX_SEQ_LEN_E3)

    # 9. 驗證集子集：每階段都用同一份 100 筆 val 樣本，但以對應 stage 的 prompt 重新 tokenize
    # 這樣 eval loss 才能反映「該階段下模型在驗證集的表現」（§3.5.3 過擬合自我檢查的基礎）
    rng = random.Random(SPLIT_SEED)
    val_subset = val_data
    if len(val_data) > VAL_EVAL_MAX:
        # 從 val_data 抽 100 筆做訓練中 eval（控制 eval 開銷）
        indices = rng.sample(range(len(val_data)), VAL_EVAL_MAX)
        val_subset = [val_data[i] for i in indices]
        print(f"  Val eval subset: {len(val_subset)} (from {len(val_data)})")

    val_e1 = build_ds(val_subset, "Val E1", build_system_prompt_epoch1(), MAX_SEQ_LEN_E1)
    val_e2 = build_ds(val_subset, "Val E2", build_system_prompt_epoch2(), MAX_SEQ_LEN_E2)
    val_e3 = build_ds(val_subset, "Val E3", build_system_prompt_epoch3(), MAX_SEQ_LEN_E3)

    # 10. 包裝成 PyTorch Dataset 後回傳（空 val 給 None，上層才能判斷是否要 eval）
    return (
        PreTokenizedDataset(train_e1),
        PreTokenizedDataset(train_e2),
        PreTokenizedDataset(train_e3),
        PreTokenizedDataset(val_e1) if val_e1 else None,
        PreTokenizedDataset(val_e2) if val_e2 else None,
        PreTokenizedDataset(val_e3) if val_e3 else None,
        len(train_data),
    )


# ============================================================
# Model loading (base only, DoRA applied separately)
# 載入 4-bit 量化的 Base 模型；DoRA adapter 由 apply_dora_fresh 另外掛上。
# 對應論文 §2.3.4 QLoRA + §3.4.3 訓練配置表 3-7。
# ============================================================
def load_base_model_and_tokenizer():
    """載入 Llama-3.1-8B Base（NF4 量化）與對應 tokenizer。

    關鍵設定：
      - load_in_4bit + nf4：每參數 4-bit 量化（§2.3.4）
      - bf16 compute_dtype：前向計算時反量化成 BF16
      - double_quant：對量化常數再量化，省下額外 ~10% VRAM
      - gradient_checkpointing：用 20–50% 計算時間換 VRAM 峰值降低
      - use_reentrant=False：新版 PyTorch 推薦的 checkpoint 實作（避免 deprecation 警告）
    """
    print(f"\nLoading base model: {MODEL_PATH} ...")
    # ─── 4-bit NF4 量化配置（QLoRA 的核心，§2.3.4）───
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,                          # 啟用 4-bit 量化
        bnb_4bit_quant_type="nf4",                  # NF4 是針對常態分布權重的最佳量化（§2.3.4）
        bnb_4bit_compute_dtype=torch.bfloat16,      # 前向計算時反量化為 BF16
        bnb_4bit_use_double_quant=True,             # 對量化常數再做量化，省 VRAM
    )

    # ─── Tokenizer 設定 ───
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, use_fast=True)
    if tokenizer.pad_token is None:
        # Llama base 沒定義 pad_token，借用 eos_token；損失遮蔽下不影響訓練
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"                # SFT 標準慣例：右側 padding（不影響因果生成）
    tokenizer.model_max_length = MAX_SEQ_LEN

    # ─── 模型載入 ───
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        quantization_config=bnb_cfg,
        device_map="auto",                         # 由 transformers 自動決定權重放置（GPU 0）
        dtype=torch.bfloat16,                      # 模型 wrapper 的 dtype
        attn_implementation="sdpa",                # Scaled Dot-Product Attention（§2.2.1）
    )
    # use_cache=False：訓練時不需要 kv-cache，會與 gradient checkpointing 衝突
    model.config.use_cache = False
    # 啟用梯度檢查點：以額外計算換取 VRAM 峰值大幅下降（§2.3.4 末段）
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    setup_liger_kernel(model)                      # 嘗試套用 Liger Kernel（成功與否不阻斷）

    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated(0) / 1024**3
        print(f"  Base loaded — VRAM used: {allocated:.1f} GB")
    return tokenizer, model


def apply_dora_fresh(model):
    """在新鮮的 base model 上掛載 DoRA adapter（首次訓練／不續訓的情境）。

    target_modules 包含 Llama 的 7 個線性投影層：
      - 注意力：q_proj, k_proj, v_proj, o_proj
      - FFN：   gate_proj, up_proj, down_proj
    這 7 個層是 LoRA 原論文 [10] 建議的全覆蓋設定。
    """
    lora_cfg = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=LORA_DROPOUT,
        bias="none",                               # 不微調 bias（節省參數）
        task_type=TaskType.CAUSAL_LM,
        use_dora=USE_DORA,                         # True → DoRA 方向／大小分解（§2.3.3）
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()             # 印出可訓練參數量 vs 總參數量
    print(f"  {'DoRA' if USE_DORA else 'LoRA'} fresh (r={LORA_R}, alpha={LORA_ALPHA}, dropout={LORA_DROPOUT})")
    return model


def apply_dora_from_checkpoint(base_model, adapter_path):
    """從既有 adapter checkpoint 續訓（resume 模式）。

    PeftModel.from_pretrained 預設可能不會把 adapter 參數設為 trainable，
    所以這裡明確 walk 一遍 named_parameters 把 lora_/dora_ 開頭的參數 requires_grad=True。
    這是 resume 場景的關鍵防禦。
    """
    print(f"  Loading adapter from: {adapter_path}")
    model = PeftModel.from_pretrained(base_model, adapter_path, is_trainable=True)
    # 明確確保 adapter 參數可訓練
    trainable = 0
    total = 0
    for name, param in model.named_parameters():
        if "lora_" in name or "dora_" in name:     # DoRA 內部命名空間混用 lora_/dora_
            param.requires_grad = True
            trainable += param.numel()
        total += param.numel()
    print(f"  Trainable params: {trainable:,} / {total:,} ({trainable/total*100:.2f}%)")
    return model


# ============================================================
# Run one curriculum stage (isolated Trainer)
# 一次跑完一個課程階段（E1/E2/E3 之一），跑完釋放 Trainer + GC。
# 對應論文 §3.5.1「三段獨立 Trainer 實例」設計。
# ============================================================
def run_stage(model, tokenizer, train_ds, val_ds, stage_dir, stage_name,
              num_epochs=1, do_eval=False):
    """執行單一課程階段並儲存 adapter / loss_history / 過擬合自我檢查。

    參數：
        model      — DoRA-attached model（跨階段共用同一個 PEFT model 物件）
        tokenizer  — 用於 PadCollator 取得 pad_token_id 及儲存
        train_ds   — 該階段對應的訓練 dataset（PreTokenizedDataset）
        val_ds     — 該階段對應的驗證 dataset 或 None
        stage_dir  — 輸出目錄（含 checkpoint、adapter_final、loss_history.json）
        stage_name — "E1" / "E2" / "E3"，用於 log 與 loss_history 內容
        num_epochs — 該階段的 epoch 數（本研究都用 1）
        do_eval    — 是否啟用訓練中 eval（每 100 step）
    """
    os.makedirs(stage_dir, exist_ok=True)
    has_eval = do_eval and val_ds is not None and len(val_ds) > 0

    eff_batch = BATCH_SIZE * GRAD_ACCUM
    steps_per_epoch = max(1, len(train_ds) // eff_batch)

    print(f"\n{'='*70}")
    print(f"  === STAGE {stage_name} ===")
    print(f"  Dataset size:  {len(train_ds)} samples")
    print(f"  Epochs:        {num_epochs}")
    print(f"  Steps/epoch:   ~{steps_per_epoch}")
    print(f"  Eval:          {'ON' if has_eval else 'OFF'}")
    print(f"  Output:        {stage_dir}")
    print(f"{'='*70}")

    # ─── TrainingArguments：HF Trainer 的所有訓練超參數容器 ───
    # 為何用標準 Trainer 而非 SFTTrainer？SFTTrainer 內建 packing 與 collator 可能
    # 干擾我們手動的 loss masking 與 PEFT adapter，標準 Trainer 行為較可預測。
    args = TrainingArguments(
        output_dir=stage_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type=LR_SCHEDULER,
        warmup_ratio=WARMUP_RATIO,
        weight_decay=WEIGHT_DECAY,
        max_grad_norm=MAX_GRAD_NORM,
        optim="paged_adamw_8bit",                  # Paged AdamW 8-bit（§2.3.1、§2.3.4）
        bf16=True,                                 # BF16 混合精度
        logging_steps=10,                          # 每 10 step 印一次 train_loss
        save_strategy="epoch",                     # 還原為 5K 腳本設定（每階段結束 save 一次）
        save_total_limit=1,                        # 還原為 5K 腳本設定（節省磁碟）
        # 2026-05-15 變更原因：save_strategy="steps" 配 save_steps=250 在 11K 訓練中
        # 多次觸發 checkpoint save 過程的 nvlddmkm BSOD（save 過程的 GPU→CPU memory
        # transfer + cudaFree pattern 觸發 NVIDIA driver bug）。5K 用 epoch save 從未
        # BSOD，11K 改 steps save 後反覆 BSOD，回退為對齊 5K 配置驗證。
        eval_strategy="steps" if has_eval else "no",
        eval_steps=100 if has_eval else None,      # ★ 每 100 step 做一次 eval（§3.5.3）
        load_best_model_at_end=False,              # 不自動切回最低 eval_loss 的版本（由人工判斷）
        report_to=["tensorboard"] if has_eval else "none",
        logging_dir=os.path.join(stage_dir, "tb_logs") if has_eval else None,
        dataloader_num_workers=0,                  # Windows 上多 worker 易 deadlock，設 0 最安全
        dataloader_pin_memory=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        torch_compile=False,                       # 4-bit + PEFT 與 torch.compile 不相容
        remove_unused_columns=False,               # 保留我們自訂的欄位（input_ids/labels/...）
        neftune_noise_alpha=NEFTUNE_ALPHA,         # ★ NEFTune 噪聲（§2.3.7）由 Trainer 內建支援
    )

    # 熱度監控 callback（前述 ThermalMonitorCallback）
    callbacks = [ThermalMonitorCallback(
        check_interval=20, warn_temp=80, pause_temp=85, cooldown_target=72,
    )]

    # 建立此階段的 Trainer 實例（用完即丟，§3.5.1）
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds if has_eval else None,
        data_collator=PadCollator(pad_token_id=tokenizer.pad_token_id),
        callbacks=callbacks,
    )

    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated(0) / 1024**3
        print(f"  VRAM before stage: {allocated:.1f} GB")
    temp = get_gpu_temp()
    if temp:
        print(f"  GPU temp: {temp}°C")

    # ─── 訓練開始 ───
    t0 = time.time()
    trainer.train()                                # 阻塞呼叫；訓練期間 stdout 會由 Trainer 印 loss
    elapsed = (time.time() - t0) / 60
    print(f"\n  [STAGE {stage_name}] 完成 — 耗時 {elapsed:.1f} 分鐘")

    # ─── 儲存該階段的 adapter（不含 base model）───
    stage_final = os.path.join(stage_dir, "adapter_final")
    os.makedirs(stage_final, exist_ok=True)
    trainer.model.save_pretrained(stage_final)     # 只儲存 PEFT adapter 權重，數百 MB
    tokenizer.save_pretrained(stage_final)
    print(f"  Stage adapter saved: {stage_final}")

    # ─── 抽出 train_loss 與 eval_loss 曲線並存成 loss_history.json ───
    # trainer.state.log_history 是 Trainer 內部紀錄的所有 log event；
    # 區分方式：含 "loss" 但無 "eval_loss" 的是 train log；含 "eval_loss" 的是 eval log
    train_loss_curve = [
        {"step": e["step"], "loss": e["loss"], "lr": e.get("learning_rate"), "epoch": e.get("epoch")}
        for e in trainer.state.log_history if "loss" in e and "eval_loss" not in e
    ]
    eval_loss_curve = [
        {"step": e["step"], "eval_loss": e["eval_loss"], "epoch": e.get("epoch")}
        for e in trainer.state.log_history if "eval_loss" in e
    ]

    # 過擬合自我檢查的指標：末尾 loss、最低 eval_loss 及其對應的 step
    overfit = {
        "stage":               stage_name,
        "n_train_log":         len(train_loss_curve),
        "n_eval_log":          len(eval_loss_curve),
        "final_train_loss":    train_loss_curve[-1]["loss"] if train_loss_curve else None,
        "final_eval_loss":     eval_loss_curve[-1]["eval_loss"] if eval_loss_curve else None,
        "min_eval_loss":       min((x["eval_loss"] for x in eval_loss_curve), default=None),
        "min_eval_loss_step":  (min(eval_loss_curve, key=lambda x: x["eval_loss"])["step"]
                                if eval_loss_curve else None),
        "train_loss_curve":    train_loss_curve,
        "eval_loss_curve":     eval_loss_curve,
    }
    loss_log_path = os.path.join(stage_dir, "loss_history.json")
    with open(loss_log_path, "w", encoding="utf-8") as f:
        json.dump(overfit, f, ensure_ascii=False, indent=2)
    print(f"  Loss history saved: {loss_log_path}")

    # ─── ★ 過擬合自我檢查（§3.5.3 三項判讀）───
    if eval_loss_curve:
        ftl = overfit["final_train_loss"]
        fel = overfit["final_eval_loss"]
        mel = overfit["min_eval_loss"]
        mes = overfit["min_eval_loss_step"]
        print(f"\n  [{stage_name} 過擬合自我檢查]")
        print(f"    train_loss 末尾 = {ftl:.4f}")
        print(f"    eval_loss 末尾  = {fel:.4f}")
        print(f"    eval_loss 最低  = {mel:.4f} @ step {mes}")
        # 第 1 項判讀：末尾 eval_loss 比最低點高 1.5× 以上 → 過擬合警告
        if mel and fel > mel * 1.5:
            print(f"    [WARN] eval_loss 末尾 ({fel:.4f}) 顯著高於最低點 ({mel:.4f}, x1.5+)")
            print(f"           可能過擬合徵兆，建議用最低點 step {mes} 之 checkpoint")
            overfit["overfitting_warning"] = True
        elif mel and fel > mel * 1.1:
            # 1.1–1.5× 灰色地帶：輕微訊號，提示人工複查
            print(f"    [WARN] eval_loss 末尾略高於最低點 (>1.1x，輕微訊號)")
            overfit["overfitting_warning"] = "mild"
        else:
            # 小於 1.1× 屬訓練後期自然震盪，判定健康
            print(f"    [OK] eval_loss 末尾收斂於最低點附近 -> 無過擬合徵兆")
            overfit["overfitting_warning"] = False
        # 第 2 項判讀：eval / train 比值（>1 表示 eval 高於 train，過擬合徵兆）
        if ftl and fel:
            ratio = fel / ftl if ftl > 0 else float('inf')
            print(f"    eval/train 比 = {ratio:.2f}x ({'eval 高於 train' if ratio > 1 else 'eval 低於 train'})")

    # ─── 收集 loss 結果（給 save_final_info 用）───
    final_loss = overfit["final_train_loss"] if eval_loss_curve else None
    best_eval = overfit["min_eval_loss"] if eval_loss_curve else None
    if final_loss is not None: final_loss = round(final_loss, 4)
    if best_eval is not None:  best_eval = round(best_eval, 5)

    # ─── 釋放 Trainer + GC（§3.5.1 三段獨立的關鍵步驟）───
    # 若不釋放，前一段 Trainer 仍 hold 著資料 + optimizer state，下一段啟動時容易 OOM
    del trainer
    gc.collect()
    torch.cuda.empty_cache()
    if torch.cuda.is_available():
        print(f"  VRAM after cleanup: {torch.cuda.memory_allocated(0) / 1024**3:.1f} GB")

    return {"final_train_loss": final_loss, "best_eval_loss": best_eval}


# ============================================================
# Save final training info
# 訓練全部完成後，把 final adapter 與超參數摘要存進 final_model/。
# ============================================================
def save_final_info(model, tokenizer, n_samples, final_dir, stage_results):
    """儲存 final adapter（= E3 訓練後之 adapter）與 training_info.json。

    training_info.json 是評估腳本（evaluate_prompt_modes.py）讀取的超參數與
    系統提示詞來源；系統提示詞欄位包含 E1/E2/E3 三組，供四模式 prompt 消融使用。
    """
    os.makedirs(final_dir, exist_ok=True)
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)

    # 完整的超參數 / 配置摘要；同時供口試展示與後續實驗追蹤
    info = {
        "train_script":   "train_text2sql.py",
        "base_model":     MODEL_PATH,
        "model_family":   "llama3-base",
        "methodology":    "Decreasing-Prompt Training (balanced 1500/View v2): 3-stage sequential curriculum (E1 schema+rules → E2 rules → E3 header), independent Trainer per stage, 11,773-sample balanced training split (4 high-frequency views capped at 1500/View, 6 views natural distribution; TEST-only sanitized v2)",
        "curriculum_direction": "decreasing",
        "data_scope":     "balanced_1500_per_view_v2 (TEST-only sanitized)",
        "prompt_format":  PROMPT_FORMAT,
        "alpaca_template": ALPACA_TEMPLATE,
        "response_marker": RESPONSE_MARKER,
        "curriculum": {
            "stage_1": {"epoch": 1, "includes": ["schema", "rules"], "max_seq_len": MAX_SEQ_LEN_E1},
            "stage_2": {"epoch": 1, "includes": ["rules"],           "max_seq_len": MAX_SEQ_LEN_E2},
            "stage_3": {"epoch": 1, "includes": [],                  "max_seq_len": MAX_SEQ_LEN_E3},
        },
        "stage_results":           stage_results,
        # 三組系統提示詞都存進來，給四模式消融用（header/rules/schema/full）
        "system_prompt_epoch1":    build_system_prompt_epoch1(),
        "system_prompt_epoch2":    build_system_prompt_epoch2(),
        "system_prompt_epoch3":    build_system_prompt_epoch3(),
        "system_prompt_inference": build_system_prompt_epoch3(),  # 推論預設用 header（裸提示）
        "system_prompt":           build_system_prompt_epoch3(),
        "method":                  "DoRA" if USE_DORA else "LoRA",
        "lora_r":                  LORA_R,
        "lora_alpha":              LORA_ALPHA,
        "lora_dropout":            LORA_DROPOUT,
        "train_samples":           n_samples,
        "sampled_from":            SPLIT_TRAIN_PATH,
        "sample_size":             n_samples,
        "split_seed":              SPLIT_SEED,
        "effective_batch":         BATCH_SIZE * GRAD_ACCUM,
        "learning_rate":           LEARNING_RATE,
        "weight_decay":            WEIGHT_DECAY,
        "max_grad_norm":           MAX_GRAD_NORM,
        "lr_scheduler":            LR_SCHEDULER,
        "warmup_ratio":            WARMUP_RATIO,
        "max_seq_len":             MAX_SEQ_LEN,
        "neftune_alpha":           NEFTUNE_ALPHA,
        "val_path":                SPLIT_VAL_PATH,
        "test_path":                SPLIT_TEST_PATH,
        "optimizations":           "SDPA + TF32 + gradient_checkpointing + Liger + thermal_monitor",
        "loss_masking":            "manual -100 on prompt tokens; vanilla Trainer",
        "gpu":                     "RTX 5070 Ti (16GB, Blackwell CC 12.0)",
    }
    with open(os.path.join(final_dir, "training_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print(f"\n  Final model saved: {final_dir}")
    print(f"  Training info: {os.path.join(final_dir, 'training_info.json')}")


# ============================================================
# Main
# 整個訓練流程的進入點：解析 CLI → 載入 → 三階段訓練 → 儲存 final。
# ============================================================
def main():
    # ─── CLI 旗標解析 ───
    p = argparse.ArgumentParser(description="SAMPLE_ERP Text-to-SQL — Decreasing-Prompt Training (balanced 1500/View v2)")
    p.add_argument("--resume-from", default=None,
                   help="Path to an adapter checkpoint to continue from")
    p.add_argument("--skip-stages", default="",
                   help="Comma-separated stages to skip, e.g. 'e1' or 'e1,e2'")
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--output-name", default="SAMPLE_ERP_text2sql",
                   help="Output subdirectory under outputs/models/")
    p.add_argument("--train-split", default=None,
                   help="Override SPLIT_TRAIN_PATH (default = split_811_train_balanced1500_v2.json)")
    p.add_argument("--val-split", default=None,
                   help="Override SPLIT_VAL_PATH (e.g. split_811_val_v2.json)")
    p.add_argument("--test-split", default=None,
                   help="Override SPLIT_TEST_PATH (e.g. split_811_test_v2.json)")
    args = p.parse_args()

    # CLI --lr 覆蓋全域 LEARNING_RATE（用於小規模實驗或對照訓練）
    global LEARNING_RATE, SPLIT_TRAIN_PATH, SPLIT_VAL_PATH, SPLIT_TEST_PATH
    if args.lr:
        LEARNING_RATE = args.lr
    if args.train_split:
        SPLIT_TRAIN_PATH = args.train_split
    if args.val_split:
        SPLIT_VAL_PATH = args.val_split
    if args.test_split:
        SPLIT_TEST_PATH = args.test_split

    # 跳過清單：以小寫字串集合表示，如 {"e1"} 代表已從 checkpoint 載入 E1
    skip = set(s.strip().lower() for s in args.skip_stages.split(",") if s.strip())

    # 輸出根目錄：outputs/models/<output-name>/，下放 stage_e1/e2/e3 與 final_model
    output_root = os.path.join("outputs", "models", args.output_name)
    os.makedirs(output_root, exist_ok=True)

    # ─── 訓練啟動橫幅 ───
    print("=" * 70)
    print("  SAMPLE_ERP Text-to-SQL Training (balanced 1500/View v2, 11,773 samples)")
    print("  Decreasing-Prompt Training (E1 schema+rules → E2 rules → E3 header)")
    print(f"  Base model: {MODEL_PATH}")
    print(f"  Train data: {SPLIT_TRAIN_PATH}")
    print(f"  Val   data: {SPLIT_VAL_PATH}")
    print(f"  Test  data: {SPLIT_TEST_PATH}")
    print(f"  LR: {LEARNING_RATE}, MAX_SEQ_LEN E1/E2/E3 = {MAX_SEQ_LEN_E1}/{MAX_SEQ_LEN_E2}/{MAX_SEQ_LEN_E3}")
    print(f"  Skip stages: {skip or 'none'}")
    print(f"  Resume from: {args.resume_from or 'fresh'}")
    print(f"  Output root: {output_root}")
    print("=" * 70)

    # ─── 載入 GPU / Base 模型 / adapter ───
    setup_cuda()
    tokenizer, base_model = load_base_model_and_tokenizer()

    # adapter 載入路徑分歧：續訓走 from_checkpoint、新訓走 fresh
    if args.resume_from:
        if not os.path.exists(args.resume_from):
            print(f"[ERROR] Checkpoint not found: {args.resume_from}")
            sys.exit(1)
        model = apply_dora_from_checkpoint(base_model, args.resume_from)
    else:
        model = apply_dora_fresh(base_model)

    # ─── 載入並 tokenize 資料（三階段一次完成）───
    print("\nLoading & tokenizing data ...")
    train_e1, train_e2, train_e3, val_e1, val_e2, val_e3, n_samples = load_data(tokenizer)

    stage_results = {}    # 收集三階段的 final_train_loss / best_eval_loss

    # ─── 三階段順序執行：E1 → E2 → E3 ───
    # 三階段全部開啟 eval（每 100 step），完整記錄 train/eval loss 曲線以驗證沒有過擬合

    # Stage E1: HEADER + FULL_SCHEMA + BUSINESS_RULES，max_seq=2304
    if "e1" in skip:
        print(f"\n[SKIP] Stage E1 (已從 checkpoint 載入)")
    else:
        stage_dir = os.path.join(output_root, "stage_e1")
        stage_results["E1"] = run_stage(
            model, tokenizer, train_e1, val_e1, stage_dir, "E1",
            num_epochs=1, do_eval=True,
        )

    # Stage E2: HEADER + BUSINESS_RULES（移除 schema），max_seq=1152
    if "e2" in skip:
        print(f"\n[SKIP] Stage E2")
    else:
        stage_dir = os.path.join(output_root, "stage_e2")
        stage_results["E2"] = run_stage(
            model, tokenizer, train_e2, val_e2, stage_dir, "E2",
            num_epochs=1, do_eval=True,
        )

    # Stage E3: HEADER only（裸提示詞），max_seq=384；與推論時格式對齊
    if "e3" in skip:
        print(f"\n[SKIP] Stage E3")
    else:
        stage_dir = os.path.join(output_root, "stage_e3")
        stage_results["E3"] = run_stage(
            model, tokenizer, train_e3, val_e3, stage_dir, "E3",
            num_epochs=1, do_eval=True,
        )

    # ─── 儲存 final（等於 E3 後的 adapter）+ training_info.json ───
    final_dir = os.path.join(output_root, "final_model")
    save_final_info(model, tokenizer, n_samples, final_dir, stage_results)

    # ─── 訓練結束橫幅：列出評估指令範例 ───
    print(f"\n{'=' * 70}")
    print(f"  Training complete!")
    print(f"  Final model: {final_dir}")
    print(f"\n  Evaluate with batch script:")
    print(f"    bash eval/run_eval_batch.sh")
    print(f"  Or single mode:")
    print(f"    python eval/evaluate_prompt_modes.py \\")
    print(f"      --model {final_dir} \\")
    print(f"      --gold {SPLIT_TEST_PATH} \\")
    print(f"      --prompt-mode header \\")
    print(f"      --output outputs/eval_text2sql_test_header.json \\")
    print(f"      --db-trusted")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()

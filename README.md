# WP_M09 Text-to-SQL 口試展示包（論文版 v2）

- **研究生**：黃士銘
- **指導教授**：李文廷 教授
- **系所**：國立高雄師範大學 軟體工程與管理學系
- **打包日期**：2026-05-29

## 一、研究方法摘要
以 **Llama-3.1-8B Base** 為基底，採 **DoRA (r=32, α=64) + 4-bit NF4 量化 + Double Quantization + NEFTune (α=5) + 損失遮蔽**，
在 **RTX 5070 Ti 16 GB VRAM 消費級 GPU**（單張）上進行 **三階段提示遞減訓練（Decreasing-Prompt Training）**：

| 階段 | 系統提示詞 | max_seq_len |
|---|---|---|
| E1 | HEADER + FULL_SCHEMA + BUSINESS_RULES | 2304 |
| E2 | HEADER + BUSINESS_RULES | 1152 |
| E3 | HEADER | 384 |

訓練資料 11,773 筆（1500/View 平衡分布抽樣）；測試／驗證各 2,052 筆，三集互斥（種子 42、TEST-only sanitize，0% 洩漏）。

## 二、論文主結果（v2，本資料夾 outputs/ 之實測值）
| 模式 | EX | EM_string | EM_component | 對應訓練階段 |
|---|---|---|---|---|
| test × header | **98.73%** (2026/2052) | 98.34% | 98.39% | E3 |
| test × rules | **97.17%** (1994/2052) | 95.81% | 96.93% | E2 |
| test × full | **94.64%** (1942/2052) | 92.74% | 93.47% | E1 |
| test × schema (OOD) | **76.56%** (1571/2052) | 72.66% | 75.29% | — |
| val × header | **98.73%** (2026/2052) | 98.25% | 98.29% | E3 |

> 三 in-distribution 模式呈嚴格單調逆趨勢 header > rules > full（提示詞越長 EX 反降，支持資料結構內化路徑）；
> schema 為分布外（OOD）控制組；val × header 與 test × header 完全一致（過擬合多面向驗證）。

## 三、內容清單
```
train/
  train_text2sql.py                      三階段提示遞減主訓練腳本
eval/
  evaluate_prompt_modes.py               單模式評估（EX/EM、逐檢視表、逐難度）
  eval__9views_v0409_deid.py             evaluate_prompt_modes 之相依模組
  aggregate_eval.py                      多 eval JSON 彙總
  verify_eval_json.py                    單檔健全性驗證 + Wilson 95% CI
  run_eval_batch.sh                      五模式批次評估
inference/
  inference__query_and_execute_on_db.py  推論並於 DB 執行
  inference__interactive_sql_query.py    互動式查詢
  inference__launch_gradio_web_ui.py     Gradio Web UI
schema/
  schema__create_sample_erp_db.py        建立 SAMPLE_ERP 資料庫
  schema__export_db_profile.py           匯出 DB 結構
data/sample_erp/schema/
  business_rules.txt                     16 條業務規則（R1–R16）
  full_schema.txt                        10 檢視表完整結構
outputs/                                 ★ 論文版 v2 五模式推論結果（全檔）
  eval_text2sql_test_v2_{header,rules,schema,full}.json
  eval_text2sql_val_v2_header.json
```

## 四、推論結果 JSON 欄位說明
每個 eval JSON 含：`total`、`ex_correct`/`ex_pct`（執行準確率）、`em_string`/`em_component`（字面／成分完全匹配）、
`scores_by_difficulty`、`scores_by_view`（逐難度／逐檢視表）、`defects`（缺陷分布）、
`details`（逐題 question / gold / 模型輸出 / 判定）、`eval_config`、`inference_timing`。

## 五、注意事項
- **未含模型權重**：DoRA adapter 與 base 模型（數 GB）不在本包內，僅保留於訓練主機；
  推論／評估時 `--model` 指向 `outputs/models/SAMPLE_ERP_text2sql_balanced1500_v2/final_model`。
- **EX 需 DB**：執行評估須加 `--db-trusted`，並於可連線 SQL Server（SHANE\SQLEXPRESS）之 Windows 端執行。
- 本包為論文 **v2 主結果**；v3 等延伸實驗非論文主軸，未納入。

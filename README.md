# 成果展示頁（docs/）

WP_M09 Text-to-SQL 論文 v2 主結果之**互動式靜態展示頁**。純 HTML/CSS/JS，零外部相依、零後端，可離線開啟（雙擊 `index.html`）亦可一鍵佈署。

```
docs/
├── index.html   頁面結構
├── style.css    低飽和學術配色樣式
├── app.js       互動邏輯（KPI / 圖表 / 案例瀏覽器）
└── data.js      由 outputs/eval_text2sql_test_v2_*.json 萃取之展示資料（2,052 案例 + 5 模式）
```

> 展示內容為**實際評估紀錄**（EX 於 SQL Server 實測），非即時推論。即時推論需 GPU、模型權重與資料庫。

## 佈署方式（擇一）

### A. GitHub Pages（建議，與本 repo 整合、免費、網址固定）
1. 將含 `docs/` 的分支合併進 `main`（或直接以本分支佈署）。
2. GitHub repo → **Settings → Pages**。
3. **Source** 選 *Deploy from a branch*；**Branch** 選 `main`（或你的分支）、資料夾選 **`/docs`**，存檔。
4. 約 1 分鐘後上線：`https://shane360129.github.io/dbtraining/`

### B. Netlify Drop（最快、零設定）
開 <https://app.netlify.com/drop>，把整個 `docs/` 資料夾拖進去，即得公開網址。

### C. Cloudflare Pages / Vercel（git 連動、免費）
連結 repo，build command 留空，output directory 設為 `docs`。

### D. 即時推論版（未來，需 GPU）
若要做「現場輸入問句→即時生成 SQL」的真即時 demo，用 **Hugging Face Spaces（Gradio）** 並掛 GPU，
搭配 `inference/inference__launch_gradio_web_ui.py` 與模型權重；此路線非本靜態頁範圍。

## 更新資料
重新評估後，重跑萃取腳本即可刷新 `data.js`（見專案對話紀錄之產生指令）。

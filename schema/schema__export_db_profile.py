#!/usr/bin/env python3
"""
schema__export_db_profile.py
────────────────────────────────────────────────────────────────────────────
從 WP_M09 資料庫的 9 個 View 匯出「資料輪廓」，供 Claude 生成訓練題目。

匯出內容（每個 View）：
  1. row_count        — 總筆數
  2. distinct_values   — 關鍵文字欄位的 DISTINCT 值（完整清單）
  3. date_range        — 日期相關欄位的 MIN/MAX
  4. numeric_stats     — 數值欄位的 MIN/MAX/AVG
  5. value_distribution — 列舉型欄位的值分佈（如 isSale, isDel, isStop）
  6. id_samples        — 單號欄位的取樣（前 20 筆 DISTINCT）
  7. top_combos        — 常見組合（如 pvName+WarehouseName 出現次數前 20）

產出：data/wp_m09/schema/db_profile.json（約 200-500KB）

執行方式：
  python schema/schema__export_db_profile.py
  python schema/schema__export_db_profile.py --server "SHANE\\SQLEXPRESS"
  python schema/schema__export_db_profile.py --output data/wp_m09/schema/db_profile.json
"""

import argparse
import json
import sys
import io
from datetime import datetime, date
from decimal import Decimal

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

# ── 設定 ──────────────────────────────────────────────────────
DEFAULT_SERVER = r"SHANE\SQLEXPRESS"
DEFAULT_DB = "WP_M09"
DEFAULT_OUTPUT = "data/wp_m09/schema/db_profile.json"

# ── 9 Views 定義 ──────────────────────────────────────────────
# 每個 View 的匯出設定
VIEW_CONFIG = {
    "WP_vAcctIn": {
        "description": "應收帳款（收款單 + 明細）",
        "has_isDel": True,
        "has_dtlIsDel": True,
        "id_col": "acctInId",  # 單號，前 8 碼=日期
        "distinct_cols": [
            "memName", "memId", "pName", "pBarcode", "pCode",
            "pNameS", "empId",
        ],
        "numeric_cols": [
            "amount", "oStkDtlAmt", "oStkDtlQty", "oStkDtlAmtTotal",
            "outStkAmtTotal", "discount", "discountShare",
            "dtlDiscnt", "dtlDiscntShare",
        ],
        "date_cols": ["acctInDate"],
        "distribution_cols": ["isDel", "dtlIsDel"],
    },
    "WP_vAcctOut": {
        "description": "應付帳款（付款單 + 明細）",
        "has_isDel": True,
        "has_dtlIsDel": True,
        "id_col": "acctOutId",
        "distinct_cols": [
            "pvName", "pvId", "pName", "pBarcode", "pCode",
            "pNameS", "empId",
        ],
        "numeric_cols": [
            "amount", "inStkDtlAmt", "inStkDtlQty", "inStkDtlAmtTotal",
            "inStkAmtTotal", "discount", "discountShare",
            "dtlDiscnt", "dtlDiscntShare",
        ],
        "date_cols": ["acctOutDate"],
        "distribution_cols": ["isDel", "dtlIsDel"],
    },
    "WP_vOutStock": {
        "description": "銷售/出庫單（出庫單 + 明細）",
        "has_isDel": True,
        "has_dtlIsDel": True,
        "id_col": "OutStkId",
        "distinct_cols": [
            "memName", "memId", "pName", "pBarcode", "pCode",
            "pNameS", "empId", "WarehouseName",
        ],
        "numeric_cols": [
            "oStkDtlAmt", "oStkDtlQty", "oStkDtlAmtTotal",
            "oStkAmtTotal", "discount", "discountShare",
        ],
        "date_cols": [],
        "distribution_cols": ["isDel", "dtlIsDel"],
    },
    "WP_vTransfer": {
        "description": "調撥單（倉庫間調撥 + 明細）",
        "has_isDel": True,
        "has_dtlIsDel": True,
        "id_col": "TransferId",
        "distinct_cols": [
            "pName", "pBarcode", "pCode", "pNameS",
            "empId", "FromWarehouseName", "ToWarehouseName",
        ],
        "numeric_cols": ["transferDtlQty"],
        "date_cols": [],
        "distribution_cols": ["isDel", "dtlIsDel"],
    },
    "WP_vMemberDeposit": {
        "description": "會員儲值（到期日管理）",
        "has_isDel": True,
        "has_dtlIsDel": False,
        "id_col": None,
        "distinct_cols": [
            "memName", "memId", "empId",
        ],
        "numeric_cols": ["amount"],
        "date_cols": ["endDate", "timeCreate"],
        "distribution_cols": ["isDel"],
    },
    "WP_vPdCombine": {
        "description": "組合商品（主商品 + 子商品）",
        "has_isDel": True,
        "has_dtlIsDel": False,
        "id_col": None,
        "distinct_cols": [
            "pName", "sPName", "sPBarcode",
        ],
        "numeric_cols": [
            "priceStd", "pQty", "sCostStd", "sPriceStd",
        ],
        "date_cols": [],
        "distribution_cols": ["isDel", "isUpdStock"],
    },
    "WP_vInventory": {
        "description": "庫存（每倉庫×每商品一筆）",
        "has_isDel": False,
        "has_dtlIsDel": False,
        "id_col": None,
        "distinct_cols": [
            "pName", "pBarcode", "pCode", "pvName", "pvId",
            "WarehouseName", "pUName",
        ],
        "numeric_cols": [
            "qty", "qtyNow", "priceStd", "costStd",
        ],
        "date_cols": [],
        "distribution_cols": ["isSale"],
    },
    "WP_vProduct": {
        "description": "商品主檔（每商品一筆）",
        "has_isDel": False,
        "has_dtlIsDel": False,
        "id_col": None,
        "distinct_cols": [
            "pName", "pBarcode", "pCode", "pvName", "pvId",
            "pUName", "pNameS",
        ],
        "numeric_cols": [
            "qtyNow", "priceStd", "costStd", "priceA", "priceB",
        ],
        "date_cols": [],
        "distribution_cols": ["isSale", "isTax"],
    },
    "WP_vProvider": {
        "description": "供應商主檔",
        "has_isDel": False,
        "has_dtlIsDel": False,
        "id_col": None,
        "distinct_cols": [
            "pvName", "pvId", "pvTel", "pvFax", "pvContact",
            "pvAddr",
        ],
        "numeric_cols": [],
        "date_cols": [],
        "distribution_cols": ["isStop"],
    },
}


# ── JSON 序列化輔助 ──────────────────────────────────────────
class ProfileEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (datetime, date)):
            return obj.isoformat()
        if isinstance(obj, Decimal):
            return float(obj)
        return super().default(obj)


# ── 主流程 ────────────────────────────────────────────────────
def export_profile(server, db, output_path):
    import pyodbc

    conn_str = (
        f"DRIVER={{ODBC Driver 17 for SQL Server}};"
        f"SERVER={server};DATABASE={db};Trusted_Connection=yes;"
    )
    print(f"連線 {server}/{db} ...")
    conn = pyodbc.connect(conn_str, timeout=30)
    cursor = conn.cursor()

    profile = {
        "_meta": {
            "generated_at": datetime.now().isoformat(),
            "server": server,
            "database": db,
            "description": "WP_M09 資料庫輪廓，用於生成 Text-to-SQL 訓練資料",
        },
        "views": {},
    }

    for view_name, config in VIEW_CONFIG.items():
        print(f"\n{'='*60}")
        print(f"匯出 {view_name} ({config['description']}) ...")
        vdata = {"description": config["description"]}

        # ── 1. Row count ──
        cursor.execute(f"SELECT COUNT(*) FROM WP_M09.dbo.{view_name}")
        vdata["row_count"] = cursor.fetchone()[0]
        print(f"  總筆數: {vdata['row_count']:,}")

        # 有 isDel 的 View 也統計 isDel='N' 的筆數
        if config["has_isDel"]:
            cursor.execute(
                f"SELECT COUNT(*) FROM WP_M09.dbo.{view_name} WHERE isDel='N'"
            )
            vdata["active_row_count"] = cursor.fetchone()[0]
            print(f"  有效筆數 (isDel='N'): {vdata['active_row_count']:,}")

        # ── 2. Distinct values ──
        vdata["distinct_values"] = {}
        for col in config["distinct_cols"]:
            try:
                cursor.execute(
                    f"SELECT DISTINCT {col} FROM WP_M09.dbo.{view_name} "
                    f"WHERE {col} IS NOT NULL AND {col} <> '' "
                    f"ORDER BY {col}"
                )
                vals = [row[0] for row in cursor.fetchall()]
                vdata["distinct_values"][col] = {
                    "count": len(vals),
                    "values": vals,
                }
                print(f"  {col}: {len(vals)} distinct values")
            except Exception as e:
                print(f"  {col}: ERROR - {e}")
                vdata["distinct_values"][col] = {"count": 0, "values": [], "error": str(e)}

        # ── 3. Date range ──
        if config["date_cols"]:
            vdata["date_range"] = {}
            for col in config["date_cols"]:
                try:
                    cursor.execute(
                        f"SELECT MIN({col}), MAX({col}) "
                        f"FROM WP_M09.dbo.{view_name} "
                        f"WHERE {col} IS NOT NULL"
                    )
                    row = cursor.fetchone()
                    vdata["date_range"][col] = {
                        "min": row[0].isoformat() if row[0] else None,
                        "max": row[1].isoformat() if row[1] else None,
                    }
                    print(f"  {col}: {row[0]} ~ {row[1]}")
                except Exception as e:
                    print(f"  {col} date: ERROR - {e}")

        # 對有 ID 欄位的 View，用 ID 前 8 碼推算日期範圍
        if config["id_col"]:
            id_col = config["id_col"]
            try:
                cursor.execute(
                    f"SELECT MIN(LEFT({id_col},8)), MAX(LEFT({id_col},8)) "
                    f"FROM WP_M09.dbo.{view_name} "
                    f"WHERE {id_col} IS NOT NULL AND LEN({id_col}) >= 8"
                )
                row = cursor.fetchone()
                if "date_range" not in vdata:
                    vdata["date_range"] = {}
                vdata["date_range"][f"{id_col}_prefix"] = {
                    "min": row[0],
                    "max": row[1],
                    "note": "前 8 碼 = YYYYMMDD 日期",
                }
                print(f"  {id_col} 日期範圍: {row[0]} ~ {row[1]}")

                # 也統計每月筆數
                cursor.execute(
                    f"SELECT LEFT({id_col},6) AS ym, COUNT(*) AS cnt "
                    f"FROM WP_M09.dbo.{view_name} "
                    f"WHERE {id_col} IS NOT NULL AND LEN({id_col}) >= 8 "
                    f"GROUP BY LEFT({id_col},6) ORDER BY ym"
                )
                monthly = {row[0]: row[1] for row in cursor.fetchall()}
                vdata["date_range"][f"{id_col}_monthly_count"] = monthly
                print(f"  月份分佈: {monthly}")
            except Exception as e:
                print(f"  {id_col} prefix: ERROR - {e}")

        # ── 4. Numeric stats ──
        if config["numeric_cols"]:
            vdata["numeric_stats"] = {}
            for col in config["numeric_cols"]:
                try:
                    cursor.execute(
                        f"SELECT MIN(CAST({col} AS FLOAT)), "
                        f"MAX(CAST({col} AS FLOAT)), "
                        f"AVG(CAST({col} AS FLOAT)), "
                        f"COUNT(DISTINCT {col}) "
                        f"FROM WP_M09.dbo.{view_name} "
                        f"WHERE {col} IS NOT NULL"
                    )
                    row = cursor.fetchone()
                    vdata["numeric_stats"][col] = {
                        "min": round(row[0], 2) if row[0] is not None else None,
                        "max": round(row[1], 2) if row[1] is not None else None,
                        "avg": round(row[2], 2) if row[2] is not None else None,
                        "distinct_count": row[3],
                    }
                    print(f"  {col}: min={row[0]}, max={row[1]}, avg={row[2]:.1f}, distinct={row[3]}")
                except Exception as e:
                    print(f"  {col} numeric: ERROR - {e}")

        # ── 5. Value distribution ──
        if config["distribution_cols"]:
            vdata["value_distribution"] = {}
            for col in config["distribution_cols"]:
                try:
                    cursor.execute(
                        f"SELECT {col}, COUNT(*) "
                        f"FROM WP_M09.dbo.{view_name} "
                        f"GROUP BY {col} ORDER BY {col}"
                    )
                    dist = {str(row[0]): row[1] for row in cursor.fetchall()}
                    vdata["value_distribution"][col] = dist
                    print(f"  {col} 分佈: {dist}")
                except Exception as e:
                    print(f"  {col} dist: ERROR - {e}")

        # ── 6. ID samples ──
        if config["id_col"]:
            id_col = config["id_col"]
            try:
                # 取有效（isDel='N'）的 ID 樣本，每月各取幾筆
                where = "WHERE isDel='N'" if config["has_isDel"] else ""
                cursor.execute(
                    f"SELECT DISTINCT TOP 50 {id_col} "
                    f"FROM WP_M09.dbo.{view_name} {where} "
                    f"ORDER BY {id_col}"
                )
                vdata["id_samples"] = [row[0] for row in cursor.fetchall()]
                print(f"  ID 樣本: {len(vdata['id_samples'])} 筆")
            except Exception as e:
                print(f"  ID sample: ERROR - {e}")

        # ── 7. View-specific combos ──
        vdata["top_combos"] = {}

        # Inventory: pvName + WarehouseName 組合
        if view_name == "WP_vInventory":
            try:
                cursor.execute(
                    "SELECT TOP 30 pvName, WarehouseName, COUNT(*) AS cnt "
                    "FROM WP_M09.dbo.WP_vInventory "
                    "WHERE pvName IS NOT NULL "
                    "GROUP BY pvName, WarehouseName "
                    "ORDER BY cnt DESC"
                )
                vdata["top_combos"]["pvName_x_WarehouseName"] = [
                    {"pvName": r[0], "WarehouseName": r[1], "count": r[2]}
                    for r in cursor.fetchall()
                ]
            except Exception as e:
                print(f"  Inventory combo: ERROR - {e}")

        # PdCombine: pName + sPName 組合
        if view_name == "WP_vPdCombine":
            try:
                cursor.execute(
                    "SELECT pName, sPName, pQty, sCostStd "
                    "FROM WP_M09.dbo.WP_vPdCombine "
                    "WHERE isDel='N' "
                    "ORDER BY pName, sPName"
                )
                vdata["top_combos"]["all_active_combos"] = [
                    {"pName": r[0], "sPName": r[1], "pQty": r[2],
                     "sCostStd": float(r[3]) if r[3] else None}
                    for r in cursor.fetchall()
                ]
            except Exception as e:
                print(f"  PdCombine combo: ERROR - {e}")

        # OutStock: 熱門商品 TOP 20
        if view_name == "WP_vOutStock":
            try:
                cursor.execute(
                    "SELECT TOP 20 pName, COUNT(*) AS cnt "
                    "FROM WP_M09.dbo.WP_vOutStock "
                    "WHERE isDel='N' AND dtlIsDel='N' AND pName IS NOT NULL "
                    "GROUP BY pName ORDER BY cnt DESC"
                )
                vdata["top_combos"]["top_products"] = [
                    {"pName": r[0], "count": r[1]} for r in cursor.fetchall()
                ]
            except Exception as e:
                print(f"  OutStock combo: ERROR - {e}")

        # MemberDeposit: 熱門會員 TOP 20
        if view_name == "WP_vMemberDeposit":
            try:
                cursor.execute(
                    "SELECT TOP 20 memName, COUNT(*) AS cnt, SUM(amount) AS total "
                    "FROM WP_M09.dbo.WP_vMemberDeposit "
                    "WHERE isDel='N' AND memName IS NOT NULL "
                    "GROUP BY memName ORDER BY cnt DESC"
                )
                vdata["top_combos"]["top_members"] = [
                    {"memName": r[0], "count": r[1],
                     "total_amount": float(r[2]) if r[2] else None}
                    for r in cursor.fetchall()
                ]
            except Exception as e:
                print(f"  MemberDeposit combo: ERROR - {e}")

        profile["views"][view_name] = vdata

    # ── 寫入 JSON ──
    conn.close()

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(profile, f, ensure_ascii=False, indent=2, cls=ProfileEncoder)

    file_size = len(open(output_path, "rb").read()) / 1024
    print(f"\n{'='*60}")
    print(f"匯出完成: {output_path} ({file_size:.1f} KB)")
    print(f"共 {len(profile['views'])} 個 View")


# ── CLI ───────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="匯出 WP_M09 資料庫輪廓（供生成訓練題目用）"
    )
    parser.add_argument(
        "--server", default=DEFAULT_SERVER,
        help=f"SQL Server instance (default: {DEFAULT_SERVER})"
    )
    parser.add_argument(
        "--db", default=DEFAULT_DB,
        help=f"Database name (default: {DEFAULT_DB})"
    )
    parser.add_argument(
        "--output", default=DEFAULT_OUTPUT,
        help=f"Output JSON path (default: {DEFAULT_OUTPUT})"
    )
    args = parser.parse_args()

    export_profile(args.server, args.db, args.output)

#!/usr/bin/env python3
"""
schema__create_sample_erp_db.py
建立 SAMPLE_ERP 去識別化資料庫，從 WP_M09 複製並去識別化全量資料。

步驟：
  1. 在 SQL Server 建立 SAMPLE_ERP 資料庫 + 10 張表
  2. 從 WP_M09 的 10 個 View 讀取全量資料
  3. 欄位名映射 + 實體值替換（人名/公司名/倉庫名）
  4. Batch INSERT 至 SAMPLE_ERP

用法：
  python schema/schema__create_sample_erp_db.py                    # 建庫 + 填資料
  python schema/schema__create_sample_erp_db.py --dry-run          # 只印 DDL，不執行
  python schema/schema__create_sample_erp_db.py --drop-existing    # 刪除舊庫重建
  python schema/schema__create_sample_erp_db.py --schema-only      # 只建表不填資料
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent

# ============================================================
# 路徑
# ============================================================
DEID_SCHEMA = _ROOT / "data" / "sample_erp" / "schema" / "view_schema_and_samples.json"
MAPPING_PATH = _ROOT / "deidentify" / "deidentify__mapping.json"
ENTITY_PATH = _ROOT / "deidentify" / "entity_mapping.json"

DB_HOST = r"SHANE\SQLEXPRESS"
SOURCE_DB = "WP_M09"
TARGET_DB = "SAMPLE_ERP"

# View 映射：WP_M09 原始名 → SAMPLE_ERP 去識別化名
VIEW_MAP = {
    "WP_vAcctIn":        "V_Receivable",
    "WP_vAcctOut":       "V_Payable",
    "WP_vInStock":       "V_PurchaseOrder",
    "WP_vOutStock":      "V_SalesOrder",
    "WP_vTransfer":      "V_Transfer",
    "WP_vInventory":     "V_Inventory",
    "WP_vProduct":       "V_Product",
    "WP_vProvider":      "V_Supplier",
    "WP_vMemberDeposit": "V_Deposit",
    "WP_vPdCombine":     "V_BundleItem",
}

# SQL Server 型別映射（同 deidentify__gen_schema.py）
TYPE_MAP = {
    "int": "INT",
    "varchar": "VARCHAR(50)",
    "nvarchar": "NVARCHAR(200)",
    "char": "CHAR(1)",
    "money": "MONEY",
    "datetime": "DATETIME",
    "smallint": "SMALLINT",
    "decimal": "DECIMAL(18,4)",
    "bit": "BIT",
    "float": "FLOAT",
    "tinyint": "TINYINT",
    "text": "NVARCHAR(MAX)",
    "ntext": "NVARCHAR(MAX)",
    "numeric": "DECIMAL(18,4)",
}

BATCH_SIZE = 500


# ============================================================
# 載入映射
# ============================================================
def load_mappings():
    """載入欄位映射和實體值映射。"""
    with open(MAPPING_PATH, "r", encoding="utf-8") as f:
        mapping = json.load(f)

    with open(ENTITY_PATH, "r", encoding="utf-8") as f:
        entities = json.load(f)

    col_map = mapping["columns"]
    keep_fields = set(mapping.get("keep_entity_types", []))

    # 合併所有實體值映射
    entity_map = {}
    entity_map.update(entities.get("member_names", {}))
    entity_map.update(entities.get("supplier_names", {}))
    entity_map.update(entities.get("supplier_owners", {}))
    entity_map.update(entities.get("employee_names", {}))
    entity_map.update(mapping.get("warehouse_names", {}))
    entity_map.update(entities.get("other_pii", {}))
    # 移除 key==value 的項目
    entity_map = {k: v for k, v in entity_map.items() if k != v}

    return col_map, entity_map, keep_fields


def load_deid_schema():
    """載入去識別化 schema（欄位名+型別）。"""
    with open(DEID_SCHEMA, "r", encoding="utf-8") as f:
        return json.load(f)


# ============================================================
# 生成 DDL
# ============================================================
def create_database(cursor, drop_existing=False):
    """在 SQL Server 上建立 SAMPLE_ERP 資料庫。"""
    # 檢查是否已存在
    cursor.execute("SELECT DB_ID('SAMPLE_ERP')")
    exists = cursor.fetchone()[0] is not None

    if exists and not drop_existing:
        raise RuntimeError(
            f"{TARGET_DB} already exists. Use --drop-existing to recreate."
        )

    if exists and drop_existing:
        cursor.execute(
            f"ALTER DATABASE {TARGET_DB} SET SINGLE_USER WITH ROLLBACK IMMEDIATE"
        )
        cursor.execute(f"DROP DATABASE {TARGET_DB}")
        print(f"  已刪除舊資料庫 {TARGET_DB}")

    cursor.execute(f"CREATE DATABASE {TARGET_DB}")
    print(f"  已建立資料庫 {TARGET_DB}")


def gen_create_tables_ddl(schema):
    """生成 10 張表的 CREATE TABLE DDL。"""
    statements = []
    for view_name, info in schema.items():
        cols = info["schema"]
        col_defs = []
        for c in cols:
            sql_type = TYPE_MAP.get(c["type"], "NVARCHAR(200)")
            col_defs.append(f"    [{c['name']}] {sql_type}")
        ddl = f"CREATE TABLE dbo.{view_name} (\n"
        ddl += ",\n".join(col_defs)
        ddl += "\n);"
        statements.append((view_name, ddl))
    return statements


# ============================================================
# 去識別化單筆資料
# ============================================================
def deidentify_row(row, orig_col_names, col_map, entity_map, keep_fields):
    """將一筆 WP_M09 資料去識別化。

    Args:
        row: pyodbc Row object
        orig_col_names: 原始欄位名列表
        col_map: 欄位名映射（原始→去識別化）
        entity_map: 實體值映射
        keep_fields: 不替換實體值的欄位名（原始名）

    Returns:
        dict: {去識別化欄位名: 去識別化值}
    """
    result = {}
    for i, orig_col in enumerate(orig_col_names):
        val = row[i]
        deid_col = col_map.get(orig_col, orig_col)

        # 實體值替換（只替換字串值，且不在 keep_fields 中的欄位）
        if isinstance(val, str) and orig_col not in keep_fields and val in entity_map:
            val = entity_map[val]

        result[deid_col] = val
    return result


# ============================================================
# 主流程
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="建立 SAMPLE_ERP 去識別化資料庫")
    parser.add_argument("--dry-run", action="store_true", help="只印 DDL，不執行")
    parser.add_argument("--drop-existing", action="store_true", help="刪除舊庫重建")
    parser.add_argument("--schema-only", action="store_true", help="只建表不填資料")
    parser.add_argument("--host", default=DB_HOST, help=f"SQL Server host (default: {DB_HOST})")
    args = parser.parse_args()

    print("=" * 60)
    print("  SAMPLE_ERP 去識別化資料庫建立工具")
    print("=" * 60)

    # 載入設定
    print("\n[1/4] 載入映射設定...")
    col_map, entity_map, keep_fields = load_mappings()
    schema = load_deid_schema()
    print(f"  欄位映射: {len(col_map)} 組")
    print(f"  實體值映射: {len(entity_map)} 組")
    print(f"  保留欄位: {keep_fields}")
    print(f"  目標表: {len(schema)} 張")

    # 生成 DDL
    print("\n[2/4] 生成 DDL...")
    create_tables = gen_create_tables_ddl(schema)

    if args.dry_run:
        print("\n-- ===== CREATE DATABASE =====")
        print(f"CREATE DATABASE {TARGET_DB};")
        print(f"\nUSE {TARGET_DB};")
        for view_name, ddl in create_tables:
            print(f"\n-- {view_name}")
            print(ddl)
        print(f"\n-- Total: {len(create_tables)} tables")
        print("\n[DRY RUN] 不執行任何操作。")
        return

    # 連接 SQL Server
    print("\n[3/4] 連接 SQL Server 並建立 Schema...")
    try:
        import pyodbc
    except ImportError:
        print("[ERROR] pyodbc 未安裝。請執行: pip install pyodbc")
        sys.exit(1)

    conn_str_master = (
        f"DRIVER={{ODBC Driver 17 for SQL Server}};"
        f"SERVER={args.host};"
        f"DATABASE=master;"
        f"Trusted_Connection=yes;"
    )

    try:
        conn = pyodbc.connect(conn_str_master, autocommit=True, timeout=10)
        cursor = conn.cursor()
        print(f"  已連接: {args.host}/master")
    except Exception as e:
        print(f"[ERROR] 無法連接 SQL Server: {e}")
        sys.exit(1)

    # 建庫
    try:
        create_database(cursor, drop_existing=args.drop_existing)
    except RuntimeError as e:
        print(f"[ERROR] {e}")
        conn.close()
        sys.exit(1)

    # 切換到新資料庫
    cursor.execute(f"USE {TARGET_DB}")

    # 建表
    for view_name, ddl in create_tables:
        cursor.execute(ddl)
        print(f"  建表: {view_name}")

    conn.close()
    print("  Schema 建立完成")

    if args.schema_only:
        print("\n[SCHEMA ONLY] 跳過資料填充。")
        return

    # 填充資料
    print(f"\n[4/4] 從 {SOURCE_DB} 複製並去識別化資料...")

    # 連接來源 DB
    conn_src_str = (
        f"DRIVER={{ODBC Driver 17 for SQL Server}};"
        f"SERVER={args.host};"
        f"DATABASE={SOURCE_DB};"
        f"Trusted_Connection=yes;"
    )
    conn_src = pyodbc.connect(conn_src_str, timeout=10)
    cursor_src = conn_src.cursor()

    # 連接目標 DB
    conn_tgt_str = (
        f"DRIVER={{ODBC Driver 17 for SQL Server}};"
        f"SERVER={args.host};"
        f"DATABASE={TARGET_DB};"
        f"Trusted_Connection=yes;"
    )
    conn_tgt = pyodbc.connect(conn_tgt_str, autocommit=False, timeout=10)
    cursor_tgt = conn_tgt.cursor()

    # 反轉 VIEW_MAP: deid_name → orig_name
    rev_view_map = {v: k for k, v in VIEW_MAP.items()}

    total_rows = 0
    t_start = time.time()

    for deid_view, info in schema.items():
        orig_view = rev_view_map.get(deid_view)
        if not orig_view:
            print(f"  [SKIP] {deid_view}: 無對應原始 View")
            continue

        deid_cols = [c["name"] for c in info["schema"]]

        # 讀取原始 View 的欄位名
        try:
            cursor_src.execute(f"SELECT TOP 0 * FROM {SOURCE_DB}.dbo.{orig_view}")
            orig_col_names = [desc[0] for desc in cursor_src.description]
        except Exception as e:
            print(f"  [ERROR] {orig_view}: {e}")
            continue

        # 驗證欄位數量匹配
        if len(orig_col_names) != len(deid_cols):
            print(f"  [WARN] {orig_view}: 欄位數不匹配 "
                  f"(原始={len(orig_col_names)}, 去識別化={len(deid_cols)})")
            # 嘗試用映射建立對應關係
            pass

        # 讀取全量資料
        t_view = time.time()
        cursor_src.execute(f"SELECT * FROM {SOURCE_DB}.dbo.{orig_view}")

        # 準備 INSERT 語句
        placeholders = ", ".join(["?"] * len(deid_cols))
        col_list = ", ".join([f"[{c}]" for c in deid_cols])
        insert_sql = f"INSERT INTO dbo.{deid_view} ({col_list}) VALUES ({placeholders})"

        batch = []
        view_rows = 0

        for row in cursor_src:
            # 去識別化
            deid_row = deidentify_row(row, orig_col_names, col_map, entity_map, keep_fields)
            # 按去識別化欄位順序取值
            values = tuple(deid_row.get(c) for c in deid_cols)
            batch.append(values)
            view_rows += 1

            if len(batch) >= BATCH_SIZE:
                cursor_tgt.executemany(insert_sql, batch)
                conn_tgt.commit()
                batch = []
                print(f"\r  {deid_view}: {view_rows:,} rows...", end="", flush=True)

        # 剩餘批次
        if batch:
            cursor_tgt.executemany(insert_sql, batch)
            conn_tgt.commit()

        elapsed = time.time() - t_view
        print(f"\r  {deid_view} ({orig_view}): {view_rows:,} rows [{elapsed:.1f}s]")
        total_rows += view_rows

    cursor_src.close()
    conn_src.close()
    cursor_tgt.close()
    conn_tgt.close()

    total_time = time.time() - t_start
    print(f"\n{'=' * 60}")
    print(f"  完成！共 {total_rows:,} 筆資料，耗時 {total_time:.1f}s")
    print(f"  資料庫: {args.host}/{TARGET_DB}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()

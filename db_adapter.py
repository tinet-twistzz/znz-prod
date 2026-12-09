"""单一生产数据库接口层（PostgreSQL 版）：全系统（api_server、feishu_bot、rule_patrol）访问数据库的唯一通道。
基于 psycopg (PostgreSQL) 维护 5 张核心表，通过环境变量 DB_URL / DATABASE_URL 零成本直连企业 PostgreSQL。
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import date, datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import random
import re
import threading
from typing import Any, Iterator
from zoneinfo import ZoneInfo

import psycopg
import yaml

from agent.config import MULTI_LABEL
from agent.contracts import DEFAULT_ALERT_OWNER_BY_TYPE
from agent.input_builder import build_rolling_input

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH: str = (
    os.getenv("DB_URL")
    or os.getenv("DATABASE_URL")
    or "postgresql://postgres:postgres@localhost:5432/znz"
)
DEFAULT_YAML_PATH = Path(os.getenv("ALERT_DETAILS_YAML_PATH", PROJECT_DIR / "agent" / "alert_details.yaml"))
ALERT_TYPE_ORDER: tuple[str, ...] = tuple(DEFAULT_ALERT_OWNER_BY_TYPE.keys())
_INITIALIZED_DBS: set[str] = set()
_INIT_LOCK = threading.RLock()
_SEED_LOCK = threading.RLock()
_SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
_YAML_RELEASE_RULE_ID = "__yaml_release__"
_YAML_SYNC_STATUS = "YAML_SYNCED"
_YAML_SYNC_LOCK_KEY = 79184321


def resolve_db_url(db_path: Path | str | None = None) -> str:
    raw = str(db_path or os.getenv("DB_URL") or os.getenv("DATABASE_URL") or DEFAULT_DB_PATH).strip()
    return re.sub(r"^(postgres(?:ql)?):/([^/])", r"\1://\2", raw)


class _PgConnectionWrapper:
    """轻量包装 psycopg.Connection，兼容原有 con.execute / con.executemany 调用方式。"""
    is_postgres: bool = True

    def __init__(self, con: psycopg.Connection[Any]) -> None:
        self._con = con

    def execute(self, sql: str, params: Any = None) -> psycopg.Cursor[Any]:
        norm_sql = sql.replace("ORDER BY rowid", "ORDER BY ctid")
        if params is not None:
            return self._con.execute(norm_sql, params)
        return self._con.execute(norm_sql)

    def executemany(self, sql: str, params_seq: Any) -> None:
        with self._con.cursor() as cur:
            cur.executemany(sql, params_seq)

    def transaction(self) -> Any:
        return self._con.transaction()

    def close(self) -> None:
        self._con.close()


@contextmanager
def connect_db(db_path: Path | str | None = None, read_only: bool = False) -> Iterator[_PgConnectionWrapper]:
    dsn = resolve_db_url(db_path)
    raw_con = psycopg.connect(
        dsn,
        autocommit=True,
        connect_timeout=2,
        options="-c statement_timeout=10000",
    )
    con = _PgConnectionWrapper(raw_con)
    try:
        yield con
    finally:
        con.close()


def _parse_yaml_rules_map(ypath: Path) -> tuple[dict[str, dict[str, str]], str]:
    items = yaml.safe_load(ypath.read_text(encoding="utf-8")) or []
    rules_map: dict[str, dict[str, str]] = {}
    for item in items:
        if not (isinstance(item, dict) and isinstance(item.get("type"), str)):
            continue
        atype = item["type"].strip()
        if not atype:
            continue
        for raw_ln in str(item.get("details") or "").strip().splitlines():
            m = re.match(r"^-\s*\[([^\[\]]+)\]\s*(.+)$", raw_ln.strip())
            if m:
                rid, content = m.group(1).strip(), m.group(2).strip()
                if rid and content:
                    rules_map[rid] = {"alert_type": atype, "content": content}
    canonical = json.dumps(rules_map, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    yaml_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return rules_map, yaml_hash


def _insert_yaml_audit_row(
    con: _PgConnectionWrapper,
    patrol_id: str,
    rid: str,
    atype: str,
    old_content: str,
    new_content: str,
    diagnosis: str,
    rework_history_json: str,
    final_status: str,
    created_at: str,
) -> None:
    con.execute(
        """
        INSERT INTO patrol_audit_log (
            patrol_id, rule_id, alert_type, attempts_used,
            old_content, new_content, diagnosis,
            rework_history_json, final_status, created_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (patrol_id) DO UPDATE SET
            rule_id = EXCLUDED.rule_id,
            alert_type = EXCLUDED.alert_type,
            attempts_used = EXCLUDED.attempts_used,
            old_content = EXCLUDED.old_content,
            new_content = EXCLUDED.new_content,
            diagnosis = EXCLUDED.diagnosis,
            rework_history_json = EXCLUDED.rework_history_json,
            final_status = EXCLUDED.final_status,
            created_at = EXCLUDED.created_at
        """,
        [
            patrol_id,
            rid,
            atype,
            0,
            old_content,
            new_content,
            diagnosis,
            rework_history_json,
            final_status,
            created_at,
        ],
    )


def _upsert_yaml_sync_baseline(
    con: _PgConnectionWrapper,
    rules_map: dict[str, dict[str, str]],
    yaml_hash: str,
    now_str: str,
    diagnosis: str = "随代码发布同步预警细则基线",
) -> None:
    _insert_yaml_audit_row(
        con=con,
        patrol_id=f"yaml_sync_{yaml_hash[:16]}",
        rid=_YAML_RELEASE_RULE_ID,
        atype="__system__",
        old_content="",
        new_content=yaml_hash,
        diagnosis=diagnosis,
        rework_history_json=json.dumps(rules_map, ensure_ascii=False),
        final_status=_YAML_SYNC_STATUS,
        created_at=now_str,
    )


def seed_playbook_from_yaml(db_path: Path | str | None = None, yaml_path: Path | str | None = None) -> int:
    ypath = Path(yaml_path or DEFAULT_YAML_PATH)
    items = yaml.safe_load(ypath.read_text(encoding="utf-8"))
    rules_map, yaml_hash = _parse_yaml_rules_map(ypath)
    with _SEED_LOCK:
        with connect_db(db_path) as con:
            with con.transaction():
                con.execute("SELECT pg_advisory_xact_lock(%s)", [_YAML_SYNC_LOCK_KEY])
                existing = {
                    str(r[0]): (int(r[1] or 0), str(r[2] or "[]"))
                    for r in con.execute(
                        "SELECT rule_id, count, source_cust_ids FROM playbook_rules_ledger FOR UPDATE"
                    ).fetchall()
                }
                rule_rows = []
                for item in items:
                    atype = item["type"].strip()
                    for raw_ln in item["details"].strip().splitlines():
                        m = re.match(r"^-\s*\[([^\[\]]+)\]\s*(.+)$", raw_ln.strip())
                        if m:
                            rid, content = m.group(1).strip(), m.group(2).strip()
                            cnt, sids = existing.get(rid, (0, "[]"))
                            rule_rows.append((atype, rid, content, cnt, sids))
                con.execute("DELETE FROM playbook_rules_ledger")
                con.executemany(
                    """
                    INSERT INTO playbook_rules_ledger (alert_type, rule_id, content, count, source_cust_ids)
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (rule_id) DO UPDATE SET
                        alert_type = EXCLUDED.alert_type,
                        content = EXCLUDED.content,
                        count = EXCLUDED.count,
                        source_cust_ids = EXCLUDED.source_cust_ids
                    """,
                    rule_rows,
                )
                has_audit = con.execute("SELECT to_regclass('patrol_audit_log')").fetchone()
                if has_audit and has_audit[0]:
                    now_str = datetime.now(_SHANGHAI_TZ).isoformat(timespec="milliseconds")
                    _upsert_yaml_sync_baseline(
                        con,
                        rules_map,
                        yaml_hash,
                        now_str,
                        diagnosis="手动/初始化灌入预警细则基线",
                    )
    return len(rule_rows)


def sync_yaml_release_to_db(con: _PgConnectionWrapper, ypath: Path) -> int:
    """在现有数据库上安全增量同步随代码发布更新的 YAML 规则，并保留线上教师已改写的未触碰规则。"""
    if not ypath.exists():
        return 0
    curr_map, yaml_hash = _parse_yaml_rules_map(ypath)
    if not curr_map:
        return 0
    now_str = datetime.now(_SHANGHAI_TZ).isoformat(timespec="milliseconds")
    updated_count = 0
    with con.transaction():
        con.execute("SELECT pg_advisory_xact_lock(%s)", [_YAML_SYNC_LOCK_KEY])
        db_rows = {
            str(r[0]): {
                "alert_type": str(r[1] or ""),
                "content": str(r[2] or ""),
                "count": int(r[3] or 0),
                "source_cust_ids": str(r[4] or "[]"),
            }
            for r in con.execute(
                "SELECT rule_id, alert_type, content, count, source_cust_ids FROM playbook_rules_ledger FOR UPDATE"
            ).fetchall()
        }
        if not db_rows:
            con.executemany(
                """
                INSERT INTO playbook_rules_ledger (alert_type, rule_id, content, count, source_cust_ids)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (rule_id) DO UPDATE SET
                    alert_type = EXCLUDED.alert_type,
                    content = EXCLUDED.content,
                    count = EXCLUDED.count,
                    source_cust_ids = EXCLUDED.source_cust_ids
                """,
                [(info["alert_type"], rid, info["content"], 0, "[]") for rid, info in curr_map.items()],
            )
            _upsert_yaml_sync_baseline(con, curr_map, yaml_hash, now_str, diagnosis="首次建表从 YAML 初始化规则台账")
            return len(curr_map)

        prev_row = con.execute(
            """
            SELECT new_content, rework_history_json
            FROM patrol_audit_log
            WHERE rule_id = %s AND final_status = %s
            ORDER BY created_at DESC, ctid DESC
            LIMIT 1
            """,
            [_YAML_RELEASE_RULE_ID, _YAML_SYNC_STATUS],
        ).fetchone()
        if prev_row and str(prev_row[0] or "") == yaml_hash:
            return 0

        db_map = {rid: {"alert_type": info["alert_type"], "content": info["content"]} for rid, info in db_rows.items()}
        if curr_map == db_map:
            if not prev_row:
                _upsert_yaml_sync_baseline(con, curr_map, yaml_hash, now_str, diagnosis="首次对齐现有规则台账基线")
            return 0

        prev_map: dict[str, dict[str, str]] | None = None
        if prev_row and prev_row[1]:
            try:
                parsed_prev = json.loads(str(prev_row[1]))
                if isinstance(parsed_prev, dict):
                    prev_map = parsed_prev
            except Exception:
                prev_map = None

        for rid, curr_info in curr_map.items():
            atype = curr_info["alert_type"]
            curr_content = curr_info["content"]
            rid_hash = hashlib.sha1(rid.encode("utf-8")).hexdigest()[:8]
            patrol_id = f"yaml_{yaml_hash[:8]}_{rid_hash}"
            if rid not in db_rows:
                con.execute(
                    """
                    INSERT INTO playbook_rules_ledger (alert_type, rule_id, content, count, source_cust_ids)
                    VALUES (%s, %s, %s, 0, '[]')
                    ON CONFLICT (rule_id) DO UPDATE SET
                        alert_type = EXCLUDED.alert_type,
                        content = EXCLUDED.content,
                        count = 0,
                        source_cust_ids = '[]'
                    """,
                    [atype, rid, curr_content],
                )
                _insert_yaml_audit_row(
                    con, patrol_id, rid, atype, "", curr_content,
                    "随代码发布新增预警细则并自动入库", "[]", "APPLIED", now_str,
                )
                updated_count += 1
                continue

            db_atype = db_rows[rid]["alert_type"]
            db_content = db_rows[rid]["content"]
            differs_from_db = db_content != curr_content or db_atype != atype
            if prev_map is None:
                should_apply = differs_from_db
            else:
                prev_info = prev_map.get(rid)
                yaml_changed = (
                    not isinstance(prev_info, dict)
                    or prev_info.get("content") != curr_content
                    or prev_info.get("alert_type") != atype
                )
                should_apply = yaml_changed and differs_from_db

            if should_apply:
                con.execute(
                    "UPDATE playbook_rules_ledger SET alert_type = %s, content = %s, count = 0, source_cust_ids = '[]' WHERE rule_id = %s",
                    [atype, curr_content, rid],
                )
                _insert_yaml_audit_row(
                    con, patrol_id, rid, atype, db_content, curr_content,
                    "随代码发布同步预警细则变更（以教师修订口径自动入库）", "[]", "APPLIED", now_str,
                )
                updated_count += 1

        if prev_map is not None:
            for rid, prev_info in prev_map.items():
                if rid not in curr_map and rid in db_rows:
                    rid_hash = hashlib.sha1(rid.encode("utf-8")).hexdigest()[:8]
                    patrol_id = f"yaml_{yaml_hash[:8]}_{rid_hash}"
                    con.execute("DELETE FROM playbook_rules_ledger WHERE rule_id = %s", [rid])
                    _insert_yaml_audit_row(
                        con, patrol_id, rid, db_rows[rid]["alert_type"], db_rows[rid]["content"], "",
                        "随代码发布移除已下线预警细则", "[]", "APPLIED", now_str,
                    )
                    updated_count += 1

        _upsert_yaml_sync_baseline(con, curr_map, yaml_hash, now_str)
    return updated_count


def render_yaml_from_db(db_path: Path | str | None = None, out_yaml_path: Path | str | None = None) -> str:
    ypath = Path(out_yaml_path or DEFAULT_YAML_PATH)
    ref_path = ypath if ypath.exists() else DEFAULT_YAML_PATH
    order_map: dict[str, int] = {}
    if ref_path.exists():
        order_map = {
            rid.strip(): idx
            for idx, rid in enumerate(re.findall(r"^\s*-\s*\[([^\[\]]+)\]", ref_path.read_text(encoding="utf-8"), re.M))
        }
    with connect_db(db_path, read_only=True) as con:
        rule_rows = con.execute(
            "SELECT rule_id, alert_type, content FROM playbook_rules_ledger ORDER BY ctid"
        ).fetchall()
    rule_rows = sorted(rule_rows, key=lambda r: order_map.get(str(r[0]).strip(), 999999))
    by_type: dict[str, list[str]] = {t: [] for t in ALERT_TYPE_ORDER}
    for rid, atype, content in rule_rows:
        atype_str = str(atype)
        by_type.setdefault(atype_str, [])
        flat = " ".join(ln.strip() for ln in str(content).strip().splitlines() if ln.strip())
        by_type[atype_str].append(flat if flat.startswith("- [") else f"- [{rid}] {flat}")
    rendered = "\n\n".join(
        f"- type: {json.dumps(atype, ensure_ascii=False)}\n  details: |\n"
        + "\n".join(f"    {ln}" for ln in rules)
        for atype, rules in by_type.items()
        if rules
    ) + "\n"
    with _SEED_LOCK:
        ypath.write_text(rendered, encoding="utf-8")
    return rendered


def init_production_db(db_path: Path | str | None = None, yaml_path: Path | str | None = None) -> None:
    target = resolve_db_url(db_path)
    if target in _INITIALIZED_DBS:
        return
    with _INIT_LOCK:
        if target in _INITIALIZED_DBS:
            return
        ypath = Path(yaml_path or DEFAULT_YAML_PATH)
        with connect_db(target) as con:
            con.execute(
                """
            CREATE TABLE IF NOT EXISTS chat_messages_store (
                id_cust VARCHAR(64) NOT NULL,
                cname_cust VARCHAR(128),
                group_id VARCHAR(128),
                analysis_date VARCHAR(10) NOT NULL,
                messages_json TEXT,
                PRIMARY KEY (id_cust, analysis_date)
            );
            CREATE TABLE IF NOT EXISTS eval_slice_runs (
                id_cust VARCHAR(64) NOT NULL,
                cname_cust VARCHAR(128),
                analysis_date VARCHAR(10) NOT NULL,
                temperature INTEGER,
                profile_json TEXT,
                items_json TEXT,
                applications_json TEXT,
                snapshot_json TEXT,
                state_changes_json TEXT,
                model_name VARCHAR(64),
                input_tokens INTEGER,
                output_tokens INTEGER,
                PRIMARY KEY (id_cust, analysis_date)
            );
            CREATE TABLE IF NOT EXISTS feishu_alert_feedback (
                alert_id VARCHAR(128) PRIMARY KEY,
                customer_id VARCHAR(64),
                customer_name VARCHAR(128),
                group_id VARCHAR(128),
                evaluated_at VARCHAR(32),
                analysis_date VARCHAR(10),
                types TEXT,
                original_types TEXT,
                owner VARCHAR(32),
                message_ids TEXT,
                rule_ids TEXT,
                supervisor_verdict VARCHAR(32),
                applied_score_delta INTEGER,
                details TEXT,
                feishu_message_id VARCHAR(128),
                advisor VARCHAR(128),
                supervisor VARCHAR(128),
                receive_id VARCHAR(128),
                receive_id_type VARCHAR(32),
                false_positive_reason VARCHAR(64),
                scheduled_push_at VARCHAR(32),
                re_escalated BOOLEAN DEFAULT FALSE
            );
            ALTER TABLE feishu_alert_feedback ADD COLUMN IF NOT EXISTS feishu_message_id VARCHAR(128);
            ALTER TABLE feishu_alert_feedback ADD COLUMN IF NOT EXISTS original_types TEXT;
            ALTER TABLE feishu_alert_feedback ADD COLUMN IF NOT EXISTS applied_score_delta INTEGER;
            ALTER TABLE feishu_alert_feedback ADD COLUMN IF NOT EXISTS advisor VARCHAR(128);
            ALTER TABLE feishu_alert_feedback ADD COLUMN IF NOT EXISTS supervisor VARCHAR(128);
            ALTER TABLE feishu_alert_feedback ADD COLUMN IF NOT EXISTS receive_id VARCHAR(128);
            ALTER TABLE feishu_alert_feedback ADD COLUMN IF NOT EXISTS receive_id_type VARCHAR(32);
            ALTER TABLE feishu_alert_feedback ADD COLUMN IF NOT EXISTS false_positive_reason VARCHAR(64);
            ALTER TABLE feishu_alert_feedback ADD COLUMN IF NOT EXISTS scheduled_push_at VARCHAR(32);
            ALTER TABLE feishu_alert_feedback ADD COLUMN IF NOT EXISTS re_escalated BOOLEAN DEFAULT FALSE;
            CREATE INDEX IF NOT EXISTS idx_feishu_feedback_cust_verdict_date ON feishu_alert_feedback (customer_id, supervisor_verdict, analysis_date DESC);
            CREATE INDEX IF NOT EXISTS idx_feishu_feedback_scheduled_push ON feishu_alert_feedback (scheduled_push_at) WHERE scheduled_push_at IS NOT NULL;
            CREATE TABLE IF NOT EXISTS playbook_rules_ledger (
                alert_type VARCHAR(64),
                rule_id VARCHAR(64) PRIMARY KEY,
                content TEXT,
                count INTEGER,
                source_cust_ids TEXT
            );
            CREATE TABLE IF NOT EXISTS patrol_audit_log (
                patrol_id VARCHAR(64) PRIMARY KEY,
                rule_id VARCHAR(64),
                alert_type VARCHAR(64),
                attempts_used INTEGER,
                old_content TEXT,
                new_content TEXT,
                diagnosis TEXT,
                rework_history_json TEXT,
                final_status VARCHAR(32),
                created_at VARCHAR(32)
            );
            """
            )
            if ypath.exists():
                sync_yaml_release_to_db(con, ypath)
                need_render = True
            else:
                cnt = con.execute("SELECT COUNT(*) FROM playbook_rules_ledger").fetchone()
                need_render = bool(cnt and int(cnt[0] or 0) > 0)
        if need_render:
            render_yaml_from_db(target, ypath)
        _INITIALIZED_DBS.add(target)


# ==============================================================================
# 预留生产数据库标准数据接口
# ==============================================================================

def save_daily_slice_run(
    cid: str,
    cname: str,
    group_id: str,
    day: str,
    messages: list[dict[str, Any]],
    state_before: dict[str, Any],
    prior_snapshots: list[dict[str, Any]],
    result: dict[str, Any],
    metrics: dict[str, Any],
    state_after: dict[str, Any],
    db_path: Path | str | None = None,
    multi_label: bool = MULTI_LABEL,
) -> None:
    """保存线上单日推理上下文与结果，供后续教师 Agent 沙盒回测直接读取。"""
    init_production_db(db_path)
    snap = result.get("snapshot") or {}
    state_changes = result.get("state_changes") or []
    with connect_db(db_path) as con:
        con.execute(
            """
            INSERT INTO chat_messages_store (id_cust, cname_cust, group_id, analysis_date, messages_json)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (id_cust, analysis_date) DO UPDATE SET
                cname_cust = EXCLUDED.cname_cust,
                group_id = EXCLUDED.group_id,
                messages_json = EXCLUDED.messages_json
            """,
            [str(cid), str(cname or ""), str(group_id or ""), str(day), json.dumps(messages, ensure_ascii=False)],
        )
        con.execute(
            """
            INSERT INTO eval_slice_runs (
                id_cust, cname_cust, analysis_date, temperature,
                profile_json, items_json, applications_json,
                snapshot_json, state_changes_json,
                model_name, input_tokens, output_tokens
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (id_cust, analysis_date) DO UPDATE SET
                cname_cust = EXCLUDED.cname_cust,
                temperature = EXCLUDED.temperature,
                profile_json = EXCLUDED.profile_json,
                items_json = EXCLUDED.items_json,
                applications_json = EXCLUDED.applications_json,
                snapshot_json = EXCLUDED.snapshot_json,
                state_changes_json = EXCLUDED.state_changes_json,
                model_name = EXCLUDED.model_name,
                input_tokens = EXCLUDED.input_tokens,
                output_tokens = EXCLUDED.output_tokens
            """,
            [
                str(cid),
                str(cname or ""),
                str(day),
                int(state_after.get("temperature", 65)),
                json.dumps(state_after.get("profile") or {}, ensure_ascii=False),
                json.dumps(state_after.get("items") or {}, ensure_ascii=False),
                json.dumps(state_after.get("applications") or {}, ensure_ascii=False),
                json.dumps(snap, ensure_ascii=False),
                json.dumps(state_changes, ensure_ascii=False),
                str(metrics.get("model_name") or os.getenv("LLM_MODEL", "deepseek-v4.1-flash-1017")),
                int(metrics.get("input_tokens") or 0),
                int(metrics.get("output_tokens") or 0),
            ],
        )


def load_customer_payload(cid: str, db_path: Path | str | None = None) -> dict[str, Any] | None:
    """为指定客户组装标准 daily_chat.v1 格式的 payload。"""
    with connect_db(db_path, read_only=True) as con:
        rows = con.execute(
            "SELECT group_id, analysis_date, messages_json FROM chat_messages_store WHERE id_cust = %s ORDER BY analysis_date",
            [str(cid)],
        ).fetchall()
    if not rows:
        return None
    days_payload: dict[str, list[dict[str, Any]]] = {}
    group_id = str(rows[-1][0] or "")
    for gid, adate, m_json in rows:
        days_payload[str(adate)] = json.loads(m_json) if m_json else []
    return {
        "schema_version": "daily_chat.v1",
        "customer_id": str(cid),
        "group_id": group_id,
        "day_count": len(days_payload),
        "message_count": sum(len(v) for v in days_payload.values()),
        "days": days_payload,
    }


def _reconstruct_state_and_priors(
    con: _PgConnectionWrapper,
    cid: str,
    adate: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    snap_rows = con.execute(
        """
        SELECT snapshot_json
        FROM eval_slice_runs
        WHERE id_cust = %s AND analysis_date < %s
        ORDER BY analysis_date ASC
        """,
        [str(cid), str(adate)],
    ).fetchall()
    priors = [json.loads(r[0]) for r in snap_rows if r and r[0]]
    if snap_rows:
        last = con.execute(
            """
            SELECT analysis_date, temperature, profile_json, items_json, applications_json
            FROM eval_slice_runs
            WHERE id_cust = %s AND analysis_date < %s
            ORDER BY analysis_date DESC
            LIMIT 1
            """,
            [str(cid), str(adate)],
        ).fetchone()
        state_before_obj = {
            "schema_version": "long_term_state.v1",
            "state_revision": len(snap_rows),
            "as_of_date": str(last[0]),
            "temperature": int(last[1] if last[1] is not None else 65),
            "profile": json.loads(last[2] or "{}"),
            "items": json.loads(last[3] or "{}"),
            "applications": json.loads(last[4] or "{}"),
        }
    else:
        state_before_obj = {
            "schema_version": "long_term_state.v1",
            "state_revision": 0,
            "as_of_date": None,
            "temperature": 65,
            "profile": {},
            "items": {},
            "applications": {},
        }
    return state_before_obj, priors


def load_customer_context_before_day(
    cid: str,
    adate: str,
    db_path: Path | str | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any], list[dict[str, Any]]]:
    """按单客户预加载 adate 之前的历史聊天记录、最新长期状态与历史快照列表。"""
    if not cid or not adate:
        return (
            {},
            {
                "schema_version": "long_term_state.v1",
                "state_revision": 0,
                "as_of_date": None,
                "temperature": 65,
                "profile": {},
                "items": {},
                "applications": {},
            },
            [],
        )
    init_production_db(db_path)
    with connect_db(db_path, read_only=True) as con:
        msg_rows = con.execute(
            """
            SELECT analysis_date, messages_json
            FROM chat_messages_store
            WHERE id_cust = %s AND analysis_date < %s
            ORDER BY analysis_date ASC
            """,
            [str(cid), str(adate)],
        ).fetchall()
        past_days: dict[str, list[dict[str, Any]]] = {
            str(r[0]): (json.loads(r[1]) if r[1] else []) for r in msg_rows if r and r[0]
        }
        state_before_obj, priors = _reconstruct_state_and_priors(con, str(cid), str(adate))
    return past_days, state_before_obj, priors


def load_recent_deferred_feedbacks(
    cid: str,
    adate: str,
    deferred_verdict: str = "暂不发起",
    window_days: int = 7,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """加载客户在 adate 之前窗口期内仍生效的“暂不发起”人工反馈记录，供后续 AI 结合最新群聊判断风险是否升级或解决。"""
    if not cid or not adate or window_days == 0 or not deferred_verdict:
        return []
    try:
        curr_dt = date.fromisoformat(str(adate).strip())
    except ValueError:
        return []
    curr_iso = curr_dt.isoformat()
    min_iso = (curr_dt - timedelta(days=window_days)).isoformat() if window_days > 0 else ""

    init_production_db(db_path)
    with connect_db(db_path, read_only=True) as con:
        if min_iso:
            rows = con.execute(
                """
                SELECT alert_id, analysis_date, types, original_types, details, supervisor_verdict, evaluated_at
                FROM feishu_alert_feedback
                WHERE customer_id = %s
                  AND supervisor_verdict IS NOT NULL
                  AND analysis_date IS NOT NULL
                  AND analysis_date >= %s
                  AND analysis_date < %s
                ORDER BY analysis_date DESC
                """,
                [str(cid), min_iso, curr_iso],
            ).fetchall()
        else:
            rows = con.execute(
                """
                SELECT alert_id, analysis_date, types, original_types, details, supervisor_verdict, evaluated_at
                FROM feishu_alert_feedback
                WHERE customer_id = %s
                  AND supervisor_verdict IS NOT NULL
                  AND analysis_date IS NOT NULL
                  AND analysis_date < %s
                ORDER BY analysis_date DESC
                """,
                [str(cid), curr_iso],
            ).fetchall()

    def _parse_types(raw: Any) -> list[str]:
        if isinstance(raw, list):
            return [str(x).strip() for x in raw if str(x).strip()]
        if isinstance(raw, str) and raw.strip():
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, list):
                    return [str(x).strip() for x in parsed if str(x).strip()]
            except Exception:
                return [raw.strip()]
        return []

    seen_types: set[str] = set()
    deferred_items: list[dict[str, Any]] = []
    for aid, fb_date, types_raw, orig_types_raw, details, verdict, evaluated_at in rows:
        v_str = str(verdict or "").strip()
        item_types = _parse_types(types_raw) or _parse_types(orig_types_raw)
        if not item_types:
            continue
        if v_str != deferred_verdict:
            seen_types.update(item_types)
            continue
        active_types = [t for t in item_types if t not in seen_types]
        if not active_types:
            continue
        seen_types.update(active_types)
        deferred_items.append(
            {
                "alert_id": str(aid or ""),
                "analysis_date": str(fb_date or ""),
                "types": active_types,
                "details": str(details or ""),
                "supervisor_verdict": v_str,
                "evaluated_at": str(evaluated_at or ""),
            }
        )
    return deferred_items


def _load_customer_payload_with_con(con: _PgConnectionWrapper, cid: str) -> dict[str, Any] | None:
    rows = con.execute(
        "SELECT group_id, analysis_date, messages_json FROM chat_messages_store WHERE id_cust = %s ORDER BY analysis_date",
        [str(cid)],
    ).fetchall()
    if not rows:
        return None
    days_payload: dict[str, list[dict[str, Any]]] = {}
    group_id = str(rows[-1][0] or "")
    for _gid, adate, m_json in rows:
        days_payload[str(adate)] = json.loads(m_json) if m_json else []
    return {
        "schema_version": "daily_chat.v1",
        "customer_id": str(cid),
        "group_id": group_id,
        "day_count": len(days_payload),
        "message_count": sum(len(v) for v in days_payload.values()),
        "days": days_payload,
    }


def load_harmful_cases_for_rule(
    rule_id: str,
    alert_type: str,
    source_cust_ids: str | list[str],
    db_path: Path | str | None = None,
    max_cases: int = 5,
) -> list[dict[str, Any]]:
    """当规则 count 达到阈值触发 Hook 时，仅提取本轮触发扣分的关联案例（由 source_cust_ids 精确限定并限制上限）。"""
    src_ids = (
        [str(x).strip() for x in json.loads(source_cust_ids or "[]") if str(x).strip()]
        if isinstance(source_cust_ids, str)
        else [str(x).strip() for x in (source_cust_ids or []) if str(x).strip()]
    )
    if max_cases > 0 and len(src_ids) > max(max_cases * 4, 20):
        src_ids = src_ids[-max(max_cases * 4, 20):]
    cases: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    payload_cache: dict[str, dict[str, Any] | None] = {}
    with connect_db(db_path, read_only=True) as con:
        if src_ids:
            placeholders = ", ".join("%s" for _ in src_ids)
            sql = f"""
                SELECT alert_id, customer_id, customer_name, analysis_date, types, details,
                       message_ids, rule_ids, supervisor_verdict, false_positive_reason
                FROM feishu_alert_feedback
                WHERE alert_id IN ({placeholders})
                ORDER BY analysis_date DESC
            """
            params: list[Any] = list(src_ids)
        else:
            fallback_limit = max(1, max_cases * 3) if max_cases > 0 else 15
            sql = """
                SELECT alert_id, customer_id, customer_name, analysis_date, types, details,
                       message_ids, rule_ids, supervisor_verdict, false_positive_reason
                FROM feishu_alert_feedback
                WHERE supervisor_verdict = '误报'
                  AND strpos(COALESCE(rule_ids, ''), %s) > 0
                ORDER BY analysis_date DESC
                LIMIT %s
            """
            params = [rule_id, fallback_limit]
        fb_rows = con.execute(sql, params).fetchall()
        for aid, cid, cname, adate, types_str, det, mids_str, rids_str, verdict, fp_reason in fb_rows:
            if max_cases > 0 and len(cases) >= max_cases:
                break
            if verdict != "误报" and str(aid) not in src_ids:
                continue
            rids = [str(x).strip() for x in (json.loads(rids_str) if rids_str else []) if str(x).strip()]
            if not (rule_id in rids or (not rids and str(aid) in src_ids)):
                continue
            key = (str(cid), str(adate))
            if key in seen_keys:
                continue
            s_row = con.execute(
                """
                SELECT snapshot_json, state_changes_json
                FROM eval_slice_runs
                WHERE id_cust = %s AND analysis_date = %s
                ORDER BY ctid DESC LIMIT 1
                """,
                [str(cid), str(adate)],
            ).fetchone()
            snap_obj = json.loads(s_row[0]) if s_row and s_row[0] else {}
            state_changes_obj = json.loads(s_row[1]) if s_row and s_row[1] else []
            snap_alert = (snap_obj.get("alert") or {}) if isinstance(snap_obj, dict) else {}
            snap_rids = (
                [str(x).strip() for x in (snap_alert.get("rule_ids") or []) if str(x).strip()]
                if isinstance(snap_alert, dict)
                else []
            )
            if not rids and snap_rids and rule_id not in snap_rids:
                continue
            seen_keys.add(key)
            c_row = con.execute(
                "SELECT messages_json FROM chat_messages_store WHERE id_cust = %s AND analysis_date = %s",
                [str(cid), str(adate)],
            ).fetchone()
            day_msgs = json.loads(c_row[0]) if c_row and c_row[0] else []

            state_before_obj, priors = (
                _reconstruct_state_and_priors(con, str(cid), str(adate))
                if s_row
                else (None, [])
            )
            sb_str = json.dumps(state_before_obj, ensure_ascii=False) if state_before_obj else None
            priors_str = json.dumps(priors, ensure_ascii=False)

            fb_types = [str(x).strip() for x in (json.loads(types_str) if types_str else []) if str(x).strip()]
            snap_types = (
                [str(x).strip() for x in (snap_alert.get("types") or []) if str(x).strip()]
                if isinstance(snap_alert, dict)
                else []
            )
            pred_types = snap_types or fb_types or ([str(alert_type)] if alert_type else [])
            primary_pred_type = pred_types[0] if pred_types else str(alert_type or "")
            is_multi_label = len(fb_types) > 1 or len(snap_types) > 1
            snap_mids = (
                [str(x).strip() for x in (snap_alert.get("message_ids") or []) if str(x).strip()]
                if isinstance(snap_alert, dict)
                else []
            )
            snap_summary = str(snap_obj.get("summary") or "") if isinstance(snap_obj, dict) else ""
            cid_str = str(cid)
            if cid_str not in payload_cache:
                payload_cache[cid_str] = _load_customer_payload_with_con(con, cid_str)
            payload = payload_cache[cid_str]
            ev_ids = set(json.loads(mids_str or "[]") or snap_mids)
            all_cand_msgs = (
                [m for d, ms in sorted(payload["days"].items()) if d <= str(adate) for m in ms]
                if payload and isinstance(payload.get("days"), dict)
                else day_msgs
            )
            cited_msgs = [m for m in all_cand_msgs if isinstance(m, dict) and m.get("message_id") in ev_ids]
            rolling_in = None
            if payload and str(adate) in payload.get("days", {}) and state_before_obj:
                rolling_in = build_rolling_input(
                    str(adate), payload, priors[-1] if priors else None, state_before_obj, multi_label=is_multi_label
                )
            cases.append(
                {
                    "alert_id": str(aid),
                    "cid": str(cid),
                    "cname": str(cname or ""),
                    "day": str(adate),
                    "predicted_type": primary_pred_type,
                    "predicted_types": pred_types,
                    "supervisor_corrected_types": fb_types if fb_types and fb_types != snap_types else [],
                    "supervisor_verdict": str(verdict or ""),
                    "false_positive_reason": str(fp_reason or "").strip(),
                    "predicted_details": str(det or (snap_alert.get("details") if isinstance(snap_alert, dict) else "") or ""),
                    "multi_label": is_multi_label,
                    "day_summary": snap_summary,
                    "cited_messages": cited_msgs,
                    "day_full_chat_messages": day_msgs,
                    "state_before": sb_str,
                    "prior_snapshots": priors_str,
                    "initial_snapshot_output": {"snapshot": snap_obj, "state_changes": state_changes_obj},
                    "queried_alert_types": list(ALERT_TYPE_ORDER) if pred_types else [],
                    "recalled_evidence_ids": sorted(ev_ids),
                    "initial_student_rolling_input": rolling_in,
                }
            )
    return cases


def load_random_verification_slices(
    exclude_keys: set[tuple[str, str]],
    limit: int = 3,
    seed: int = 42,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """从单一数据库的线上切片记录中随机抽取未被设置为误报的回归验证样本。"""
    if limit <= 0:
        return []
    candidates = []
    seen: set[tuple[str, str]] = set()
    with connect_db(db_path, read_only=True) as con:
        rows = con.execute(
            """
            SELECT s.id_cust, s.analysis_date, s.snapshot_json
            FROM eval_slice_runs s
            LEFT JOIN feishu_alert_feedback f
              ON f.customer_id = s.id_cust AND f.analysis_date = s.analysis_date
            WHERE COALESCE(f.supervisor_verdict, '') != '误报'
              AND COALESCE(f.applied_score_delta, 0) >= 0
            ORDER BY s.analysis_date DESC, s.id_cust DESC
            LIMIT 200
            """
        ).fetchall()
        filtered_rows: list[tuple[str, str, Any]] = []
        for r in rows:
            key = (str(r[0]), str(r[1]))
            if key in exclude_keys or key in seen:
                continue
            seen.add(key)
            filtered_rows.append((key[0], key[1], r[2] if len(r) > 2 else None))
        if not filtered_rows:
            return []
        sampled_rows = random.Random(seed).sample(filtered_rows, min(limit, len(filtered_rows)))
        for cid, adate, snap_raw in sampled_rows:
            snap_obj = json.loads(snap_raw) if snap_raw else {}
            snap_alert = (snap_obj.get("alert") or {}) if isinstance(snap_obj, dict) else {}
            raw_types = snap_alert.get("types") if isinstance(snap_alert, dict) else None
            baseline_types = (
                [str(x).strip() for x in raw_types if str(x).strip()]
                if isinstance(raw_types, list) and raw_types
                else []
            )
            baseline_pred = baseline_types[0] if baseline_types else None
            baseline_details = str(snap_alert.get("details") or "") if isinstance(snap_alert, dict) else ""
            state_before_obj, priors = _reconstruct_state_and_priors(con, cid, adate)
            candidates.append(
                {
                    "cid": cid,
                    "day": adate,
                    "baseline_pred": baseline_pred,
                    "baseline_types": baseline_types,
                    "baseline_details": baseline_details,
                    "state_before": json.dumps(state_before_obj, ensure_ascii=False),
                    "prior_snapshots": json.dumps(priors, ensure_ascii=False),
                    "multi_label": len(baseline_types) > 1,
                }
            )
    return candidates

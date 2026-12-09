"""飞书风险预警机器人（配置驱动解耦版）：
通过独立配置文件 `feishu_card_config.yaml` 将「主系统 (agent/) 内部契约」与「飞书推送字段、卡片排版、回送字段名及按钮选项」彻底解耦。
支持热读取 `feishu_card_config.yaml`：修改 YAML 中的字段映射、抬头、按钮文字或回送字段名无需修改任何 Python 代码，亦无需重启长连接进程。
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
from datetime import date, datetime, timedelta
import json
import os
from pathlib import Path
import threading
import time
from typing import Any
from zoneinfo import ZoneInfo

import lark_oapi as lark
import yaml
from lark_oapi.api.bitable.v1 import (
    AppTableField,
    AppTableFieldProperty,
    AppTableFieldPropertyOption,
    AppTableRecord,
    Condition,
    CreateAppTableFieldRequest,
    CreateAppTableRecordRequest,
    DeleteAppTableRecordRequest,
    FilterInfo,
    ListAppTableFieldRequest,
    SearchAppTableRecordRequest,
    SearchAppTableRecordRequestBody,
    UpdateAppTableFieldRequest,
    UpdateAppTableRecordRequest,
)
from lark_oapi.api.im.v1 import (
    CreateMessageRequest,
    CreateMessageRequestBody,
    ListChatRequest,
)
from lark_oapi.event.callback.model.p2_card_action_trigger import (
    CallBackCard,
    CallBackToast,
    P2CardActionTrigger,
    P2CardActionTriggerResponse,
)

from db_adapter import DEFAULT_DB_PATH, DEFAULT_YAML_PATH, connect_db, init_production_db
from agent.contracts import DEFAULT_ALERT_OWNER_BY_TYPE
from rule_patrol.patrol_engine import DEFAULT_CONFIG_PATH, load_patrol_config, trigger_rule_rework_hook

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_CARD_CONFIG_PATH = Path(os.environ.get("FEISHU_CARD_CONFIG_PATH", PROJECT_DIR / "feishu_card_config.yaml"))
SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")

ROLE_CN_MAP: dict[str, str] = {
    "advisor": "售后主导师",
    "writer": "文案导师",
    "planner": "规划师",
    "sales": "销售顾问",
    "student": "学生",
    "parent": "家长",
}

_CLIENT_LOCK = threading.Lock()
_CLIENT_CACHE: dict[tuple[str, str], lark.Client] = {}
_BITABLE_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="feishu-bitable")
_SCHEMA_LOCK = threading.Lock()
_BITABLE_WRITE_LOCK = threading.RLock()
_SCHEDULER_LOCK = threading.Lock()
_SCHEDULER_STARTED = False
_SCHEDULER_STOP_EVENT = threading.Event()
_PUSH_RETRY_LOCK = threading.Lock()
_PUSH_RETRY_COUNTS: dict[str, int] = {}
_MAX_SCHEDULED_PUSH_RETRIES = 3


@contextlib.contextmanager
def _db_tx(con: Any):
    tx_fn = getattr(con, "transaction", None)
    if callable(tx_fn):
        with tx_fn():
            yield
    else:
        yield


def _for_update(con: Any) -> str:
    return " FOR UPDATE" if getattr(con, "is_postgres", False) else ""


def _get_feishu_client() -> lark.Client:
    app_id, app_secret = load_feishu_credentials()
    cache_key = (app_id, app_secret)
    with _CLIENT_LOCK:
        client = _CLIENT_CACHE.get(cache_key)
        if client is None:
            client = lark.Client.builder().app_id(app_id).app_secret(app_secret).build()
            _CLIENT_CACHE[cache_key] = client
        return client


def load_card_config(config_path: Path | str = DEFAULT_CARD_CONFIG_PATH) -> dict[str, Any]:
    """实时加载飞书卡片与字段映射配置文件（热加载，无需重启进程）。"""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"未找到飞书卡片配置文件: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("feishu_card_config.yaml 顶层必须是字典")
    return raw


def load_feishu_credentials() -> tuple[str, str]:
    """从环境变量、.env.local 或 .env 加载 FEISHU_APP_ID 与 FEISHU_APP_SECRET。"""
    for env_file in (
        PROJECT_DIR / ".env.local",
        PROJECT_DIR / ".env",
        PROJECT_DIR.parent.parent / ".env.local",
        PROJECT_DIR.parent.parent / ".env",
    ):
        if env_file.exists():
            for raw_line in env_file.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip("'\""))

    app_id = os.environ.get("FEISHU_APP_ID", "").strip()
    app_secret = os.environ.get("FEISHU_APP_SECRET", "").strip()
    if not app_id or not app_secret:
        raise RuntimeError("未配置 FEISHU_APP_ID 或 FEISHU_APP_SECRET")
    return app_id, app_secret


def init_feishu_table(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """初始化单一生产数据库中的飞书预警反馈表及规则账本表。"""
    init_production_db(db_path)


def _format_field_value(raw_val: Any, fmt: str | None = None, for_card: bool = False) -> str:
    """按配置格式化单个字段显示值。"""
    if raw_val is None:
        return ""
    if fmt == "role_cn":
        s = str(raw_val).strip()
        return ROLE_CN_MAP.get(s, s)
    if fmt == "feishu_at":
        s = str(raw_val).strip()
        if not s or not for_card or s.startswith("<at "):
            return s
        if s.startswith(("ou_", "on_")):
            return f"<at id={s}></at>"
        if "@" in s:
            return f"<at email={s}></at>"
        return s
    if isinstance(raw_val, list):
        return " / ".join(str(x) for x in raw_val if x)
    return str(raw_val)


def _get_fp_reason_config(
    config_path: Path | str = DEFAULT_CARD_CONFIG_PATH,
) -> tuple[str, str, list[str], str]:
    """读取误报快捷原因字段名、显示标题、候选项及对应的评估按钮名称。"""
    cfg = load_card_config(config_path)
    cb_cfg = cfg.get("callback") or {}
    d_cfg = cfg.get("dedup") or {}
    fp_field_name = str(cb_cfg.get("false_positive_reason_field_name") or "false_positive_reason").strip()
    fp_label = str(cb_cfg.get("false_positive_reason_label") or "误报原因").strip()
    raw_reasons = cb_cfg.get("false_positive_reasons") or []
    fp_reasons = [str(r).strip() for r in raw_reasons if str(r).strip()]
    fp_verdict = str(d_cfg.get("false_positive_verdict") or "误报").strip()
    return fp_field_name, fp_label, fp_reasons, fp_verdict


def get_deferred_feedback_settings(
    config_path: Path | str = DEFAULT_CARD_CONFIG_PATH,
) -> tuple[str, int, bool]:
    """读取“暂不发起”反馈随访窗口与升级重发开关（支持热加载）。"""
    cfg = load_card_config(config_path)
    d_cfg = cfg.get("dedup") or {}
    if not isinstance(d_cfg, dict):
        return "暂不发起", 7, True
    deferred_verdict = str(d_cfg.get("deferred_verdict") or "暂不发起").strip()
    raw_days = d_cfg.get("deferred_mute_days", 7)
    try:
        mute_days = int(raw_days) if raw_days is not None else 7
    except (TypeError, ValueError):
        mute_days = 7
    allow_re_escalation = bool(d_cfg.get("deferred_allow_re_escalation", True))
    return deferred_verdict, mute_days, allow_re_escalation


def resolve_at_target(
    alert_data: dict[str, Any],
    receive_id: str | None = None,
    config_path: Path | str = DEFAULT_CARD_CONFIG_PATH,
) -> tuple[str, str]:
    """解析卡片 @ 提醒目标：优先使用显式传入的 advisor，未传时兜底使用飞书群 chat_supervisors 主管映射。"""
    explicit_advisor = str(alert_data.get("advisor") or "").strip()
    if explicit_advisor:
        return "advisor", explicit_advisor
    explicit_supervisor = str(alert_data.get("supervisor") or "").strip()
    if explicit_supervisor:
        return "supervisor", explicit_supervisor
    cfg = load_card_config(config_path)
    chat_map = cfg.get("chat_supervisors") or cfg.get("chat_advisors") or {}
    if not isinstance(chat_map, dict):
        return "", ""
    for candidate in (
        receive_id,
        alert_data.get("receive_id"),
        alert_data.get("feishu_receive_id"),
        alert_data.get("chat_id"),
        alert_data.get("group_id"),
    ):
        key = str(candidate or "").strip()
        if key and key in chat_map and chat_map[key]:
            return "supervisor", str(chat_map[key]).strip()
    return "", ""


def resolve_supervisor(
    alert_data: dict[str, Any],
    receive_id: str | None = None,
    config_path: Path | str = DEFAULT_CARD_CONFIG_PATH,
) -> str:
    """返回解析后的 @ 提醒目标标识（优先 advisor，未传则兜底群聊主管）。"""
    _, target = resolve_at_target(alert_data, receive_id=receive_id, config_path=config_path)
    return target


def _enrich_at_target(
    alert_data: dict[str, Any],
    receive_id: str | None = None,
    config_path: Path | str = DEFAULT_CARD_CONFIG_PATH,
) -> tuple[dict[str, Any], str, str]:
    role_key, target = resolve_at_target(alert_data, receive_id=receive_id, config_path=config_path)
    enriched = dict(alert_data)
    if role_key == "advisor" and target:
        enriched["advisor"] = target
        enriched.pop("supervisor", None)
    elif role_key == "supervisor" and target:
        enriched["supervisor"] = target
        if not str(enriched.get("advisor") or "").strip():
            enriched.pop("advisor", None)
    return enriched, role_key, target


def map_internal_to_external_payload(
    internal_alert: dict[str, Any],
    config_path: Path | str = DEFAULT_CARD_CONFIG_PATH,
    receive_id: str | None = None,
) -> dict[str, Any]:
    """根据 feishu_card_config.yaml 将主系统内部字段映射为对外推送的单层扁平字典。"""
    cfg = load_card_config(config_path)
    enriched, _, _ = _enrich_at_target(internal_alert, receive_id=receive_id, config_path=config_path)
    out: dict[str, Any] = {}
    for field_spec in cfg.get("push_fields", []):
        if not isinstance(field_spec, dict):
            continue
        source_key = str(field_spec.get("source_key") or "").strip()
        fallback_source_key = str(field_spec.get("fallback_source_key") or "").strip()
        external_key = str(field_spec.get("external_key") or source_key or field_spec.get("label") or "").strip()
        fallback_external_key = str(field_spec.get("fallback_external_key") or "").strip()
        default_val = field_spec.get("default_value", "")
        fmt = field_spec.get("format")
        raw_val = enriched.get(source_key, default_val) if source_key else default_val
        out_key = external_key
        if (raw_val is None or str(raw_val).strip() == "") and fallback_source_key:
            fb_val = enriched.get(fallback_source_key)
            if fb_val is not None and str(fb_val).strip() != "":
                raw_val = fb_val
                if fallback_external_key:
                    out_key = fallback_external_key
        if source_key == "types":
            raw_val = _parse_json_or_list(raw_val)
        if out_key:
            out[out_key] = _format_field_value(raw_val, fmt, for_card=False) if fmt else raw_val
    return out


def build_alert_card(
    alert_data: dict[str, Any],
    supervisor_verdict: str | None = None,
    evaluated_at: str | None = None,
    config_path: Path | str = DEFAULT_CARD_CONFIG_PATH,
    receive_id: str | None = None,
    card_schema: str = "2.0",
) -> dict[str, Any]:
    """完全基于 feishu_card_config.yaml 动态组装飞书交互卡片（默认输出 Card JSON 2.0，支持 1.0 旧卡回调兼容）。"""
    cfg = load_card_config(config_path)
    header_cfg = cfg.get("card_header") or {}
    cb_cfg = cfg.get("callback") or {}
    use_v2 = str(card_schema or "2.0").strip() == "2.0"

    enriched_data, at_role_key, at_target = _enrich_at_target(alert_data, receive_id=receive_id, config_path=config_path)

    customer_id = str(enriched_data.get("customer_id") or "")
    analysis_date = str(enriched_data.get("analysis_date") or "")
    alert_id = str(enriched_data.get("alert_id") or f"{customer_id}_{analysis_date}")

    lines: list[str] = []
    for field_spec in cfg.get("push_fields", []):
        if not isinstance(field_spec, dict):
            continue
        if not bool(field_spec.get("show_in_card", True)):
            continue
        label = str(field_spec.get("label") or "").strip()
        fallback_label = str(field_spec.get("fallback_label") or "").strip()
        source_key = str(field_spec.get("source_key") or "").strip()
        fallback_source_key = str(field_spec.get("fallback_source_key") or "").strip()
        external_key = str(field_spec.get("external_key") or "").strip()
        fallback_external_key = str(field_spec.get("fallback_external_key") or "").strip()
        default_val = field_spec.get("default_value", "")
        fmt = field_spec.get("format")

        display_label = label
        if source_key and source_key in enriched_data:
            raw_val = enriched_data.get(source_key)
        elif external_key and external_key in enriched_data:
            raw_val = enriched_data.get(external_key)
        else:
            raw_val = default_val
        if (raw_val is None or str(raw_val).strip() == "") and (fallback_source_key or fallback_external_key):
            if fallback_source_key and fallback_source_key in enriched_data and str(enriched_data.get(fallback_source_key) or "").strip():
                raw_val = enriched_data.get(fallback_source_key)
                if fallback_label:
                    display_label = fallback_label
            elif fallback_external_key and fallback_external_key in enriched_data and str(enriched_data.get(fallback_external_key) or "").strip():
                raw_val = enriched_data.get(fallback_external_key)
                if fallback_label:
                    display_label = fallback_label
            elif fallback_label:
                display_label = fallback_label
        if source_key == "types":
            raw_val = _parse_json_or_list(raw_val)
        val_str = _format_field_value(raw_val, fmt, for_card=True)
        if isinstance(val_str, str) and "\\n" in val_str:
            val_str = val_str.replace("\\n", "\n")
        sep = "\n" if "\n" in val_str else ""
        lines.append(f"**{display_label}**：{sep}{val_str}")

    body_content = "\n".join(lines)
    if use_v2:
        elements: list[dict[str, Any]] = [
            {"tag": "markdown", "content": body_content},
            {"tag": "hr"},
        ]
    else:
        elements = [
            {
                "tag": "div",
                "text": {
                    "tag": "lark_md",
                    "content": body_content,
                },
            },
            {"tag": "hr"},
        ]

    raw_rids = alert_data.get("rule_ids")
    if isinstance(raw_rids, str):
        try:
            rule_ids_list = [str(x) for x in json.loads(raw_rids) if x]
        except json.JSONDecodeError:
            rule_ids_list = []
    elif isinstance(raw_rids, list):
        rule_ids_list = [str(x) for x in raw_rids if x]
    else:
        rule_ids_list = []

    verdict_field_name = str(cb_cfg.get("verdict_field_name") or "supervisor_verdict").strip()
    type_field_name = str(cb_cfg.get("type_field_name") or "alert_type").strip()
    type_label = str(cb_cfg.get("type_label") or "调整预警类型（可选）").strip()
    verdict_label = str(cb_cfg.get("label") or "意见").strip()
    time_label = str(cb_cfg.get("time_label") or "评估时间").strip()
    fp_reason_field_name, fp_reason_label, fp_reasons, fp_verdict_name = _get_fp_reason_config(config_path)
    options_cfg = cb_cfg.get("options") or []
    raw_type_opts = cb_cfg.get("type_options") or list(DEFAULT_ALERT_OWNER_BY_TYPE.keys())
    type_options: list[str] = [str(t).strip() for t in raw_type_opts if str(t).strip()]
    current_types = _parse_json_or_list(enriched_data.get("types") or enriched_data.get("type"))
    original_types = _parse_json_or_list(enriched_data.get("original_types")) or current_types
    has_types_in_push = any(
        isinstance(fs, dict)
        and str(fs.get("source_key") or "").strip() == "types"
        and bool(fs.get("show_in_card", True))
        for fs in (cfg.get("push_fields") or [])
    )
    for ct in current_types:
        if ct and ct not in type_options:
            type_options.insert(0, ct)
    header_template = str(header_cfg.get("pending_color") or "red")

    if supervisor_verdict:
        show_rids = bool(cb_cfg.get("show_rule_ids_after_eval", True))
        types_changed = bool(current_types and original_types and current_types != original_types)
        raw_applied = enriched_data.get("applied_score_delta")
        was_penalized = (
            int(raw_applied) < 0
            if raw_applied is not None
            else (_verdict_count_delta(supervisor_verdict, config_path) != 0)
        )
        if types_changed:
            rids_label = "原关联规则（已扣分）" if was_penalized else "原关联规则（未计分）"
        else:
            rids_label = "关联规则标签"
        rids_str = f"\n**{rids_label}**：`{', '.join(rule_ids_list)}`" if (show_rids and rule_ids_list) else ""
        if has_types_in_push or not current_types:
            types_str = ""
        elif types_changed:
            types_str = f"**预警类型**：{' / '.join(current_types)}（原：{' / '.join(original_types)}）\n"
        else:
            types_str = f"**预警类型**：{' / '.join(current_types)}\n"
        eval_day_str = _format_eval_day(evaluated_at)
        fp_reason_val = str(enriched_data.get("false_positive_reason") or "").strip()
        fp_reason_str = (
            f"\n**{fp_reason_label}**：{fp_reason_val}"
            if (fp_reason_val and supervisor_verdict == fp_verdict_name)
            else ""
        )
        eval_content = (
            f"{types_str}"
            f"**{verdict_label}**：**{supervisor_verdict}**"
            f"{fp_reason_str}"
            f"{rids_str}\n"
            f"**{time_label}**：{eval_day_str}"
        )
        if use_v2:
            elements.append({"tag": "markdown", "content": eval_content})
        else:
            elements.append(
                {
                    "tag": "div",
                    "text": {
                        "tag": "lark_md",
                        "content": eval_content,
                    },
                }
            )
    else:
        base_ctx: dict[str, Any] = {
            "card_schema": "2.0" if use_v2 else "1.0",
            "alert_id": alert_id,
            "customer_id": customer_id,
            "customer_name": str(enriched_data.get("customer_name") or ""),
            "group_id": str(enriched_data.get("group_id") or ""),
            "analysis_date": analysis_date,
            "types": current_types,
            "original_types": original_types,
            "owner": str(enriched_data.get("owner") or "advisor"),
            "details": str(enriched_data.get("details") or "")[:800],
            "rule_ids": rule_ids_list,
        }
        if at_role_key and at_target:
            base_ctx[at_role_key] = at_target
        multi_hint = (
            f"（当前命中多标签：{' / '.join(current_types)}）"
            if len(current_types) > 1
            else ""
        )
        if use_v2:
            form_elements: list[dict[str, Any]] = []
            if type_options:
                select_element: dict[str, Any] = {
                    "tag": "select_static",
                    "element_id": "sel_alert_type",
                    "name": type_field_name,
                    "type": "default",
                    "required": False,
                    "width": "fill",
                    "placeholder": {"tag": "plain_text", "content": "选择或修改预警类型"},
                    "options": [
                        {
                            "text": {"tag": "plain_text", "content": t_opt},
                            "value": t_opt,
                        }
                        for t_opt in type_options
                    ],
                }
                if current_types and current_types[0] in type_options:
                    select_element["initial_option"] = current_types[0]
                form_elements.append(
                    {"tag": "markdown", "content": f"**{type_label}**：{multi_hint}"}
                )
                form_elements.append(select_element)
            if fp_reasons:
                form_elements.append(
                    {
                        "tag": "markdown",
                        "content": f"**{fp_reason_label}**：",
                    }
                )
                form_elements.append(
                    {
                        "tag": "select_static",
                        "element_id": "sel_fp_reason",
                        "name": fp_reason_field_name,
                        "type": "default",
                        "required": False,
                        "width": "fill",
                        "placeholder": {"tag": "plain_text", "content": f"选择{fp_reason_label}（选填）"},
                        "options": [
                            {
                                "text": {"tag": "plain_text", "content": r_opt},
                                "value": r_opt,
                            }
                            for r_opt in fp_reasons
                        ],
                    }
                )
            btn_columns: list[dict[str, Any]] = []
            for idx, opt in enumerate(options_cfg):
                if not isinstance(opt, dict):
                    continue
                btn_text = str(opt.get("text") or opt.get("value") or "").strip()
                btn_val = str(opt.get("value") or btn_text).strip()
                btn_style = str(opt.get("style") or "default").strip()
                if not btn_text:
                    continue
                btn_columns.append(
                    {
                        "tag": "column",
                        "element_id": f"btn_col_{idx}",
                        "width": "weighted",
                        "weight": 1,
                        "vertical_align": "center",
                        "elements": [
                            {
                                "tag": "button",
                                "element_id": f"btn_opt_{idx}",
                                "name": f"btn_opt_{idx}",
                                "text": {"tag": "plain_text", "content": btn_text},
                                "type": btn_style,
                                "width": "fill",
                                "form_action_type": "submit",
                                "behaviors": [
                                    {
                                        "type": "callback",
                                        "value": {**base_ctx, verdict_field_name: btn_val},
                                    }
                                ],
                            }
                        ],
                    }
                )
            if btn_columns:
                form_elements.append({"tag": "markdown", "content": f"**{verdict_label}**："})
                form_elements.append(
                    {
                        "tag": "column_set",
                        "element_id": "btn_col_set",
                        "horizontal_spacing": "small",
                        "columns": btn_columns,
                    }
                )
                elements.append(
                    {
                        "tag": "form",
                        "element_id": "eval_form_el",
                        "name": "eval_form",
                        "direction": "vertical",
                        "elements": form_elements,
                    }
                )
            else:
                elements.extend(form_elements)
        else:
            if type_options:
                select_element = {
                    "tag": "select_static",
                    "placeholder": {"tag": "plain_text", "content": "选择或修改预警类型"},
                    "value": {**base_ctx, "action_type": "change_type"},
                    "options": [
                        {
                            "text": {"tag": "plain_text", "content": t_opt},
                            "value": t_opt,
                        }
                        for t_opt in type_options
                    ],
                }
                if current_types and current_types[0] in type_options:
                    select_element["initial_option"] = current_types[0]
                elements.append(
                    {
                        "tag": "div",
                        "text": {"tag": "lark_md", "content": f"**{type_label}**：{multi_hint}"},
                    }
                )
                elements.append(
                    {
                        "tag": "action",
                        "actions": [select_element],
                    }
                )
            elements.append(
                {
                    "tag": "div",
                    "text": {"tag": "lark_md", "content": f"**{verdict_label}**："},
                }
            )
            buttons: list[dict[str, Any]] = []
            for opt in options_cfg:
                if not isinstance(opt, dict):
                    continue
                btn_text = str(opt.get("text") or opt.get("value") or "").strip()
                btn_val = str(opt.get("value") or btn_text).strip()
                btn_style = str(opt.get("style") or "default").strip()
                if btn_text:
                    buttons.append(
                        {
                            "tag": "button",
                            "text": {"tag": "plain_text", "content": btn_text},
                            "type": btn_style,
                            "value": {**base_ctx, verdict_field_name: btn_val},
                        }
                    )
            if buttons:
                elements.append({"tag": "action", "actions": buttons})

    if use_v2:
        return {
            "schema": "2.0",
            "config": {"update_multi": True},
            "header": {
                "template": header_template,
                "title": {
                    "tag": "plain_text",
                    "content": str(header_cfg.get("title") or "群服务预警"),
                },
            },
            "body": {
                "direction": "vertical",
                "elements": elements,
            },
        }
    return {
        "config": {"wide_screen_mode": True, "update_multi": True},
        "header": {
            "template": header_template,
            "title": {
                "tag": "plain_text",
                "content": str(header_cfg.get("title") or "群服务预警"),
            },
        },
        "elements": elements,
    }


def _verdict_count_delta(
    verdict: str | None,
    config_path: Path | str = DEFAULT_CARD_CONFIG_PATH,
) -> int:
    """根据 feishu_card_config.yaml 判定回调 value 对规则 count 的加减影响（发起预警 +1，暂不发起 0，误报 -1）。"""
    if not verdict:
        return 0
    cfg = load_card_config(config_path)
    options_cfg = (cfg.get("callback") or {}).get("options") or []
    for opt in options_cfg:
        if isinstance(opt, dict) and str(opt.get("value")) == verdict:
            if "delta" in opt and opt["delta"] is not None:
                return int(opt["delta"])
            eff = str(opt.get("effect") or "").strip()
            if eff in {"useful", "helpful"}:
                return 1
            if eff == "harmful":
                return -1
            if eff == "neutral":
                return 0
    if verdict == "发起预警":
        return 1
    if verdict == "误报":
        return -1
    return 0


def _get_patrol_thresholds(patrol_config_path: Path | str = DEFAULT_CONFIG_PATH) -> tuple[int, int]:
    """读取规则 count 的上限（默认 5）与 Hook 触发阈值（默认 -3）。"""
    try:
        pcfg = load_patrol_config(patrol_config_path)
        t_cfg = pcfg.get("thresholds") or {}
        return int(t_cfg.get("max_count", 5)), int(t_cfg.get("trigger_count", -3))
    except Exception:
        return 5, -3


def _revert_verdict_scores(
    con: Any,
    alert_id: str,
    prev_verdict: str | None,
    rids: list[str],
    prev_applied_delta: int | None = None,
    config_path: Path | str = DEFAULT_CARD_CONFIG_PATH,
    max_count: int = 5,
) -> None:
    """回退指定 alert_id 在 playbook_rules_ledger 中对 count 的已累计影响与误报来源关联。"""
    prev_delta = (
        int(prev_applied_delta)
        if prev_applied_delta is not None
        else _verdict_count_delta(prev_verdict, config_path)
    )
    if not rids:
        return
    for rid in sorted(set(rids)):
        if prev_delta != 0:
            con.execute(
                "UPDATE playbook_rules_ledger SET count = LEAST(%s, COALESCE(count, 0) - %s) WHERE rule_id = %s",
                [max_count, prev_delta, rid],
            )
        if prev_delta < 0:
            src_row = con.execute(
                "SELECT source_cust_ids FROM playbook_rules_ledger WHERE rule_id = %s",
                [rid],
            ).fetchone()
            if src_row and src_row[0]:
                try:
                    src_list = [x for x in json.loads(src_row[0]) if x != alert_id]
                    con.execute(
                        "UPDATE playbook_rules_ledger SET source_cust_ids = %s WHERE rule_id = %s",
                        [json.dumps(src_list, ensure_ascii=False), rid],
                    )
                except Exception:
                    pass


_BITABLE_SCHEMA_READY: set[tuple[str, str, str, str, str]] = set()


def _parse_json_or_list(raw: Any) -> list[str]:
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


def _get_bitable_target(config_path: Path | str = DEFAULT_CARD_CONFIG_PATH) -> tuple[bool, str, str, str]:
    cfg = load_card_config(config_path)
    b_cfg = cfg.get("bitable") or {}
    env_enabled = os.environ.get("FEISHU_BITABLE_ENABLED")
    if env_enabled is not None and env_enabled.strip() != "":
        enabled = env_enabled.strip().lower() in {"1", "true", "yes", "on"}
    else:
        enabled = bool(b_cfg.get("enabled", True))
    app_token = str(os.environ.get("FEISHU_BITABLE_APP_TOKEN") or b_cfg.get("app_token") or "").strip()
    table_id = str(os.environ.get("FEISHU_BITABLE_TABLE_ID") or b_cfg.get("table_id") or "").strip()
    pending_verdict = str(b_cfg.get("pending_verdict") or "待审批").strip()
    return enabled and bool(app_token and table_id), app_token, table_id, pending_verdict


def ensure_bitable_schema(
    client: lark.Client,
    app_token: str,
    table_id: str,
    config_path: Path | str = DEFAULT_CARD_CONFIG_PATH,
) -> None:
    """确保多维表格具备完整的标准表头列（幂等检查与自动创建）。"""
    cfg = load_card_config(config_path)
    cb_cfg = cfg.get("callback") or {}
    verdict_label = str(cb_cfg.get("label") or "意见").strip()
    time_label = str(cb_cfg.get("time_label") or "评估时间").strip()
    _, fp_reason_label, _, _ = _get_fp_reason_config(config_path)
    cache_key = (app_token, table_id, verdict_label, time_label, fp_reason_label)
    if cache_key in _BITABLE_SCHEMA_READY:
        return
    with _SCHEMA_LOCK:
        if cache_key in _BITABLE_SCHEMA_READY:
            return
        if _ensure_bitable_schema_locked(client, app_token, table_id, config_path=config_path):
            _BITABLE_SCHEMA_READY.add(cache_key)


def _ensure_bitable_schema_locked(
    client: lark.Client,
    app_token: str,
    table_id: str,
    config_path: Path | str = DEFAULT_CARD_CONFIG_PATH,
) -> bool:
    assert client.bitable is not None
    resp = client.bitable.v1.app_table_field.list(
        ListAppTableFieldRequest.builder().app_token(app_token).table_id(table_id).build()
    )
    if not resp.success() or not resp.data:
        return False
    items = resp.data.items or []
    existing_names = {str(f.field_name): str(f.field_id) for f in items if f.field_name}
    if items and "预警ID" not in existing_names:
        primary_fid = str(items[0].field_id)
        client.bitable.v1.app_table_field.update(
            UpdateAppTableFieldRequest.builder()
            .app_token(app_token)
            .table_id(table_id)
            .field_id(primary_fid)
            .request_body(AppTableField.builder().field_name("预警ID").type(1).build())
            .build()
        )
        existing_names["预警ID"] = primary_fid

    cfg = load_card_config(config_path)
    cb_cfg = cfg.get("callback") or {}
    verdict_label = str(cb_cfg.get("label") or "意见").strip()
    time_label = str(cb_cfg.get("time_label") or "评估时间").strip()
    _, fp_reason_label, fp_reasons, _ = _get_fp_reason_config(config_path)

    desired_cols: list[tuple[str, int]] = [
        ("客户名称", 1),
        ("客户id", 1),
        ("群id", 1),
        ("分析日期", 1),
        ("风险类型", 3),
        ("责任人", 3),
        ("售后", 1),
        ("主管", 1),
        ("预警细节", 1),
        (verdict_label, 3),
        (fp_reason_label, 3),
        (time_label, 1),
        ("关联规则标签", 1),
    ]
    for col_name, col_type in desired_cols:
        if col_name not in existing_names:
            field_builder = AppTableField.builder().field_name(col_name).type(col_type)
            if col_name == fp_reason_label and fp_reasons:
                field_builder = field_builder.property(
                    AppTableFieldProperty.builder()
                    .options([AppTableFieldPropertyOption.builder().name(opt).build() for opt in fp_reasons])
                    .build()
                )
            client.bitable.v1.app_table_field.create(
                CreateAppTableFieldRequest.builder()
                .app_token(app_token)
                .table_id(table_id)
                .request_body(field_builder.build())
                .build()
            )
    return True


def _build_bitable_fields(
    record_data: dict[str, Any],
    pending_verdict: str = "待审批",
    config_path: Path | str = DEFAULT_CARD_CONFIG_PATH,
) -> dict[str, Any]:
    cfg = load_card_config(config_path)
    cb_cfg = cfg.get("callback") or {}
    verdict_label = str(cb_cfg.get("label") or "意见").strip()
    time_label = str(cb_cfg.get("time_label") or "评估时间").strip()
    _, fp_reason_label, _, fp_verdict_name = _get_fp_reason_config(config_path)

    cid = str(record_data.get("customer_id") or "")
    adate = str(record_data.get("analysis_date") or "")
    alert_id = str(record_data.get("alert_id") or f"{cid}_{adate}")
    types_list = _parse_json_or_list(record_data.get("types") or record_data.get("type"))
    rids_list = _parse_json_or_list(record_data.get("rule_ids"))
    owner_raw = str(record_data.get("owner") or "advisor").strip()
    verdict_val = str(record_data.get("supervisor_verdict") or "").strip() or pending_verdict
    raw_fp_reason = str(record_data.get("false_positive_reason") or "").strip()
    fp_reason_val = raw_fp_reason if (raw_fp_reason and verdict_val == fp_verdict_name) else None
    at_role_key, at_target = resolve_at_target(record_data, config_path=config_path)
    advisor_val = at_target if at_role_key == "advisor" else ""
    sup_val = at_target if at_role_key == "supervisor" else ""

    return {
        "预警ID": alert_id,
        "客户名称": str(record_data.get("customer_name") or ""),
        "客户id": cid,
        "群id": str(record_data.get("group_id") or ""),
        "分析日期": adate,
        "风险类型": " / ".join(types_list),
        "责任人": ROLE_CN_MAP.get(owner_raw, owner_raw),
        "售后": advisor_val,
        "主管": sup_val,
        "预警细节": str(record_data.get("details") or ""),
        verdict_label: verdict_val,
        fp_reason_label: fp_reason_val,
        time_label: str(record_data.get("evaluated_at") or ""),
        "关联规则标签": " / ".join(rids_list),
    }


def _find_bitable_record_ids(
    client: lark.Client,
    app_token: str,
    table_id: str,
    alert_id: str,
) -> list[str]:
    assert client.bitable is not None
    filter_info = (
        FilterInfo.builder()
        .conjunction("and")
        .conditions([Condition.builder().field_name("预警ID").operator("is").value([alert_id]).build()])
        .build()
    )
    body = SearchAppTableRecordRequestBody.builder().filter(filter_info).build()
    req = (
        SearchAppTableRecordRequest.builder()
        .app_token(app_token)
        .table_id(table_id)
        .request_body(body)
        .build()
    )
    resp = client.bitable.v1.app_table_record.search(req)
    if not resp.success() or not resp.data or not resp.data.items:
        return []
    return [str(r.record_id) for r in resp.data.items if getattr(r, "record_id", None)]


def sync_alert_to_bitable(
    record_data: dict[str, Any],
    config_path: Path | str = DEFAULT_CARD_CONFIG_PATH,
) -> str | None:
    """将单条预警或更新后的审批结果幂等同步至飞书多维表格（存在则原位更新，不存在则新增）。"""
    try:
        enabled, app_token, table_id, pending_verdict = _get_bitable_target(config_path)
        if not enabled:
            return None
        client = _get_feishu_client()
        assert client.bitable is not None
        ensure_bitable_schema(client, app_token, table_id, config_path=config_path)
        fields = _build_bitable_fields(record_data, pending_verdict=pending_verdict, config_path=config_path)
        alert_id = str(fields["预警ID"])
        with _BITABLE_WRITE_LOCK:
            existing_ids = _find_bitable_record_ids(client, app_token, table_id, alert_id)
            if existing_ids:
                rec_id = existing_ids[0]
                resp = client.bitable.v1.app_table_record.update(
                    UpdateAppTableRecordRequest.builder()
                    .app_token(app_token)
                    .table_id(table_id)
                    .record_id(rec_id)
                    .request_body(AppTableRecord.builder().fields(fields).build())
                    .build()
                )
                if not resp.success():
                    print(f"[Feishu Bitable] 更新记录失败: alert_id={alert_id}, code={resp.code}, msg={resp.msg}", flush=True)
                    return None
                return rec_id
            resp = client.bitable.v1.app_table_record.create(
                CreateAppTableRecordRequest.builder()
                .app_token(app_token)
                .table_id(table_id)
                .request_body(AppTableRecord.builder().fields(fields).build())
                .build()
            )
            if resp.success() and resp.data and resp.data.record:
                return str(resp.data.record.record_id)
            if not resp.success():
                print(f"[Feishu Bitable] 新增记录失败: alert_id={alert_id}, code={resp.code}, msg={resp.msg}", flush=True)
    except Exception as exc:
        print(f"[Feishu Bitable] 同步多维表格异常 (已忽略): {exc}", flush=True)
    return None


def sync_alert_to_bitable_async(
    record_data: dict[str, Any],
    config_path: Path | str = DEFAULT_CARD_CONFIG_PATH,
) -> None:
    enabled, _, _, _ = _get_bitable_target(config_path)
    if not enabled:
        return
    snapshot = dict(record_data)
    try:
        _BITABLE_EXECUTOR.submit(sync_alert_to_bitable, snapshot, config_path)
    except Exception as exc:
        print(f"[Feishu Bitable] 提交异步同步任务失败: {exc}", flush=True)


def delete_alert_from_bitable(
    alert_id: str,
    config_path: Path | str = DEFAULT_CARD_CONFIG_PATH,
) -> int:
    """当同客户同日重跑变为无预警时，同步移除多维表格中的旧预警记录。"""
    try:
        enabled, app_token, table_id, _ = _get_bitable_target(config_path)
        if not enabled or not alert_id:
            return 0
        client = _get_feishu_client()
        assert client.bitable is not None
        with _BITABLE_WRITE_LOCK:
            rec_ids = _find_bitable_record_ids(client, app_token, table_id, alert_id)
            deleted = 0
            for rid in rec_ids:
                resp = client.bitable.v1.app_table_record.delete(
                    DeleteAppTableRecordRequest.builder()
                    .app_token(app_token)
                    .table_id(table_id)
                    .record_id(rid)
                    .build()
                )
                if resp.success():
                    deleted += 1
            return deleted
    except Exception as exc:
        print(f"[Feishu Bitable] 删除多维表格记录异常 (已忽略): {exc}", flush=True)
        return 0


def sync_all_db_alerts_to_bitable(
    db_path: Path | str | None = None,
    config_path: Path | str = DEFAULT_CARD_CONFIG_PATH,
) -> list[str]:
    """将数据库 feishu_alert_feedback 表中的所有预警记录全量幂等同步至飞书多维表格。"""
    init_production_db(db_path)
    cols = [
        "alert_id", "customer_id", "customer_name", "group_id", "evaluated_at",
        "analysis_date", "types", "original_types", "owner", "message_ids",
        "rule_ids", "supervisor_verdict", "applied_score_delta", "details",
        "advisor", "supervisor", "receive_id", "false_positive_reason",
    ]
    with connect_db(db_path, read_only=True) as con:
        rows = con.execute(
            """
            SELECT alert_id, customer_id, customer_name, group_id, evaluated_at,
                   analysis_date, types, original_types, owner, message_ids,
                   rule_ids, supervisor_verdict, applied_score_delta, details,
                   advisor, supervisor, receive_id, false_positive_reason
            FROM feishu_alert_feedback
            ORDER BY analysis_date ASC, alert_id ASC
            """
        ).fetchall()
    synced_ids: list[str] = []
    for r in rows:
        rec = dict(zip(cols, r))
        rid = sync_alert_to_bitable(rec, config_path=config_path)
        if rid:
            synced_ids.append(rid)
    return synced_ids


def clear_alert_feedback(
    alert_id: str,
    db_path: Path | str | None = None,
    config_path: Path | str = DEFAULT_CARD_CONFIG_PATH,
    patrol_config_path: Path | str = DEFAULT_CONFIG_PATH,
) -> None:
    """当同客户同日重跑变为无预警时，回退该日已评估计分并清除旧预警记录。"""
    init_production_db(db_path)
    max_count, _ = _get_patrol_thresholds(patrol_config_path)
    with connect_db(db_path) as con:
        with _db_tx(con):
            prev_row = con.execute(
                f"SELECT supervisor_verdict, rule_ids, applied_score_delta FROM feishu_alert_feedback WHERE alert_id = %s{_for_update(con)}",
                [alert_id],
            ).fetchone()
            if not prev_row:
                return
            try:
                old_rids = [str(x).strip() for x in (json.loads(prev_row[1]) if prev_row[1] else []) if str(x).strip()]
            except Exception:
                old_rids = []
            _revert_verdict_scores(
                con,
                alert_id,
                prev_row[0],
                old_rids,
                prev_applied_delta=prev_row[2],
                config_path=config_path,
                max_count=max_count,
            )
            con.execute("DELETE FROM feishu_alert_feedback WHERE alert_id = %s", [alert_id])
    delete_alert_from_bitable(alert_id, config_path=config_path)


def save_alert_to_db(
    alert_data: dict[str, Any],
    feishu_message_id: str = "",
    db_path: Path | str | None = None,
    config_path: Path | str = DEFAULT_CARD_CONFIG_PATH,
    patrol_config_path: Path | str = DEFAULT_CONFIG_PATH,
    sync_bitable: bool = True,
    raise_on_db_error: bool = False,
) -> str:
    """将待评估的扁平预警记录存入 feishu_alert_feedback 表，并可选同步至多维表格。"""
    customer_id = str(alert_data.get("customer_id") or "")
    analysis_date = str(alert_data.get("analysis_date") or "")
    alert_id = str(alert_data.get("alert_id") or f"{customer_id}_{analysis_date}")
    types_val = alert_data.get("types") or ([alert_data["type"]] if alert_data.get("type") else [])
    msg_ids_val = alert_data.get("message_ids") or []
    rule_ids_val = alert_data.get("rule_ids") or []
    eff_verdict = alert_data.get("supervisor_verdict")
    eff_eval_at = alert_data.get("evaluated_at")
    eff_applied_delta: int | None = None
    eff_fp_reason: str | None = str(alert_data.get("false_positive_reason") or "").strip() or None
    types_json = json.dumps(types_val, ensure_ascii=False) if not isinstance(types_val, str) else types_val
    eff_orig_types: str | None = types_json
    advisor_val = str(alert_data.get("advisor") or "").strip() or None
    supervisor_val = str(alert_data.get("supervisor") or "").strip() or None
    receive_id_val = str(alert_data.get("receive_id") or alert_data.get("feishu_receive_id") or "").strip() or None
    receive_id_type_val = (
        str(alert_data.get("receive_id_type") or alert_data.get("feishu_receive_id_type") or "").strip() or None
    )
    scheduled_push_at_val = str(alert_data.get("scheduled_push_at") or "").strip() or None
    re_escalated_val = bool(alert_data.get("re_escalated", False))

    try:
        init_production_db(db_path)
        max_count, _ = _get_patrol_thresholds(patrol_config_path)
        with connect_db(db_path) as con:
            with _db_tx(con):
                existing = con.execute(
                    f"SELECT supervisor_verdict, evaluated_at, rule_ids, applied_score_delta, original_types, types, false_positive_reason FROM feishu_alert_feedback WHERE alert_id = %s{_for_update(con)}",
                    [alert_id],
                ).fetchone()

                if existing and existing[0] and eff_verdict is None:
                    try:
                        old_rids = [str(x).strip() for x in (json.loads(existing[2]) if existing[2] else []) if str(x).strip()]
                    except Exception:
                        old_rids = []
                    new_rids = _parse_json_or_list(rule_ids_val)
                    if set(old_rids) == set(new_rids):
                        eff_verdict = existing[0]
                        eff_eval_at = existing[1]
                        eff_applied_delta = existing[3]
                        if existing[4]:
                            eff_orig_types = existing[4]
                        if existing[5]:
                            types_json = existing[5]
                        if existing[6]:
                            eff_fp_reason = str(existing[6]).strip() or None
                    else:
                        _revert_verdict_scores(
                            con,
                            alert_id,
                            str(existing[0]),
                            old_rids,
                            prev_applied_delta=existing[3],
                            config_path=config_path,
                            max_count=max_count,
                        )

                con.execute(
                    """
                    INSERT INTO feishu_alert_feedback (
                        alert_id, customer_id, customer_name, group_id,
                        evaluated_at, analysis_date, types, original_types, owner,
                        message_ids, rule_ids, supervisor_verdict, applied_score_delta,
                        details, feishu_message_id, advisor, supervisor, receive_id,
                        receive_id_type, false_positive_reason, scheduled_push_at, re_escalated
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
                    )
                    ON CONFLICT (alert_id) DO UPDATE SET
                        customer_id = EXCLUDED.customer_id,
                        customer_name = EXCLUDED.customer_name,
                        group_id = EXCLUDED.group_id,
                        evaluated_at = EXCLUDED.evaluated_at,
                        analysis_date = EXCLUDED.analysis_date,
                        types = EXCLUDED.types,
                        original_types = COALESCE(EXCLUDED.original_types, feishu_alert_feedback.original_types),
                        owner = EXCLUDED.owner,
                        message_ids = EXCLUDED.message_ids,
                        rule_ids = EXCLUDED.rule_ids,
                        supervisor_verdict = EXCLUDED.supervisor_verdict,
                        applied_score_delta = EXCLUDED.applied_score_delta,
                        details = EXCLUDED.details,
                        feishu_message_id = COALESCE(
                            NULLIF(EXCLUDED.feishu_message_id, ''),
                            feishu_alert_feedback.feishu_message_id
                        ),
                        advisor = COALESCE(
                            NULLIF(EXCLUDED.advisor, ''),
                            feishu_alert_feedback.advisor
                        ),
                        supervisor = COALESCE(
                            NULLIF(EXCLUDED.supervisor, ''),
                            feishu_alert_feedback.supervisor
                        ),
                        receive_id = COALESCE(
                            NULLIF(EXCLUDED.receive_id, ''),
                            feishu_alert_feedback.receive_id
                        ),
                        receive_id_type = COALESCE(
                            NULLIF(EXCLUDED.receive_id_type, ''),
                            feishu_alert_feedback.receive_id_type
                        ),
                        false_positive_reason = EXCLUDED.false_positive_reason,
                        scheduled_push_at = CASE
                            WHEN COALESCE(NULLIF(feishu_alert_feedback.feishu_message_id, ''), '') <> ''
                              OR feishu_alert_feedback.supervisor_verdict IS NOT NULL
                            THEN NULL
                            ELSE EXCLUDED.scheduled_push_at
                        END,
                        re_escalated = EXCLUDED.re_escalated
                    """,
                    [
                        alert_id,
                        customer_id,
                        str(alert_data.get("customer_name") or ""),
                        str(alert_data.get("group_id") or ""),
                        eff_eval_at,
                        analysis_date,
                        types_json,
                        eff_orig_types,
                        str(alert_data.get("owner") or "advisor"),
                        json.dumps(msg_ids_val, ensure_ascii=False) if not isinstance(msg_ids_val, str) else msg_ids_val,
                        json.dumps(rule_ids_val, ensure_ascii=False) if not isinstance(rule_ids_val, str) else rule_ids_val,
                        eff_verdict,
                        eff_applied_delta,
                        str(alert_data.get("details") or ""),
                        str(feishu_message_id or "").strip() or None,
                        advisor_val,
                        supervisor_val,
                        receive_id_val,
                        receive_id_type_val,
                        eff_fp_reason,
                        scheduled_push_at_val,
                        re_escalated_val,
                    ],
                )
    except Exception as exc:
        if raise_on_db_error:
            raise
        print(f"[Feishu DB] 数据库写入暂不可用，继续同步多维表格: {exc}", flush=True)

    if sync_bitable:
        sync_alert_to_bitable(
            {
                **alert_data,
                "alert_id": alert_id,
                "customer_id": customer_id,
                "analysis_date": analysis_date,
                "types": _parse_json_or_list(types_json),
                "rule_ids": rule_ids_val,
                "supervisor_verdict": eff_verdict,
                "false_positive_reason": eff_fp_reason,
                "evaluated_at": eff_eval_at,
            },
            config_path=config_path,
        )
    return alert_id


_ALERT_FEEDBACK_COLS = (
    "alert_id", "customer_id", "customer_name", "group_id", "evaluated_at",
    "analysis_date", "types", "original_types", "owner", "message_ids",
    "rule_ids", "supervisor_verdict", "applied_score_delta", "details",
    "advisor", "supervisor", "receive_id", "receive_id_type",
    "false_positive_reason", "scheduled_push_at", "re_escalated",
)


def _format_eval_day(evaluated_at: Any) -> str:
    raw = str(evaluated_at or "").strip()
    if raw:
        try:
            dt = datetime.fromisoformat(raw)
            if dt.tzinfo is not None:
                dt = dt.astimezone(SHANGHAI_TZ)
            return dt.strftime("%Y-%m-%d")
        except ValueError:
            return raw[:10]
    return datetime.now(SHANGHAI_TZ).strftime("%Y-%m-%d")


def _fetch_alert_feedback_record(con: Any, alert_id: str) -> dict[str, Any] | None:
    row = con.execute(
        """
        SELECT alert_id, customer_id, customer_name, group_id, evaluated_at,
               analysis_date, types, original_types, owner, message_ids,
               rule_ids, supervisor_verdict, applied_score_delta, details,
               advisor, supervisor, receive_id, receive_id_type,
               false_positive_reason, scheduled_push_at, COALESCE(re_escalated, FALSE)
        FROM feishu_alert_feedback
        WHERE alert_id = %s
        """,
        [alert_id],
    ).fetchone()
    if not row:
        return None
    return dict(zip(_ALERT_FEEDBACK_COLS, row))


def _apply_at_target_hints(
    record: dict[str, Any],
    raw_value: dict[str, Any],
    open_chat_id: str,
) -> dict[str, Any]:
    advisor_hint = str(raw_value.get("advisor") or "").strip()
    sup_hint = str(raw_value.get("supervisor") or "").strip()
    if advisor_hint:
        record["advisor"] = advisor_hint
    elif sup_hint:
        record["supervisor"] = sup_hint
    else:
        role_key, target = resolve_at_target(record, receive_id=open_chat_id)
        if role_key and target:
            record[role_key] = target
    return record


def update_supervisor_verdict(
    alert_id: str,
    supervisor_verdict: str,
    rule_ids_hint: list[str] | None = None,
    db_path: Path | str | None = None,
    config_path: Path | str = DEFAULT_CARD_CONFIG_PATH,
    patrol_config_path: Path | str = DEFAULT_CONFIG_PATH,
    yaml_path: Path | str = DEFAULT_YAML_PATH,
    run_hook_async: bool = True,
    types_override: list[str] | None = None,
    types_modified: bool = False,
    original_types: list[str] | None = None,
    sync_bitable: bool = True,
    sync_bitable_async: bool = True,
    lock_after_eval: bool = False,
    fallback_record: dict[str, Any] | None = None,
    false_positive_reason: str | None = None,
) -> dict[str, Any] | None:
    """更新指定预警的评估结果，修改规则 count（原类型发起预警+1，改类型后发起预警-1，暂不发起0，误报-1），并在到达阈值时触发 Hook。"""
    init_production_db(db_path)
    max_count, trigger_count = _get_patrol_thresholds(patrol_config_path)
    _, _, _, fp_verdict_name = _get_fp_reason_config(config_path)
    raw_fp = str(false_positive_reason or "").strip()
    norm_fp_reason: str | None = raw_fp if (raw_fp and supervisor_verdict == fp_verdict_name) else None
    evaluated_at = datetime.now(SHANGHAI_TZ).isoformat(timespec="seconds")
    triggered_rids: list[str] = []

    with connect_db(db_path) as con:
        with _db_tx(con):
            prev_row = con.execute(
                f"SELECT supervisor_verdict, rule_ids, types, original_types, applied_score_delta FROM feishu_alert_feedback WHERE alert_id = %s{_for_update(con)}",
                [alert_id],
            ).fetchone()
            if not prev_row and fallback_record:
                fb_types = _parse_json_or_list(fallback_record.get("types"))
                fb_orig_types = _parse_json_or_list(fallback_record.get("original_types")) or fb_types
                fb_rids = _parse_json_or_list(fallback_record.get("rule_ids"))
                con.execute(
                    """
                    INSERT INTO feishu_alert_feedback (
                        alert_id, customer_id, customer_name, group_id,
                        analysis_date, types, original_types, owner,
                        message_ids, rule_ids, details, advisor, supervisor, receive_id
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
                    )
                    ON CONFLICT (alert_id) DO NOTHING
                    """,
                    [
                        alert_id,
                        str(fallback_record.get("customer_id") or ""),
                        str(fallback_record.get("customer_name") or ""),
                        str(fallback_record.get("group_id") or ""),
                        str(fallback_record.get("analysis_date") or ""),
                        json.dumps(fb_types, ensure_ascii=False),
                        json.dumps(fb_orig_types, ensure_ascii=False),
                        str(fallback_record.get("owner") or "advisor"),
                        "[]",
                        json.dumps(fb_rids, ensure_ascii=False),
                        str(fallback_record.get("details") or ""),
                        str(fallback_record.get("advisor") or "").strip() or None,
                        str(fallback_record.get("supervisor") or "").strip() or None,
                        str(fallback_record.get("receive_id") or "").strip() or None,
                    ],
                )
                prev_row = con.execute(
                    f"SELECT supervisor_verdict, rule_ids, types, original_types, applied_score_delta FROM feishu_alert_feedback WHERE alert_id = %s{_for_update(con)}",
                    [alert_id],
                ).fetchone()
            if not prev_row:
                return None
            prev_verdict = prev_row[0] if prev_row else None
            if lock_after_eval and str(prev_verdict or "").strip():
                locked_record = _fetch_alert_feedback_record(con, alert_id)
                if locked_record:
                    locked_record["_already_evaluated"] = True
                    return locked_record
            stored_rids_str = prev_row[1] if prev_row else "[]"
            try:
                stored_rids = json.loads(stored_rids_str) if stored_rids_str else []
            except json.JSONDecodeError:
                stored_rids = []
            stored_types = _parse_json_or_list(prev_row[2]) if prev_row and len(prev_row) > 2 else []
            stored_orig_types = _parse_json_or_list(prev_row[3]) if prev_row and len(prev_row) > 3 else []
            prev_applied_delta = prev_row[4] if prev_row and len(prev_row) > 4 else None

            norm_orig_types = stored_orig_types or [str(x).strip() for x in (original_types or []) if str(x).strip()] or stored_types
            norm_types_override = [str(x).strip() for x in (types_override or []) if str(x).strip()]
            final_types = norm_types_override or stored_types
            types_changed = types_modified or bool(final_types and norm_orig_types and final_types != norm_orig_types)

            effective_rids = [str(x).strip() for x in (stored_rids or rule_ids_hint or []) if str(x).strip()]
            if effective_rids and not stored_rids:
                con.execute(
                    "UPDATE feishu_alert_feedback SET rule_ids = %s WHERE alert_id = %s",
                    [json.dumps(effective_rids, ensure_ascii=False), alert_id],
                )

            curr_delta = _verdict_count_delta(supervisor_verdict, config_path)
            if curr_delta > 0 and types_changed:
                target_delta = -1
            else:
                target_delta = curr_delta
            applied_delta = target_delta if effective_rids else 0

            if norm_types_override:
                con.execute(
                    "UPDATE feishu_alert_feedback SET supervisor_verdict = %s, evaluated_at = %s, types = %s, original_types = COALESCE(original_types, %s), applied_score_delta = %s, false_positive_reason = %s WHERE alert_id = %s",
                    [
                        supervisor_verdict,
                        evaluated_at,
                        json.dumps(norm_types_override, ensure_ascii=False),
                        json.dumps(norm_orig_types, ensure_ascii=False) if norm_orig_types else None,
                        applied_delta,
                        norm_fp_reason,
                        alert_id,
                    ],
                )
            else:
                con.execute(
                    "UPDATE feishu_alert_feedback SET supervisor_verdict = %s, evaluated_at = %s, original_types = COALESCE(original_types, %s), applied_score_delta = %s, false_positive_reason = %s WHERE alert_id = %s",
                    [
                        supervisor_verdict,
                        evaluated_at,
                        json.dumps(norm_orig_types, ensure_ascii=False) if norm_orig_types else None,
                        applied_delta,
                        norm_fp_reason,
                        alert_id,
                    ],
                )

            if effective_rids and (prev_verdict != supervisor_verdict or prev_applied_delta != applied_delta):
                _revert_verdict_scores(
                    con,
                    alert_id,
                    prev_verdict,
                    effective_rids,
                    prev_applied_delta=prev_applied_delta,
                    config_path=config_path,
                    max_count=max_count,
                )
                for rid in sorted(set(effective_rids)):
                    if target_delta > 0:
                        con.execute(
                            "UPDATE playbook_rules_ledger SET count = LEAST(%s, COALESCE(count, 0) + %s) WHERE rule_id = %s",
                            [max_count, target_delta, rid],
                        )
                    elif target_delta < 0:
                        con.execute(
                            "UPDATE playbook_rules_ledger SET count = COALESCE(count, 0) + %s WHERE rule_id = %s",
                            [target_delta, rid],
                        )
                        src_row = con.execute(
                            "SELECT source_cust_ids, COALESCE(count, 0) FROM playbook_rules_ledger WHERE rule_id = %s",
                            [rid],
                        ).fetchone()
                        src_list = []
                        new_cnt = 0
                        if src_row:
                            if src_row[0]:
                                try:
                                    src_list = list(json.loads(src_row[0]))
                                except Exception:
                                    src_list = []
                            new_cnt = int(src_row[1] or 0)
                        if alert_id not in src_list:
                            src_list.append(alert_id)
                        con.execute(
                            "UPDATE playbook_rules_ledger SET source_cust_ids = %s WHERE rule_id = %s",
                            [json.dumps(src_list, ensure_ascii=False), rid],
                        )
                        if new_cnt <= trigger_count and rid not in triggered_rids:
                            triggered_rids.append(rid)

            out_record = _fetch_alert_feedback_record(con, alert_id)

    if not out_record:
        return None
    if sync_bitable:
        if sync_bitable_async:
            sync_alert_to_bitable_async(out_record, config_path=config_path)
        else:
            sync_alert_to_bitable(out_record, config_path=config_path)

    if triggered_rids:
        hook_reports = trigger_rule_rework_hook(
            triggered_rids,
            db_path=db_path,
            yaml_path=yaml_path,
            config_path=patrol_config_path,
            async_mode=run_hook_async,
        )
        if not run_hook_async:
            out_record["hook_reports"] = hook_reports

    return out_record


def _get_dedup_config(config_path: Path | str = DEFAULT_CARD_CONFIG_PATH) -> tuple[bool, str, int]:
    """读取飞书卡片发送防重与静音窗口配置（支持热加载）。"""
    cfg = load_card_config(config_path)
    d_cfg = cfg.get("dedup") or {}
    if not isinstance(d_cfg, dict):
        return True, "发起预警", 30
    same_day_once = bool(d_cfg.get("same_day_once", True))
    confirmed_verdict = str(d_cfg.get("confirmed_verdict") or "发起预警").strip()
    raw_days = d_cfg.get("confirmed_mute_days", 30)
    try:
        mute_days = int(raw_days) if raw_days is not None else 30
    except (TypeError, ValueError):
        mute_days = 30
    return same_day_once, confirmed_verdict, mute_days


def _get_type_mute_rules(config_path: Path | str = DEFAULT_CARD_CONFIG_PATH) -> dict[str, int]:
    """读取按风险类型静音的评估结论与天数配置（如 暂不发起/误报 同类型 7 天内不重发）。"""
    cfg = load_card_config(config_path)
    d_cfg = cfg.get("dedup") or {}
    if not isinstance(d_cfg, dict):
        return {"暂不发起": 7, "误报": 7}
    rules: dict[str, int] = {}
    for verdict_key, days_key, default_verdict, default_days in (
        ("deferred_verdict", "deferred_mute_days", "暂不发起", 7),
        ("false_positive_verdict", "false_positive_mute_days", "误报", 7),
    ):
        verdict_name = str(d_cfg.get(verdict_key) or default_verdict).strip()
        raw_days = d_cfg.get(days_key, default_days)
        try:
            days = int(raw_days) if raw_days is not None else default_days
        except (TypeError, ValueError):
            days = default_days
        if verdict_name and days != 0:
            rules[verdict_name] = days
    return rules


def check_feishu_card_suppression(
    alert_data: dict[str, Any],
    db_path: Path | str | None = None,
    config_path: Path | str = DEFAULT_CARD_CONFIG_PATH,
) -> str | None:
    """检查当前预警是否命中防重/静音；命中则跳过发送飞书卡片、不写入预警反馈库且不同步多维表格。"""
    customer_id = str(alert_data.get("customer_id") or "").strip()
    analysis_date = str(alert_data.get("analysis_date") or "").strip()
    alert_id = str(
        alert_data.get("alert_id") or (f"{customer_id}_{analysis_date}" if customer_id and analysis_date else "")
    ).strip()
    same_day_once, confirmed_verdict, mute_days = _get_dedup_config(config_path)
    type_mute_rules = _get_type_mute_rules(config_path)
    deferred_verdict, _, allow_re_escalation = get_deferred_feedback_settings(config_path)
    is_re_escalated = bool(alert_data.get("re_escalated"))
    if not same_day_once and mute_days == 0 and not type_mute_rules:
        return None

    try:
        init_production_db(db_path)
        with connect_db(db_path, read_only=True) as con:
            if same_day_once and alert_id:
                row = con.execute(
                    "SELECT feishu_message_id, supervisor_verdict FROM feishu_alert_feedback WHERE alert_id = %s",
                    [alert_id],
                ).fetchone()
                if row:
                    existing_msg_id = str(row[0] or "").strip()
                    existing_verdict = str(row[1] or "").strip()
                    if existing_msg_id:
                        return f"same_day_already_sent:{existing_msg_id}"
                    if existing_verdict:
                        return f"same_day_already_evaluated:{existing_verdict}"

            if customer_id and analysis_date:
                try:
                    curr_dt = date.fromisoformat(analysis_date)
                except ValueError:
                    curr_dt = None
                if curr_dt is not None:
                    curr_iso = curr_dt.isoformat()
                    if confirmed_verdict and mute_days != 0:
                        prev_row = con.execute(
                            """
                            SELECT analysis_date, alert_id
                            FROM feishu_alert_feedback
                            WHERE customer_id = %s
                              AND supervisor_verdict = %s
                              AND analysis_date IS NOT NULL
                              AND analysis_date < %s
                            ORDER BY analysis_date DESC
                            LIMIT 1
                            """,
                            [customer_id, confirmed_verdict, curr_iso],
                        ).fetchone()
                        if prev_row and prev_row[0]:
                            try:
                                prev_dt = date.fromisoformat(str(prev_row[0]).strip())
                            except ValueError:
                                prev_dt = None
                            if prev_dt is not None:
                                delta_days = (curr_dt - prev_dt).days
                                if mute_days < 0 and delta_days > 0:
                                    return f"confirmed_mute_permanent:last={prev_row[1]}"
                                if mute_days > 0 and 0 < delta_days <= mute_days:
                                    return f"confirmed_mute_{mute_days}d:last={prev_row[1]},days_since={delta_days}"

                    curr_types = _parse_json_or_list(alert_data.get("types") or alert_data.get("type"))
                    if type_mute_rules and curr_types:
                        verdicts = list(type_mute_rules.keys())
                        placeholders = ", ".join("%s" for _ in verdicts)
                        has_perm = any(d < 0 for d in type_mute_rules.values())
                        if has_perm:
                            hist_rows = con.execute(
                                f"""
                                SELECT analysis_date, alert_id, supervisor_verdict, types, original_types
                                FROM feishu_alert_feedback
                                WHERE customer_id = %s
                                  AND supervisor_verdict IN ({placeholders})
                                  AND analysis_date IS NOT NULL
                                  AND analysis_date < %s
                                ORDER BY analysis_date DESC
                                """,
                                [customer_id, *verdicts, curr_iso],
                            ).fetchall()
                        else:
                            min_iso = (curr_dt - timedelta(days=max(type_mute_rules.values()))).isoformat()
                            hist_rows = con.execute(
                                f"""
                                SELECT analysis_date, alert_id, supervisor_verdict, types, original_types
                                FROM feishu_alert_feedback
                                WHERE customer_id = %s
                                  AND supervisor_verdict IN ({placeholders})
                                  AND analysis_date IS NOT NULL
                                  AND analysis_date >= %s
                                  AND analysis_date < %s
                                ORDER BY analysis_date DESC
                                """,
                                [customer_id, *verdicts, min_iso, curr_iso],
                            ).fetchall()
                        muted_types: dict[str, tuple[str, str, int, int]] = {}
                        for h_date, h_alert_id, h_verdict, h_types_raw, h_orig_types_raw in hist_rows:
                            try:
                                prev_dt = date.fromisoformat(str(h_date or "").strip())
                            except ValueError:
                                continue
                            delta_days = (curr_dt - prev_dt).days
                            if delta_days <= 0:
                                continue
                            v_name = str(h_verdict or "").strip()
                            if is_re_escalated and allow_re_escalation and deferred_verdict and v_name == deferred_verdict:
                                continue
                            rule_days = type_mute_rules.get(v_name, 0)
                            if rule_days < 0 or (rule_days > 0 and delta_days <= rule_days):
                                combined_types = _parse_json_or_list(h_types_raw) + _parse_json_or_list(h_orig_types_raw)
                                for t_item in combined_types:
                                    muted_types.setdefault(t_item, (v_name, str(h_alert_id or ""), delta_days, rule_days))
                        if all(t_item in muted_types for t_item in curr_types):
                            v_name, last_aid, d_days, r_days = muted_types[curr_types[0]]
                            if r_days < 0:
                                return f"same_type_mute_permanent:verdict={v_name},types={'/'.join(curr_types)},last={last_aid}"
                            return f"same_type_mute_{r_days}d:verdict={v_name},types={'/'.join(curr_types)},last={last_aid},days_since={d_days}"
    except Exception as exc:
        print(f"[Feishu Dedup] 防重检查跳过（数据库暂不可用）: {exc}", flush=True)
    return None


def send_alert_to_feishu(
    alert_data: dict[str, Any],
    receive_id: str,
    receive_id_type: str = "chat_id",
    db_path: Path | str | None = None,
    config_path: Path | str = DEFAULT_CARD_CONFIG_PATH,
    delete_on_send_error: bool = True,
) -> dict[str, Any]:
    """调用飞书发送消息 API 推送交互式预警卡片，并落库到 feishu_alert_feedback。"""
    enriched_alert, _, _ = _enrich_at_target(alert_data, receive_id=receive_id, config_path=config_path)

    suppressed_reason = check_feishu_card_suppression(
        enriched_alert, db_path=db_path, config_path=config_path
    )
    if suppressed_reason:
        print(
            f"[Feishu Dedup] 跳过发送飞书卡片，不落预警库且不同步多维表格 (alert_id={enriched_alert.get('alert_id') or ''}, reason={suppressed_reason})",
            flush=True,
        )
        cid_str = str(enriched_alert.get("customer_id") or "")
        adate_str = str(enriched_alert.get("analysis_date") or "")
        alert_id = str(enriched_alert.get("alert_id") or f"{cid_str}_{adate_str}")
        return {
            "alert_id": alert_id,
            "feishu_message_id": "",
            "card_sent": False,
            "suppressed_reason": suppressed_reason,
            "receive_id": receive_id,
            "receive_id_type": receive_id_type,
            "external_payload": map_internal_to_external_payload(
                enriched_alert, config_path=config_path, receive_id=receive_id
            ),
        }

    client = _get_feishu_client()
    assert client.im is not None

    card_dict = build_alert_card(enriched_alert, config_path=config_path, receive_id=receive_id)
    pre_alert = {
        **enriched_alert,
        "receive_id": receive_id,
        "receive_id_type": receive_id_type,
        "scheduled_push_at": None,
    }
    alert_id = save_alert_to_db(
        pre_alert, feishu_message_id="", db_path=db_path, config_path=config_path, sync_bitable=False
    )

    req = (
        CreateMessageRequest.builder()
        .receive_id_type(receive_id_type)
        .request_body(
            CreateMessageRequestBody.builder()
            .receive_id(receive_id)
            .msg_type("interactive")
            .content(json.dumps(card_dict, ensure_ascii=False))
            .build()
        )
        .build()
    )
    try:
        resp = client.im.v1.message.create(req)
        if not resp.success():
            raise RuntimeError(f"飞书卡片发送失败: code={resp.code}, msg={resp.msg}")
    except Exception:
        if delete_on_send_error:
            try:
                with connect_db(db_path) as con:
                    con.execute(
                        "DELETE FROM feishu_alert_feedback WHERE alert_id = %s AND supervisor_verdict IS NULL AND feishu_message_id IS NULL",
                        [alert_id],
                    )
            except Exception:
                pass
        raise

    feishu_msg_id = str(getattr(resp.data, "message_id", "") or "").strip() or "sent"
    bitable_record: dict[str, Any] = {**pre_alert, "alert_id": alert_id}
    try:
        with connect_db(db_path) as con:
            with _db_tx(con):
                con.execute(
                    "UPDATE feishu_alert_feedback SET feishu_message_id = COALESCE(NULLIF(%s, ''), feishu_message_id), scheduled_push_at = NULL WHERE alert_id = %s",
                    [feishu_msg_id, alert_id],
                )
    except Exception as exc:
        print(f"[Feishu DB] 更新 feishu_message_id 失败: {exc}", flush=True)

    with _BITABLE_WRITE_LOCK:
        try:
            with connect_db(db_path, read_only=True) as con:
                latest_row = _fetch_alert_feedback_record(con, alert_id)
                if latest_row:
                    bitable_record = latest_row
        except Exception:
            pass
        sync_alert_to_bitable(bitable_record, config_path=config_path)
    return {
        "alert_id": alert_id,
        "feishu_message_id": feishu_msg_id,
        "card_sent": True,
        "suppressed_reason": None,
        "receive_id": receive_id,
        "receive_id_type": receive_id_type,
        "external_payload": map_internal_to_external_payload(enriched_alert, config_path=config_path, receive_id=receive_id),
    }


def _get_push_schedule_config(
    config_path: Path | str = DEFAULT_CARD_CONFIG_PATH,
) -> tuple[bool, ZoneInfo, int, int, int]:
    """读取定时推送配置：(是否启用, 时区, 小时, 分钟, 轮询间隔秒数)。"""
    cfg = load_card_config(config_path)
    s_cfg = cfg.get("schedule") or {}
    if not isinstance(s_cfg, dict):
        return True, SHANGHAI_TZ, 10, 0, 15
    enabled = bool(s_cfg.get("enabled", True))
    tz_name = str(s_cfg.get("timezone") or "Asia/Shanghai").strip() or "Asia/Shanghai"
    try:
        tz = ZoneInfo(tz_name)
    except Exception:
        tz = SHANGHAI_TZ
    raw_time = str(s_cfg.get("push_time") or "10:00").strip()
    hour, minute = 10, 0
    if ":" in raw_time:
        parts = raw_time.split(":", 1)
        try:
            h_val = int(parts[0].strip())
            m_val = int(parts[1].strip())
            if 0 <= h_val <= 23 and 0 <= m_val <= 59:
                hour, minute = h_val, m_val
        except ValueError:
            pass
    try:
        poll_secs = max(5, int(s_cfg.get("poll_interval_seconds", 15)))
    except (TypeError, ValueError):
        poll_secs = 15
    return enabled, tz, hour, minute, poll_secs


def compute_next_push_at(
    reference_time: datetime | None = None,
    config_path: Path | str = DEFAULT_CARD_CONFIG_PATH,
) -> str:
    """计算下一次北京时间 10:00 推送时间（若参考时间早于当日 10:00 则为当日 10:00，否则为次日 10:00）。"""
    _, tz, hour, minute, _ = _get_push_schedule_config(config_path)
    if reference_time is None:
        ref_dt = datetime.now(tz)
    elif reference_time.tzinfo is None:
        ref_dt = reference_time.replace(tzinfo=tz)
    else:
        ref_dt = reference_time.astimezone(tz)
    target_dt = ref_dt.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if ref_dt >= target_dt:
        target_dt = target_dt + timedelta(days=1)
    return target_dt.isoformat(timespec="seconds")


def schedule_alert_to_feishu(
    alert_data: dict[str, Any],
    receive_id: str,
    receive_id_type: str = "chat_id",
    db_path: Path | str | None = None,
    config_path: Path | str = DEFAULT_CARD_CONFIG_PATH,
    reference_time: datetime | None = None,
    start_scheduler: bool = True,
) -> dict[str, Any]:
    """按配置将预警排入定时推送队列（默认北京时间 10:00）；若关闭定时开关则立即推送。"""
    enabled, _, _, _, _ = _get_push_schedule_config(config_path)
    if not enabled:
        return send_alert_to_feishu(
            alert_data,
            receive_id=receive_id,
            receive_id_type=receive_id_type,
            db_path=db_path,
            config_path=config_path,
        )

    enriched_alert, _, _ = _enrich_at_target(alert_data, receive_id=receive_id, config_path=config_path)
    cid_str = str(enriched_alert.get("customer_id") or "")
    adate_str = str(enriched_alert.get("analysis_date") or "")
    alert_id = str(enriched_alert.get("alert_id") or f"{cid_str}_{adate_str}")

    suppressed_reason = check_feishu_card_suppression(
        enriched_alert, db_path=db_path, config_path=config_path
    )
    if suppressed_reason:
        if not suppressed_reason.startswith("same_day_"):
            try:
                with connect_db(db_path) as con:
                    con.execute(
                        "DELETE FROM feishu_alert_feedback WHERE alert_id = %s AND (feishu_message_id IS NULL OR feishu_message_id = '') AND supervisor_verdict IS NULL",
                        [alert_id],
                    )
            except Exception:
                pass
        print(
            f"[Feishu Dedup] 跳过排入定时推送，不落预警库且不同步多维表格 (alert_id={alert_id}, reason={suppressed_reason})",
            flush=True,
        )
        return {
            "alert_id": alert_id,
            "feishu_message_id": "",
            "card_sent": False,
            "scheduled": False,
            "scheduled_push_at": None,
            "suppressed_reason": suppressed_reason,
            "receive_id": receive_id,
            "receive_id_type": receive_id_type,
            "external_payload": map_internal_to_external_payload(
                enriched_alert, config_path=config_path, receive_id=receive_id
            ),
        }

    scheduled_push_at = compute_next_push_at(reference_time=reference_time, config_path=config_path)
    pre_alert = {
        **enriched_alert,
        "alert_id": alert_id,
        "receive_id": receive_id,
        "receive_id_type": receive_id_type,
        "scheduled_push_at": scheduled_push_at,
    }
    alert_id = save_alert_to_db(
        pre_alert,
        feishu_message_id="",
        db_path=db_path,
        config_path=config_path,
        sync_bitable=False,
        raise_on_db_error=True,
    )
    with _PUSH_RETRY_LOCK:
        _PUSH_RETRY_COUNTS.pop(alert_id, None)
    if start_scheduler:
        ensure_push_scheduler_started(db_path=db_path, config_path=config_path)
    print(
        f"[Feishu Schedule] 已加入定时推送队列: alert_id={alert_id}, scheduled_push_at={scheduled_push_at}, receive_id={receive_id}",
        flush=True,
    )
    return {
        "alert_id": alert_id,
        "feishu_message_id": "",
        "card_sent": False,
        "scheduled": True,
        "scheduled_push_at": scheduled_push_at,
        "suppressed_reason": None,
        "receive_id": receive_id,
        "receive_id_type": receive_id_type,
        "external_payload": map_internal_to_external_payload(
            enriched_alert, config_path=config_path, receive_id=receive_id
        ),
    }


def _claim_due_scheduled_alerts(
    now_iso: str,
    limit: int = 50,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """原子认领到期的待推送预警记录，避免多实例或并发线程重复发送。"""
    init_production_db(db_path)
    with connect_db(db_path) as con:
        with _db_tx(con):
            lock_clause = " FOR UPDATE SKIP LOCKED" if getattr(con, "is_postgres", False) else ""
            rows = con.execute(
                f"""
                SELECT alert_id, customer_id, customer_name, group_id, evaluated_at,
                       analysis_date, types, original_types, owner, message_ids,
                       rule_ids, supervisor_verdict, applied_score_delta, details,
                       advisor, supervisor, receive_id, receive_id_type,
                       false_positive_reason, scheduled_push_at, COALESCE(re_escalated, FALSE)
                FROM feishu_alert_feedback
                WHERE scheduled_push_at IS NOT NULL
                  AND scheduled_push_at <= %s
                  AND (feishu_message_id IS NULL OR feishu_message_id = '')
                  AND supervisor_verdict IS NULL
                ORDER BY scheduled_push_at ASC, analysis_date ASC, alert_id ASC
                LIMIT %s{lock_clause}
                """,
                [now_iso, limit],
            ).fetchall()
            if not rows:
                return []
            records = [dict(zip(_ALERT_FEEDBACK_COLS, r)) for r in rows]
            claimed_ids = [str(rec["alert_id"]) for rec in records]
            placeholders = ", ".join("%s" for _ in claimed_ids)
            con.execute(
                f"UPDATE feishu_alert_feedback SET scheduled_push_at = NULL WHERE alert_id IN ({placeholders})",
                claimed_ids,
            )
            return records


def dispatch_due_scheduled_alerts(
    db_path: Path | str | None = None,
    config_path: Path | str = DEFAULT_CARD_CONFIG_PATH,
    now_dt: datetime | None = None,
    pace_seconds: float = 0.05,
) -> dict[str, Any]:
    """扫描并发送所有已到推送时间的飞书预警卡片。"""
    _, tz, _, _, _ = _get_push_schedule_config(config_path)
    curr_dt = (now_dt.astimezone(tz) if now_dt and now_dt.tzinfo else (now_dt.replace(tzinfo=tz) if now_dt else datetime.now(tz)))
    now_iso = curr_dt.isoformat(timespec="seconds")

    sent_ids: list[str] = []
    suppressed_ids: list[str] = []
    failed_ids: list[str] = []

    while True:
        claimed = _claim_due_scheduled_alerts(now_iso, limit=50, db_path=db_path)
        if not claimed:
            break
        for rec in claimed:
            aid = str(rec.get("alert_id") or "")
            recv_id = str(rec.get("receive_id") or os.environ.get("FEISHU_DEFAULT_RECEIVE_ID") or "").strip()
            recv_type = str(rec.get("receive_id_type") or "chat_id").strip() or "chat_id"
            if not recv_id:
                print(f"[Feishu Schedule] 跳过缺少 receive_id 的定时预警: alert_id={aid}", flush=True)
                failed_ids.append(aid)
                continue
            alert_payload = {
                "alert_id": aid,
                "customer_id": str(rec.get("customer_id") or ""),
                "customer_name": str(rec.get("customer_name") or ""),
                "group_id": str(rec.get("group_id") or ""),
                "analysis_date": str(rec.get("analysis_date") or ""),
                "types": _parse_json_or_list(rec.get("types")),
                "owner": str(rec.get("owner") or "advisor"),
                "advisor": str(rec.get("advisor") or ""),
                "supervisor": str(rec.get("supervisor") or ""),
                "details": str(rec.get("details") or ""),
                "message_ids": _parse_json_or_list(rec.get("message_ids")),
                "rule_ids": _parse_json_or_list(rec.get("rule_ids")),
                "re_escalated": bool(rec.get("re_escalated", False)),
            }
            try:
                res = send_alert_to_feishu(
                    alert_payload,
                    receive_id=recv_id,
                    receive_id_type=recv_type,
                    db_path=db_path,
                    config_path=config_path,
                    delete_on_send_error=False,
                )
                if res.get("card_sent"):
                    sent_ids.append(aid)
                    with _PUSH_RETRY_LOCK:
                        _PUSH_RETRY_COUNTS.pop(aid, None)
                    if pace_seconds > 0:
                        time.sleep(pace_seconds)
                else:
                    suppressed_reason = str(res.get("suppressed_reason") or "")
                    suppressed_ids.append(aid)
                    if suppressed_reason and not suppressed_reason.startswith("same_day_"):
                        try:
                            with connect_db(db_path) as con:
                                con.execute(
                                    "DELETE FROM feishu_alert_feedback WHERE alert_id = %s AND (feishu_message_id IS NULL OR feishu_message_id = '') AND supervisor_verdict IS NULL",
                                    [aid],
                                )
                        except Exception:
                            pass
            except Exception as exc:
                failed_ids.append(aid)
                with _PUSH_RETRY_LOCK:
                    attempt = _PUSH_RETRY_COUNTS.get(aid, 0) + 1
                    _PUSH_RETRY_COUNTS[aid] = attempt
                if attempt <= _MAX_SCHEDULED_PUSH_RETRIES:
                    retry_at = (curr_dt + timedelta(seconds=60 * attempt)).isoformat(timespec="seconds")
                    try:
                        with connect_db(db_path) as con:
                            con.execute(
                                "UPDATE feishu_alert_feedback SET scheduled_push_at = %s WHERE alert_id = %s AND (feishu_message_id IS NULL OR feishu_message_id = '') AND supervisor_verdict IS NULL",
                                [retry_at, aid],
                            )
                    except Exception:
                        pass
                    print(
                        f"[Feishu Schedule] 定时卡片发送失败，将在 {retry_at} 重试 (第 {attempt}/{_MAX_SCHEDULED_PUSH_RETRIES} 次, alert_id={aid}): {exc}",
                        flush=True,
                    )
                else:
                    print(
                        f"[Feishu Schedule] 定时卡片发送失败且已达最大重试次数，放弃重试 (alert_id={aid}): {exc}",
                        flush=True,
                    )

    if sent_ids or suppressed_ids or failed_ids:
        print(
            f"[Feishu Schedule] 本轮定时推送完成: sent={len(sent_ids)}, suppressed={len(suppressed_ids)}, failed={len(failed_ids)}",
            flush=True,
        )
    return {
        "checked_at": now_iso,
        "sent_count": len(sent_ids),
        "sent_ids": sent_ids,
        "suppressed_count": len(suppressed_ids),
        "failed_count": len(failed_ids),
        "failed_ids": failed_ids,
    }


def start_push_scheduler(
    db_path: Path | str | None = None,
    config_path: Path | str = DEFAULT_CARD_CONFIG_PATH,
) -> None:
    """阻塞运行定时推送循环，在每日北京时间 10:00 触发到期预警卡片推送。"""
    print("[Feishu Schedule] 定时推送调度器已启动（默认每日北京时间 10:00）...", flush=True)
    while not _SCHEDULER_STOP_EVENT.is_set():
        try:
            dispatch_due_scheduled_alerts(db_path=db_path, config_path=config_path)
        except Exception as exc:
            print(f"[Feishu Schedule] 调度循环异常: {exc}", flush=True)
        try:
            _, tz, hour, minute, poll_secs = _get_push_schedule_config(config_path)
            now_dt = datetime.now(tz)
            next_boundary = now_dt.replace(hour=hour, minute=minute, second=0, microsecond=0)
            if now_dt >= next_boundary:
                next_boundary = next_boundary + timedelta(days=1)
            secs_to_boundary = max(0.2, (next_boundary - now_dt).total_seconds() + 0.05)
            wait_secs = min(float(poll_secs), secs_to_boundary)
        except Exception:
            wait_secs = 15.0
        _SCHEDULER_STOP_EVENT.wait(wait_secs)


def ensure_push_scheduler_started(
    db_path: Path | str | None = None,
    config_path: Path | str = DEFAULT_CARD_CONFIG_PATH,
) -> bool:
    """幂等确保后台定时推送线程已启动。"""
    global _SCHEDULER_STARTED
    with _SCHEDULER_LOCK:
        if _SCHEDULER_STARTED:
            return False
        _SCHEDULER_STARTED = True
        threading.Thread(
            target=start_push_scheduler,
            kwargs={"db_path": db_path, "config_path": config_path},
            daemon=True,
            name="feishu-push-scheduler",
        ).start()
        return True

def handle_card_action(data: P2CardActionTrigger) -> P2CardActionTriggerResponse:
    """处理飞书长连接收到的卡片交互事件 (card.action.trigger)，按配置提取回送字段并落库。"""
    cfg = load_card_config()
    cb_cfg = cfg.get("callback") or {}
    verdict_field_name = str(cb_cfg.get("verdict_field_name") or "supervisor_verdict").strip()
    type_field_name = str(cb_cfg.get("type_field_name") or "alert_type").strip()
    fp_reason_field_name, _, _, fp_verdict_name = _get_fp_reason_config()

    event = data.event
    action = event.action if event else None
    raw_value: dict[str, Any] = {}
    if action and isinstance(action.value, dict):
        raw_value = action.value
    elif action and isinstance(action.value, str):
        try:
            raw_value = json.loads(action.value)
        except json.JSONDecodeError:
            raw_value = {}

    form_value = action.form_value if (action and isinstance(action.form_value, dict)) else {}
    selected_type = str(
        form_value.get(type_field_name)
        or (getattr(action, "option", None) if action else "")
        or ""
    ).strip()
    original_types = _parse_json_or_list(raw_value.get("original_types") or raw_value.get("types"))
    current_types = _parse_json_or_list(raw_value.get("types"))
    card_schema = "2.0" if str(raw_value.get("card_schema") or "").strip() == "2.0" else "1.0"

    verdict = ""
    if action and action.input_value and str(action.input_value).strip():
        verdict = str(action.input_value).strip()
    elif form_value.get(verdict_field_name):
        verdict = str(form_value[verdict_field_name]).strip()
    elif raw_value.get(verdict_field_name):
        verdict = str(raw_value[verdict_field_name]).strip()
    elif raw_value.get("supervisor_verdict"):
        verdict = str(raw_value["supervisor_verdict"]).strip()

    action_type = str(raw_value.get("action_type") or "").strip()
    is_explicit_type_change = bool(not verdict and selected_type and action_type in ("", "change_type"))
    type_was_edited = bool(
        selected_type
        and (is_explicit_type_change or not current_types or selected_type != current_types[0])
    )
    effective_types = [selected_type] if type_was_edited else current_types
    types_changed = bool(effective_types and original_types and effective_types != original_types)
    types_override = effective_types if types_changed else None

    raw_fp_reason = str(
        form_value.get(fp_reason_field_name)
        or raw_value.get(fp_reason_field_name)
        or ""
    ).strip()
    fp_reason: str | None = raw_fp_reason if (raw_fp_reason and verdict == fp_verdict_name) else None

    alert_id = str(raw_value.get("alert_id") or "")
    if not alert_id and raw_value.get("customer_id") and raw_value.get("analysis_date"):
        alert_id = f"{raw_value['customer_id']}_{raw_value['analysis_date']}"

    rule_ids_hint = raw_value.get("rule_ids") if isinstance(raw_value.get("rule_ids"), list) else None
    open_chat_id = str(getattr(getattr(event, "context", None), "open_chat_id", "") or "").strip()
    resp = P2CardActionTriggerResponse()

    if is_explicit_type_change:
        if alert_id:
            try:
                init_production_db()
                with connect_db(read_only=True) as con:
                    existing_record = _fetch_alert_feedback_record(con, alert_id)
                if existing_record and existing_record.get("supervisor_verdict"):
                    _apply_at_target_hints(existing_record, raw_value, open_chat_id)
                    existing_verdict = str(existing_record.get("supervisor_verdict") or "")
                    resp.toast = CallBackToast({"type": "warning", "content": f"该预警已完成评估: {existing_verdict}，不可修改类型"})
                    resp.card = CallBackCard({
                        "type": "raw",
                        "data": build_alert_card(
                            existing_record,
                            supervisor_verdict=existing_verdict,
                            evaluated_at=existing_record.get("evaluated_at"),
                            receive_id=open_chat_id,
                            card_schema=card_schema,
                        ),
                    })
                    return resp
            except Exception as exc:
                print(f"[Feishu Callback] 校验预警状态失败，拒绝切类型以防覆写: alert_id={alert_id}, err={exc}", flush=True)
                resp.toast = CallBackToast({"type": "warning", "content": "系统繁忙，请稍后重试"})
                return resp
        print(
            f"[Feishu Callback] 主管调整预警类型: alert_id={alert_id}, types={effective_types}",
            flush=True,
        )
        pending_record: dict[str, Any] = {
            "alert_id": alert_id,
            "customer_id": str(raw_value.get("customer_id") or ""),
            "customer_name": str(raw_value.get("customer_name") or ""),
            "group_id": str(raw_value.get("group_id") or ""),
            "analysis_date": str(raw_value.get("analysis_date") or ""),
            "types": effective_types,
            "original_types": original_types or current_types,
            "owner": str(raw_value.get("owner") or "advisor"),
            "details": str(raw_value.get("details") or ""),
            "rule_ids": rule_ids_hint or [],
        }
        _apply_at_target_hints(pending_record, raw_value, open_chat_id)
        resp.toast = CallBackToast({"type": "success", "content": f"已切换预警类型为: {selected_type}，请点击按钮确认"})
        resp.card = CallBackCard(
            {"type": "raw", "data": build_alert_card(pending_record, receive_id=open_chat_id, card_schema=card_schema)}
        )
        return resp

    print(
        f"[Feishu Callback] 收到主管评估: alert_id={alert_id}, {verdict_field_name}={verdict}, fp_reason={fp_reason}, types={effective_types}, rule_ids={rule_ids_hint}",
        flush=True,
    )

    if not verdict:
        resp.toast = CallBackToast({"type": "warning", "content": f"未检测到有效的评估结果 {verdict_field_name}"})
        return resp

    if not alert_id:
        resp.toast = CallBackToast({"type": "warning", "content": "缺少预警编号，无法记录评估"})
        return resp

    fallback_ctx: dict[str, Any] = {
        "alert_id": alert_id,
        "customer_id": str(raw_value.get("customer_id") or ""),
        "customer_name": str(raw_value.get("customer_name") or ""),
        "group_id": str(raw_value.get("group_id") or ""),
        "analysis_date": str(raw_value.get("analysis_date") or ""),
        "types": effective_types,
        "original_types": original_types,
        "owner": str(raw_value.get("owner") or "advisor"),
        "details": str(raw_value.get("details") or ""),
        "rule_ids": rule_ids_hint or [],
        "advisor": str(raw_value.get("advisor") or "").strip(),
        "supervisor": str(raw_value.get("supervisor") or "").strip(),
        "receive_id": open_chat_id,
        "false_positive_reason": fp_reason,
    }

    try:
        updated_record = update_supervisor_verdict(
            alert_id,
            verdict,
            rule_ids_hint=rule_ids_hint,
            types_override=types_override,
            types_modified=types_changed,
            original_types=original_types,
            sync_bitable=False,
            lock_after_eval=True,
            fallback_record=fallback_ctx,
            false_positive_reason=fp_reason,
        )
    except Exception as exc:
        print(f"[Feishu Callback] 数据库更新失败，拒绝覆盖群卡片与多维表格: alert_id={alert_id}, err={exc}", flush=True)
        resp.toast = CallBackToast({"type": "warning", "content": "数据库暂不可用，评估未保存，请稍后重试"})
        return resp

    if not updated_record:
        resp.toast = CallBackToast({"type": "warning", "content": "预警记录已失效或被重置，请刷新后重试"})
        return resp

    already_evaluated = bool(updated_record and updated_record.pop("_already_evaluated", False))
    if already_evaluated and updated_record:
        existing_verdict = str(updated_record.get("supervisor_verdict") or "")
        resp.toast = CallBackToast({"type": "warning", "content": f"该预警已完成评估: {existing_verdict}，不可重复操作"})
    else:
        toast_msg = f"已记录评估: {verdict}（{fp_reason}）" if fp_reason else f"已记录评估: {verdict}"
        resp.toast = CallBackToast({"type": "success", "content": toast_msg})

    if updated_record:
        _apply_at_target_hints(updated_record, raw_value, open_chat_id)
        if not already_evaluated:
            sync_alert_to_bitable_async(updated_record)
        new_card = build_alert_card(
            updated_record,
            supervisor_verdict=updated_record.get("supervisor_verdict"),
            evaluated_at=updated_record.get("evaluated_at"),
            receive_id=open_chat_id,
            card_schema=card_schema,
        )
        resp.card = CallBackCard({"type": "raw", "data": new_card})
    return resp


def list_bot_chats() -> list[dict[str, str]]:
    """查询当前机器人所在的飞书群列表（获取 chat_id）。"""
    app_id, app_secret = load_feishu_credentials()
    client = lark.Client.builder().app_id(app_id).app_secret(app_secret).build()
    assert client.im is not None
    req = ListChatRequest.builder().page_size(50).build()
    resp = client.im.v1.chat.list(req)
    if not resp.success():
        raise RuntimeError(f"获取飞书群列表失败: code={resp.code}, msg={resp.msg}")
    items = getattr(resp.data, "items", None) or []
    return [
        {
            "chat_id": getattr(item, "chat_id", ""),
            "name": getattr(item, "name", ""),
            "description": getattr(item, "description", ""),
        }
        for item in items
    ]


def start_ws_listener() -> None:
    """启动飞书 WebSocket 长连接客户端，实时接收卡片回调事件。"""
    app_id, app_secret = load_feishu_credentials()
    try:
        init_feishu_table()
    except Exception as exc:
        print(f"[Feishu WS] 数据库暂不可用，将以飞书多维表格直连模式启动监听: {exc}", flush=True)
    event_handler = (
        lark.EventDispatcherHandler.builder("", "")
        .register_p2_card_action_trigger(handle_card_action)
        .build()
    )
    ws_client = lark.ws.Client(
        app_id,
        app_secret,
        event_handler=event_handler,
        log_level=lark.LogLevel.INFO,
    )
    print(f"[Feishu WS] 正在启动飞书长连接监听 (app_id={app_id}) ...", flush=True)
    ws_client.start()


def main() -> None:
    parser = argparse.ArgumentParser(description="飞书风险预警卡片推送与长连接回调接收工具")
    parser.add_argument("--listen", action="store_true", help="启动飞书 WebSocket 长连接监听回调")
    parser.add_argument("--list-chats", action="store_true", help="列出当前机器人所在的飞书群 chat_id")
    parser.add_argument("--sync-bitable", action="store_true", help="将数据库中已有的预警记录全量同步至飞书多维表格")
    parser.add_argument("--dispatch-due", action="store_true", help="立即检查并推送已到定时发送时间的预警卡片")
    args = parser.parse_args()

    if args.list_chats:
        chats = list_bot_chats()
        print(json.dumps(chats, ensure_ascii=False, indent=2))
        return

    if args.sync_bitable:
        synced = sync_all_db_alerts_to_bitable()
        print(json.dumps({"synced_count": len(synced), "record_ids": synced}, ensure_ascii=False, indent=2))
        return

    if args.dispatch_due:
        report = dispatch_due_scheduled_alerts()
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    if args.listen:
        start_ws_listener()
        return

    parser.print_help()


if __name__ == "__main__":
    main()

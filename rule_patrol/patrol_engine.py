"""规则回调 Hook 触发、教师模型（qwen4-max, thinking_level=medium）审查修改与受控沙盒重试引擎。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import os
from pathlib import Path
import re
import tempfile
import threading
import time
from typing import Any
import uuid
from zoneinfo import ZoneInfo

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
import yaml

from agent import run_single_slice
from agent.config import (
    ACCESS_DENIED_MAX_RETRIES,
    DEFAULT_LLM_MODEL,
    DEFAULT_TEACHER_MODEL,
    DEFAULT_TIMEOUT,
    is_access_denied_error,
    is_transient_model_error,
    load_agent_base_url,
    load_agent_env,
)
from agent.runner import parse_json, response_text
from db_adapter import (
    ALERT_TYPE_ORDER,
    DEFAULT_DB_PATH,
    DEFAULT_YAML_PATH,
    connect_db,
    init_production_db,
    load_customer_payload,
    load_harmful_cases_for_rule,
    load_random_verification_slices,
    render_yaml_from_db,
)

PATROL_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PATROL_DIR.parent
DEFAULT_CONFIG_PATH = Path(os.getenv("PATROL_CONFIG_PATH", PATROL_DIR / "config.yaml"))
SANDBOX_SCRATCH_DIR = Path(os.getenv("SANDBOX_SCRATCH_DIR", Path(tempfile.gettempdir()) / "znz_sandbox"))
SHANGHAI = ZoneInfo("Asia/Shanghai")
_HOOK_LOCK = threading.Lock()
_ACTIVE_HOOK_RULES: set[str] = set()


def init_patrol_table(db_path: Path | str | None = None) -> None:
    """初始化单一生产数据库所需全部表并在账本为空时从 YAML 灌入。"""
    init_production_db(db_path)


def load_patrol_config(config_path: Path | str = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """从 rule_patrol/config.yaml 读取 count 阈值、重试次数、教师模型配置与提示词。"""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"未找到巡查配置文件: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("rule_patrol/config.yaml 顶层必须是字典")
    return raw


def _render_rules_yaml_str(
    active_rule_rows: list[tuple[Any, ...]],
    target_rule_id: str | None = None,
    candidate_content: str | None = None,
) -> str:
    """根据生效规则渲染完整 YAML 字符串（若指定 target_rule_id 则仅替换该条规则内容）。"""
    by_type: dict[str, list[str]] = {t: [] for t in ALERT_TYPE_ORDER}

    for rid, atype, content in active_rule_rows:
        rid_str, atype_str, content_str = str(rid), str(atype), str(content)
        by_type.setdefault(atype_str, [])
        if target_rule_id and rid_str == target_rule_id and candidate_content is not None:
            content_str = candidate_content
        flat = " ".join(ln.strip() for ln in content_str.strip().splitlines() if ln.strip())
        line = flat if flat.startswith("- [") else f"- [{rid_str}] {flat}"
        by_type[atype_str].append(line)

    blocks = []
    for atype, rules in by_type.items():
        if not rules:
            continue
        indented = "\n".join(f"    {ln}" for ln in rules)
        blocks.append(f"- type: {json.dumps(atype, ensure_ascii=False)}\n  details: |\n{indented}")
    return "\n\n".join(blocks) + "\n"


def _render_sandbox_yaml(
    active_rule_rows: list[tuple[Any, ...]],
    target_rule_id: str,
    candidate_content: str,
) -> Path:
    """在独立沙盒目录 (SANDBOX_SCRATCH_DIR) 下生成候选 YAML 文件，100% 不触碰正式 DB 与正式 YAML。"""
    SANDBOX_SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    sandbox_yaml = SANDBOX_SCRATCH_DIR / f"sandbox_{target_rule_id}_{uuid.uuid4().hex[:8]}.yaml"
    rendered = _render_rules_yaml_str(active_rule_rows, target_rule_id, candidate_content)
    sandbox_yaml.write_text(rendered, encoding="utf-8")
    return sandbox_yaml


def verify_candidate_yaml(
    db_path: Path | str | None,
    cand_yaml_path: Path,
    rule_id: str,
    alert_type: str,
    harmful_cases: list[dict[str, Any]],
    config: dict[str, Any],
    preloaded_random_samples: list[dict[str, Any]] | None = None,
    preloaded_samples_map: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """在沙盒 YAML 上运行子模型，返回原误报案例与随机非误报抽检案例的【修改前 vs 修改后】对比结果。"""
    v_cfg = config.get("verification") or {}
    eval_model = str(os.getenv("LLM_MODEL") or v_cfg.get("eval_model") or DEFAULT_LLM_MODEL).strip()
    random_count = int(v_cfg.get("random_sample_count", 2))
    seed = int(v_cfg.get("random_seed", 42))

    runnable_harmful = [c for c in harmful_cases if c.get("state_before")]
    exclude_keys = {(c["cid"], c["day"]) for c in runnable_harmful}
    random_samples = (
        list(preloaded_random_samples)
        if preloaded_random_samples is not None
        else load_random_verification_slices(exclude_keys, limit=random_count, seed=seed, db_path=db_path)
    )

    if preloaded_samples_map is not None:
        samples_map = preloaded_samples_map
    else:
        needed_cids = sorted({c["cid"] for c in runnable_harmful} | {s["cid"] for s in random_samples})
        samples_map = {}
        for cid in needed_cids:
            pl = load_customer_payload(cid, db_path=db_path)
            if pl:
                samples_map[cid] = pl

    runnable_harmful = [c for c in runnable_harmful if c["cid"] in samples_map and c["day"] in samples_map[c["cid"]].get("days", {})]
    random_samples = [s for s in random_samples if s["cid"] in samples_map and s["day"] in samples_map[s["cid"]].get("days", {})]

    def _run_item(item: dict[str, Any]) -> dict[str, Any]:
        try:
            return run_single_slice(
                item["cid"],
                item["day"],
                samples_map[item["cid"]],
                json.loads(item["state_before"]),
                json.loads(item["prior_snapshots"]),
                model_name=eval_model,
                yaml_path=cand_yaml_path,
                multi_label=bool(item.get("multi_label", False)),
            )
        except Exception as exc:
            return {
                "cid": item["cid"],
                "day": item["day"],
                "error": str(exc),
                "predicted_alert_type": "__ERROR__",
                "predicted_alert_types": ["__ERROR__"],
                "predicted_alert_details": f"沙盒推理异常: {exc}",
                "snapshot": {"alert": None},
            }

    all_tasks = runnable_harmful + random_samples
    with ThreadPoolExecutor(max_workers=min(6, max(1, len(all_tasks)))) as ex:
        results = list(ex.map(_run_item, all_tasks)) if all_tasks else []

    harmful_results = results[: len(runnable_harmful)]
    random_results = results[len(runnable_harmful) :]

    harmful_passed = True
    harmful_details = []
    for case, res in zip(runnable_harmful, harmful_results):
        snap_alert = (res.get("snapshot") or {}).get("alert") or {}
        triggered_rids = snap_alert.get("rule_ids") or []
        pred_type = res.get("predicted_alert_type")
        pred_types = res.get("predicted_alert_types") or snap_alert.get("types") or ([pred_type] if pred_type else [])
        pred_details = res.get("predicted_alert_details") or snap_alert.get("details") or ""
        msg_ids = snap_alert.get("message_ids") or []
        still_triggered = (
            (rule_id in triggered_rids)
            or (pred_type == alert_type)
            or (alert_type in pred_types)
            or bool(res.get("error"))
        )
        if still_triggered:
            harmful_passed = False
        harmful_details.append(
            {
                "cid": case["cid"],
                "day": case["day"],
                "before_pred_type": case.get("predicted_type"),
                "before_pred_types": case.get("predicted_types") or ([case["predicted_type"]] if case.get("predicted_type") else []),
                "before_alert_details": case.get("predicted_details"),
                "after_pred_type": pred_type,
                "after_pred_types": pred_types,
                "after_alert_details": pred_details,
                "after_rule_ids": triggered_rids,
                "after_message_ids": msg_ids,
                "passed": not still_triggered,
            }
        )

    random_passed = True
    random_details = []
    for sample, res in zip(random_samples, random_results):
        snap_alert = (res.get("snapshot") or {}).get("alert") or {}
        after_pred = res.get("predicted_alert_type")
        raw_after_types = res.get("predicted_alert_types") or snap_alert.get("types") or ([after_pred] if after_pred else [])
        after_types = [str(x).strip() for x in raw_after_types if str(x).strip()]
        raw_base_types = sample.get("baseline_types")
        if raw_base_types is None:
            raw_base_types = [sample["baseline_pred"]] if sample.get("baseline_pred") else []
        baseline_types = [str(x).strip() for x in raw_base_types if str(x).strip()]
        after_details = res.get("predicted_alert_details") or snap_alert.get("details") or ""
        unchanged = (
            not bool(res.get("error"))
            and after_pred == sample["baseline_pred"]
            and set(after_types) == set(baseline_types)
        )
        if not unchanged:
            random_passed = False
        random_details.append(
            {
                "cid": sample["cid"],
                "day": sample["day"],
                "baseline_pred": sample["baseline_pred"],
                "baseline_types": baseline_types,
                "baseline_details": sample["baseline_details"],
                "after_pred": after_pred,
                "after_types": after_types,
                "after_alert_details": after_details,
                "after_rule_ids": snap_alert.get("rule_ids") or [],
                "passed": unchanged,
            }
        )

    return {
        "harmful_cases_checked": len(runnable_harmful),
        "harmful_cases_passed": harmful_passed,
        "harmful_details": harmful_details,
        "random_cases_checked": len(random_samples),
        "random_cases_passed": random_passed,
        "random_details": random_details,
        "all_passed": harmful_passed and random_passed,
    }


def _format_rework_error_history(rework_history: list[dict[str, Any]]) -> str:
    """将前序重试未通过的候选规则与具体错误过程格式化为结构化 JSON 供教师模型下一轮修正参考。"""
    if not rework_history:
        return "无（当前为第 1 次修改尝试）"
    failed_records = []
    for item in rework_history[-2:]:
        failed_harmful = [d for d in item.get("harmful_details", []) if not d.get("passed")]
        failed_random = [d for d in item.get("random_details", []) if not d.get("passed")]
        rec_entry: dict[str, Any] = {
            "attempt": item["attempt"],
            "proposed_content": item["proposed_content"],
            "diagnosis": item["diagnosis"],
        }
        if item.get("failure_reason"):
            rec_entry["failure_reason"] = item["failure_reason"]
        if failed_harmful:
            rec_entry["harmful_cases_still_falsely_triggered"] = failed_harmful
        if failed_random:
            rec_entry["random_cases_regressed"] = failed_random
        failed_records.append(rec_entry)
    return json.dumps(failed_records, ensure_ascii=False, separators=(",", ":"))


def _compact_rolling_input_for_teacher(rolling_in: dict[str, Any]) -> dict[str, Any]:
    """精简教师模型提示词中的学生输入上下文：剥离 evidence_message_ids 等冗余元数据以节省 Token。"""
    compacted: dict[str, Any] = {}
    for key in ("analysis_date", "previous_snapshot", "prior_alert_feedbacks"):
        if key in rolling_in and rolling_in[key] is not None:
            compacted[key] = rolling_in[key]
    raw_state = rolling_in.get("current_state")
    if isinstance(raw_state, dict):
        c_state: dict[str, Any] = {}
        if "temperature" in raw_state:
            c_state["temperature"] = raw_state["temperature"]
        if "as_of_date" in raw_state:
            c_state["as_of_date"] = raw_state["as_of_date"]
        if isinstance(raw_state.get("profile"), dict) and raw_state["profile"]:
            c_state["profile"] = [
                {"fact": v.get("fact", ""), "value": v.get("value", "")}
                for v in raw_state["profile"].values()
                if isinstance(v, dict)
            ]
        if isinstance(raw_state.get("applications"), dict) and raw_state["applications"]:
            c_state["applications"] = [
                {
                    ak: av
                    for ak, av in v.items()
                    if ak in ("project", "stage", "status", "current_status", "next_step", "owner") and av
                }
                for v in raw_state["applications"].values()
                if isinstance(v, dict)
            ]
        compacted["current_state"] = c_state
    raw_items = rolling_in.get("open_items")
    if isinstance(raw_items, list) and raw_items:
        compacted["open_items"] = [
            {
                ik: iv
                for ik, iv in item.items()
                if ik in ("id", "kind", "title", "owner", "due_at", "status", "progress", "application_id") and iv
            }
            for item in raw_items
            if isinstance(item, dict)
        ]
    if "messages" in rolling_in:
        compacted["messages"] = rolling_in["messages"]
    return compacted


def _compact_case_for_teacher(case: dict[str, Any]) -> dict[str, Any]:
    """组装去重瘦身后的单条误报案例供教师模型诊断（避免重复序列化消息体与空格缩进）。"""
    raw_rolling = case.get("initial_student_rolling_input")
    if isinstance(raw_rolling, dict):
        rolling_section = _compact_rolling_input_for_teacher(raw_rolling)
    else:
        rolling_section = {
            "day_summary": case.get("day_summary", ""),
            "messages": (case.get("day_full_chat_messages") or [])[:50],
        }
    cited_ids = [
        str(m.get("message_id"))
        for m in (case.get("cited_messages") or [])
        if isinstance(m, dict) and m.get("message_id")
    ] or (case.get("recalled_evidence_ids") or [])
    fp_out: dict[str, Any] = {
        "predicted_type": case.get("predicted_type"),
        "predicted_details": case.get("predicted_details"),
        "cited_message_ids": cited_ids,
    }
    if len(case.get("predicted_types") or []) > 1:
        fp_out["predicted_types"] = case["predicted_types"]
    if not isinstance(raw_rolling, dict) and case.get("cited_messages"):
        fp_out["cited_messages"] = case["cited_messages"]

    out: dict[str, Any] = {
        "customer_id": case["cid"],
        "date": case["day"],
        "supervisor_verdict": case.get("supervisor_verdict") or "误报",
    }
    if case.get("false_positive_reason"):
        out["false_positive_reason"] = case["false_positive_reason"]
    if case.get("supervisor_corrected_types"):
        out["supervisor_corrected_types"] = case["supervisor_corrected_types"]
    out["initial_student_rolling_input"] = rolling_section
    out["initial_student_tool_queries"] = {
        "queried_alert_types": case.get("queried_alert_types") or [],
        "recalled_evidence_message_ids": case.get("recalled_evidence_ids") or [],
    }
    out["initial_student_false_positive_output"] = fp_out
    return out


def _extract_teacher_usage(resp: Any) -> dict[str, int]:
    usage = getattr(resp, "usage_metadata", None) or {}
    if not usage:
        usage = (getattr(resp, "response_metadata", {}) or {}).get("token_usage", {})
    in_tokens = int(usage.get("input_tokens", usage.get("prompt_tokens")) or 0)
    out_tokens = int(usage.get("output_tokens", usage.get("completion_tokens")) or 0)
    tot_tokens = int(usage.get("total_tokens") or (in_tokens + out_tokens))
    cached_tokens = int(
        (usage.get("input_token_details") or {}).get("cache_read", 0)
        or (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        or 0
    )
    return {
        "input_tokens": in_tokens,
        "output_tokens": out_tokens,
        "total_tokens": tot_tokens,
        "cached_tokens": cached_tokens,
    }


def invoke_teacher_review(
    config: dict[str, Any],
    alert_type: str,
    rule_id: str,
    rule_content: str,
    rule_count: int,
    full_rules_yaml: str,
    harmful_cases: list[dict[str, Any]],
    attempt_no: int = 1,
    rework_history: list[dict[str, Any]] | None = None,
    preformatted_cases_json: str | None = None,
) -> dict[str, Any]:
    """调用教师模型（默认 qwen4-max, thinking_level='medium'）修改目标规则条例。"""
    t_cfg = config.get("teacher_model") or {}
    thresh_cfg = config.get("thresholds") or {}
    max_rework = max(1, int(thresh_cfg.get("max_rework_attempts", 3)))
    model_name = str(os.getenv("TEACHER_MODEL") or t_cfg.get("model_name") or DEFAULT_TEACHER_MODEL).strip()
    thinking_level = str(t_cfg.get("thinking_level") or "medium").strip()
    max_tokens = int(t_cfg.get("max_tokens", 8192))
    temperature = float(t_cfg.get("temperature", 0.2))
    sys_prompt = (
        str(t_cfg.get("system_prompt") or "")
        .strip()
        .replace("{max_rework_attempts}", str(max_rework))
        .replace("{rule_id}", str(rule_id))
    )
    user_tpl = str(t_cfg.get("user_prompt_template") or "").strip()

    harmful_cases_json = (
        preformatted_cases_json
        if preformatted_cases_json is not None
        else json.dumps(
            [_compact_case_for_teacher(c) for c in harmful_cases],
            ensure_ascii=False,
            separators=(",", ":"),
        )
    )

    fmt_kwargs = {
        "attempt_no": attempt_no,
        "max_rework_attempts": max_rework,
        "alert_type": alert_type,
        "rule_id": rule_id,
        "rule_content": rule_content,
        "rule_count": rule_count,
        "full_rules_yaml": full_rules_yaml,
        "harmful_cases_json": harmful_cases_json,
        "rework_error_history": _format_rework_error_history(rework_history or []),
    }
    user_prompt = user_tpl.format(**fmt_kwargs)

    api_key, _ = load_agent_env()
    base_url = load_agent_base_url()
    llm_kwargs: dict[str, Any] = {
        "api_key": api_key,
        "base_url": base_url,
        "model": model_name,
        "temperature": temperature,
        "timeout": DEFAULT_TIMEOUT,
        "max_retries": 0,
    }
    if max_tokens > 0:
        llm_kwargs["max_tokens"] = max_tokens
    lower_model = model_name.lower()
    if thinking_level:
        thinking_off = thinking_level.lower() in {"none", "off", "false", "0"}
        if "qwen" in lower_model:
            if thinking_off:
                llm_kwargs["extra_body"] = {"enable_thinking": False}
            else:
                llm_kwargs["extra_body"] = {"enable_thinking": True}
                llm_kwargs["reasoning_effort"] = thinking_level
        elif "deepseek" in lower_model:
            llm_kwargs["extra_body"] = {"enable_thinking": not thinking_off}
    llm = ChatOpenAI(**llm_kwargs)

    started = time.perf_counter()
    resp: Any = None
    transient_retries = 0
    access_denied_retries = 0
    while True:
        try:
            resp = llm.invoke([SystemMessage(content=sys_prompt), HumanMessage(content=user_prompt)])
            break
        except Exception as exc:
            if is_access_denied_error(exc):
                if access_denied_retries >= ACCESS_DENIED_MAX_RETRIES:
                    raise
                access_denied_retries += 1
                time.sleep(2 * access_denied_retries)
            elif is_transient_model_error(exc):
                if transient_retries >= 2:
                    raise
                transient_retries += 1
                time.sleep(2 * transient_retries)
            else:
                raise
    elapsed_seconds = round(time.perf_counter() - started, 3)
    raw_text = response_text(resp)
    usage_stats = _extract_teacher_usage(resp)
    usage_stats["elapsed_seconds"] = elapsed_seconds

    try:
        parsed = parse_json(raw_text)
    except Exception:
        parsed = {}

    raw_new = str(parsed.get("new_content") or "").strip()
    clean_new = re.sub(r"^-\s*\[[^\[\]]+\]\s*", "", raw_new).strip()
    diagnosis = str(parsed.get("diagnosis") or "").strip()
    return {
        "new_content": clean_new,
        "diagnosis": diagnosis,
        "usage": usage_stats,
    }


def rework_rule_by_hook(
    rule_id: str,
    db_path: Path | str | None = None,
    yaml_path: Path | str = DEFAULT_YAML_PATH,
    config_path: Path | str = DEFAULT_CONFIG_PATH,
) -> dict[str, Any] | None:
    """对单条 count 达到触发阈值的规则执行教师修改与最多 max_rework_attempts (默认 3) 次沙盒重试。"""
    with _HOOK_LOCK:
        if rule_id in _ACTIVE_HOOK_RULES:
            return None
        _ACTIVE_HOOK_RULES.add(rule_id)

    try:
        config = load_patrol_config(config_path)
        init_patrol_table(db_path)

        t_cfg = config.get("thresholds") or {}
        v_cfg = config.get("verification") or {}
        max_rework = max(1, int(t_cfg.get("max_rework_attempts", 3)))
        max_harmful_cases = int(t_cfg.get("max_harmful_cases", 5))
        max_rule_chars = int(t_cfg.get("max_rule_chars", 100))
        reset_count = int(t_cfg.get("reset_count", 0))
        random_count = int(v_cfg.get("random_sample_count", 2))
        seed = int(v_cfg.get("random_seed", 42))

        with connect_db(db_path, read_only=True) as con:
            rule_row = con.execute(
                """
                SELECT rule_id, alert_type, content, COALESCE(count, 0), COALESCE(source_cust_ids, '[]')
                FROM playbook_rules_ledger
                WHERE rule_id = %s
                """,
                [str(rule_id)],
            ).fetchone()
            if not rule_row:
                return None
            active_rule_rows = con.execute(
                "SELECT rule_id, alert_type, content FROM playbook_rules_ledger ORDER BY rowid"
            ).fetchall()

        rid, atype, old_content, trig_cnt, src_cids_str = (
            str(rule_row[0]),
            str(rule_row[1]),
            str(rule_row[2]),
            int(rule_row[3]),
            str(rule_row[4]),
        )
        full_rules_yaml = _render_rules_yaml_str(active_rule_rows)
        harmful_cases = load_harmful_cases_for_rule(
            rid, atype, src_cids_str, db_path=db_path, max_cases=max_harmful_cases
        )
        preformatted_cases_json = json.dumps(
            [_compact_case_for_teacher(c) for c in harmful_cases],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        runnable_harmful = [c for c in harmful_cases if c.get("state_before")]
        exclude_keys = {(c["cid"], c["day"]) for c in runnable_harmful}
        preloaded_random_samples = load_random_verification_slices(
            exclude_keys, limit=random_count, seed=seed, db_path=db_path
        )
        needed_cids = sorted({c["cid"] for c in runnable_harmful} | {s["cid"] for s in preloaded_random_samples})
        preloaded_samples_map: dict[str, dict[str, Any]] = {}
        for cid in needed_cids:
            pl = load_customer_payload(cid, db_path=db_path)
            if pl:
                preloaded_samples_map[cid] = pl

        rework_history: list[dict[str, Any]] = []
        seen_candidates: set[str] = set()
        applied_rec: dict[str, Any] | None = None
        total_teacher_usage = {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "cached_tokens": 0,
            "elapsed_seconds": 0.0,
        }

        for attempt in range(1, max_rework + 1):
            review_out = invoke_teacher_review(
                config=config,
                alert_type=atype,
                rule_id=rid,
                rule_content=old_content,
                rule_count=trig_cnt,
                full_rules_yaml=full_rules_yaml,
                harmful_cases=harmful_cases,
                attempt_no=attempt,
                rework_history=rework_history,
                preformatted_cases_json=preformatted_cases_json,
            )
            u = review_out.get("usage") or {}
            for tk in ("input_tokens", "output_tokens", "total_tokens", "cached_tokens"):
                total_teacher_usage[tk] += int(u.get(tk) or 0)
            total_teacher_usage["elapsed_seconds"] = round(
                float(total_teacher_usage["elapsed_seconds"]) + float(u.get("elapsed_seconds") or 0.0),
                3,
            )

            cand_content = review_out["new_content"] or old_content
            diagnosis = review_out["diagnosis"]

            skip_reason = ""
            if not review_out["new_content"] or cand_content == old_content:
                skip_reason = "未生成有效新规则（空输出或与原规则完全一致），跳过沙盒验证"
            elif max_rule_chars > 0 and len(cand_content) > max_rule_chars:
                skip_reason = f"候选规则字数超限（{len(cand_content)} > {max_rule_chars} 字），跳过沙盒验证"
            elif cand_content in seen_candidates:
                skip_reason = "候选规则与前序已验证失败的规则完全一致，跳过重复沙盒验证"
            seen_candidates.add(cand_content)

            if skip_reason:
                ver_res = {
                    "harmful_cases_checked": 0,
                    "harmful_cases_passed": False,
                    "harmful_details": [],
                    "random_cases_checked": 0,
                    "random_cases_passed": False,
                    "random_details": [],
                    "all_passed": False,
                    "failure_reason": skip_reason,
                }
            else:
                sandbox_yaml = _render_sandbox_yaml(active_rule_rows, rid, cand_content)
                try:
                    ver_res = verify_candidate_yaml(
                        db_path,
                        sandbox_yaml,
                        rid,
                        atype,
                        harmful_cases,
                        config,
                        preloaded_random_samples=preloaded_random_samples,
                        preloaded_samples_map=preloaded_samples_map,
                    )
                finally:
                    sandbox_yaml.unlink(missing_ok=True)

            rec = {
                "attempt": attempt,
                "proposed_content": cand_content,
                "diagnosis": diagnosis,
                "all_passed": ver_res["all_passed"],
                "harmful_details": ver_res["harmful_details"],
                "random_details": ver_res["random_details"],
                **({"failure_reason": skip_reason} if skip_reason else {}),
                "verification": ver_res,
            }
            rework_history.append(rec)

            if ver_res["all_passed"]:
                applied_rec = rec
                break

        if applied_rec is not None:
            new_content = applied_rec["proposed_content"]
            diagnosis = applied_rec["diagnosis"]
            ver_res = applied_rec["verification"]
            final_status = "APPLIED"
            with connect_db(db_path) as con:
                con.execute(
                    "UPDATE playbook_rules_ledger SET content = %s, count = %s, source_cust_ids = '[]' WHERE rule_id = %s",
                    [new_content, reset_count, rid],
                )
            render_yaml_from_db(db_path, yaml_path)
        else:
            last_rec = rework_history[-1] if rework_history else None
            new_content = last_rec["proposed_content"] if last_rec else ""
            diagnosis = last_rec["diagnosis"] if last_rec else ""
            ver_res = last_rec["verification"] if last_rec else {
                "harmful_cases_checked": 0,
                "harmful_cases_passed": False,
                "random_cases_checked": 0,
                "random_cases_passed": False,
                "all_passed": False,
            }
            final_status = "REJECTED_ROLLED_BACK"
            with connect_db(db_path) as con:
                con.execute(
                    "UPDATE playbook_rules_ledger SET count = %s, source_cust_ids = '[]' WHERE rule_id = %s",
                    [reset_count, rid],
                )

        clean_history = [
            {
                "attempt": h["attempt"],
                "proposed_content": h["proposed_content"],
                "diagnosis": h["diagnosis"],
                "all_passed": h["all_passed"],
                "harmful_details": h["harmful_details"],
                "random_details": h["random_details"],
                **({"failure_reason": h["failure_reason"]} if h.get("failure_reason") else {}),
            }
            for h in rework_history
        ]

        patrol_id = f"hook_{rid}_{uuid.uuid4().hex[:6]}"
        now_str = datetime.now(SHANGHAI).isoformat(timespec="seconds")

        with connect_db(db_path) as con:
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
                    len(rework_history),
                    old_content,
                    new_content,
                    diagnosis,
                    json.dumps(clean_history, ensure_ascii=False),
                    final_status,
                    now_str,
                ],
            )

        print(
            f"[Rule Hook] rule_id={rid}, status={final_status}, attempts={len(rework_history)}, "
            f"cases={len(harmful_cases)}, teacher_tokens={total_teacher_usage['total_tokens']} "
            f"(in={total_teacher_usage['input_tokens']}, cached={total_teacher_usage['cached_tokens']}, "
            f"out={total_teacher_usage['output_tokens']}), elapsed={total_teacher_usage['elapsed_seconds']}s",
            flush=True,
        )

        return {
            "patrol_id": patrol_id,
            "rule_id": rid,
            "alert_type": atype,
            "trigger_count": trig_cnt,
            "attempts_used": len(rework_history),
            "rework_history": clean_history,
            "old_content": old_content,
            "new_content": new_content,
            "diagnosis": diagnosis,
            "verification": ver_res,
            "teacher_usage": total_teacher_usage,
            "final_status": final_status,
        }
    finally:
        with _HOOK_LOCK:
            _ACTIVE_HOOK_RULES.discard(rule_id)


def trigger_rule_rework_hook(
    rule_ids: list[str],
    db_path: Path | str | None = None,
    yaml_path: Path | str = DEFAULT_YAML_PATH,
    config_path: Path | str = DEFAULT_CONFIG_PATH,
    async_mode: bool = True,
) -> list[dict[str, Any]]:
    """当规则 count 达到触发阈值（默认 -3）时启动 Hook 执行规则修改与沙盒重试。"""
    targets = [str(r).strip() for r in rule_ids if str(r).strip()]
    if not targets:
        return []

    def _worker() -> list[dict[str, Any]]:
        reports: list[dict[str, Any]] = []
        for rid in targets:
            try:
                rep = rework_rule_by_hook(rid, db_path=db_path, yaml_path=yaml_path, config_path=config_path)
                if rep:
                    reports.append(rep)
            except Exception as exc:
                print(f"[Rule Hook] 规则 {rid} 修改异常: {exc}", flush=True)
        return reports

    if async_mode:
        threading.Thread(target=_worker, daemon=True, name=f"rule-hook-{'-'.join(targets)}").start()
        return []
    return _worker()


def run_patrol_once(
    db_path: Path | str | None = None,
    yaml_path: Path | str = DEFAULT_YAML_PATH,
    config_path: Path | str = DEFAULT_CONFIG_PATH,
) -> dict[str, Any]:
    """扫描所有 count <= trigger_count 的生效规则并同步执行教师修改 Hook。"""
    config = load_patrol_config(config_path)
    init_patrol_table(db_path)
    trig_thresh = int((config.get("thresholds") or {}).get("trigger_count", -3))

    with connect_db(db_path, read_only=True) as con:
        active_rules = con.execute(
            "SELECT rule_id, COALESCE(count, 0) FROM playbook_rules_ledger ORDER BY rowid"
        ).fetchall()

    triggered_ids = [str(r[0]) for r in active_rules if int(r[1]) <= trig_thresh]
    actions_report = trigger_rule_rework_hook(
        triggered_ids, db_path=db_path, yaml_path=yaml_path, config_path=config_path, async_mode=False
    )
    return {
        "checked_active_rules": len(active_rules),
        "triggered_actions_count": len(actions_report),
        "actions": actions_report,
    }

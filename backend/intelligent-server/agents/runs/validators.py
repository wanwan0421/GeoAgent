from __future__ import annotations

from typing import Any, Dict, Iterable


class ValidationFailure(ValueError):
    def __init__(self, artifact: str, issues: Iterable[str]):
        self.artifact = artifact
        self.issues = list(issues)
        super().__init__(f"{artifact} validation failed: {'; '.join(self.issues)}")

# 验证任务规范是否符合预期的结构和字段要求
def validate_task_spec(value: Dict[str, Any]) -> None:
    issues = []
    if not isinstance(value, dict):
        issues.append("必须是对象")
    else:
        fields = (
            "Domain",
            "Target_object",
            "Spatial_scope",
            "Temporal_scope",
            "Resolution_requirements",
        )
        for key in fields:
            if key not in value:
                issues.append(f"缺少字段：{key}")
            elif not isinstance(value[key], str):
                issues.append(f"{key} 必须是字符串")
        for key in ("Domain", "Target_object"):
            if not isinstance(value.get(key), str) or not value[key].strip():
                issues.append(f"必填字段为空：{key}")
    if issues:
        raise ValidationFailure("task_spec", issues)

# 验证推荐模型是否符合预期的结构和字段要求，并检查其是否与检索到的候选模型匹配
def validate_recommended_model(value: Dict[str, Any], tool_results: Dict[str, Any]) -> None:
    if not isinstance(value, dict):
        raise ValidationFailure("recommended_model", ["必须是对象"])
    md5 = str(value.get("md5") or "").strip()
    name = str(value.get("name") or "").strip()
    workflow = value.get("workflow")
    candidates = (tool_results.get("search_relevant_models") or {}).get("models") or []
    candidate_md5s = {str(item.get("modelMd5") or "") for item in candidates if isinstance(item, dict)}
    issues = []
    if not name:
        issues.append("缺少模型名称")
    if not md5:
        issues.append("缺少模型 MD5")
    if md5 and md5 not in candidate_md5s:
        issues.append("模型 MD5 不在本次运行的检索证据中")
    if not isinstance(workflow, list) or not workflow:
        issues.append("缺少模型工作流详情")
    elif not extract_workflow_shape(workflow):
        issues.append("模型工作流中没有有效的状态、事件和输入")
    if issues:
        raise ValidationFailure("recommended_model", issues)


def extract_workflow_shape(workflow: list[Any]) -> bool:
    for state in workflow:
        if not isinstance(state, dict) or not str(state.get("stateName") or "").strip():
            continue
        for event in state.get("events") or []:
            if not isinstance(event, dict) or not str(event.get("eventName") or "").strip():
                continue
            if any(isinstance(item, dict) and str(item.get("name") or "").strip() for item in event.get("inputs") or []):
                return True
    return False

# 验证模型契约是否符合预期的结构和字段要求，并检查其是否与工作流输入匹配
def validate_model_contract(contract: Dict[str, Any], workflow_inputs: list[Dict[str, Any]]) -> None:
    slots = contract.get("Required_slots") if isinstance(contract, dict) else None
    if not isinstance(slots, list):
        raise ValidationFailure("model_contract", ["Required_slots 必须是数组"])
    expected = {str(item.get("slot_id") or "") for item in workflow_inputs}
    actual = {str(item.get("Slot_id") or "") for item in slots if isinstance(item, dict)}
    issues = []
    if not expected:
        issues.append("所选模型没有工作流输入槽位")
    if "" in actual:
        issues.append("每个槽位都必须具有确定性的 Slot_id")
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing:
        issues.append(f"缺少槽位：{', '.join(missing)}")
    if extra:
        issues.append(f"出现额外槽位：{', '.join(extra)}")
    if len(actual) != len(slots):
        issues.append("存在重复的 Slot_id")
    expected_by_id = {str(item.get("slot_id") or ""): item for item in workflow_inputs}
    for slot in slots:
        if not isinstance(slot, dict):
            issues.append("every slot must be an object")
            continue
        expected_slot = expected_by_id.get(str(slot.get("Slot_id") or ""))
        if not expected_slot:
            continue
        exact_fields = {
            "State_name": str(expected_slot.get("state_name") or ""),
            "Event_name": str(expected_slot.get("event_name") or ""),
            "Input_index": int(expected_slot.get("input_index") or 0),
            "Input_name": str(expected_slot.get("name") or ""),
            "Required": bool(expected_slot.get("required", True)),
        }
        for key, expected_value in exact_fields.items():
            if slot.get(key) != expected_value:
                issues.append(f"slot {slot.get('Slot_id')} has invalid {key}")
    if issues:
        raise ValidationFailure("model_contract", issues)


def validate_data_profile(profile: Dict[str, Any]) -> None:
    issues = []
    if not isinstance(profile, dict) or not profile:
        issues.append("profile must be a non-empty object")
    if isinstance(profile, dict) and not (profile.get("Form") or profile.get("data_sources")):
        issues.append("profile has neither Form nor data_sources")
    if issues:
        raise ValidationFailure("data_profile", issues)


def validate_alignment(result: Dict[str, Any], status: str) -> None:
    issues = []
    if status not in {"matched", "partial", "mismatch"}:
        issues.append(f"invalid alignment status: {status}")
    if not isinstance(result, dict):
        issues.append("alignment result must be an object")
    else:
        for key in ("overall_score", "go_no_go", "can_run_now"):
            if key not in result:
                issues.append(f"missing field: {key}")
    if issues:
        raise ValidationFailure("alignment", issues)

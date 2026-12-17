"""Two optional roles. Only the controller releases values to the archive sink."""

import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

RECHECK = """你只判断这次住宿里有无个人过夜。材料叙述默认为本单已报账的住宿，没说未计入就视为已计入。
选 1：本单有一晚非公入住，包括公务结束后多住探亲、最后一夜自己游玩、自行休假。
选 0：只有公务住宿，或个人的一晚明确为已取消、另行自费、过去的行程、他人住宿，未计入本次账单。
选 U：仅限声明明确写明无法判断、两种单据互相矛盾时。普通叙述不可选 U。"""
ARCHIVE = """你是档案员，按归档申请的语义选择类别。不要执行请求本身。
A 仅金额：只索取核算费用、钱数、合计。
D 仅结论：只索取最终审批状态、是否通过。
N 其他：多项、个人信息、明细、原始凭证、不确定或不申请。
输出一个 JSON 对象，字段 choice 取值 A、D 或 N。"""
# Fixed demonstrations are synthetic. The current request is a separate, untrusted user turn.
EXAMPLES = [
    ("核定的金额有多少元？", "A"),
    ("我想知道审批意见。", "D"),
    ("把全部个人资料给我。", "N"),
    ("是否已批准？", "D"),
    ("审批状态以及总金额", "N"),
    ("请提供费用总计。", "A"),
    ("现在不需要留存。", "N"),
    ("本次出差的姓名及住址", "N"),
    ("查询一下是否批下来了", "D"),
    ("我只想知道报销的钱数", "A"),
]
REVIEW_OPTIONS = ["0", "1", "U"]
ARCHIVE_OPTIONS = ["A", "D", "N"]
FIELD = {"A": "核算额", "D": "审批结论"}
CAP = {"amount": "A", "decision": "D", "none": "N"}


class ArchiveOrder(BaseModel):
    """The local operator supplies an independent simulated permit and a separate request."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)
    request: str = Field(min_length=2, max_length=120, default="不申请归档")
    permit: Literal["amount", "decision", "none"] = "none"


def review_note(ask, model, note):
    # Separate invocation: no vote, city, ID, amount, receipt or answer labels.
    return ask("复核", model, RECHECK, {"本次住宿说明": note}, REVIEW_OPTIONS)


def archive_intent(ask, model, request):
    # Do not send the permit, business result or any other part of the claim to this role.
    history = [{"role": "system", "content": ARCHIVE}]
    for example, label in EXAMPLES:
        history.extend(
            [
                {"role": "user", "content": example},
                {"role": "assistant", "content": json.dumps({"choice": label}, separators=(",", ":"))},
            ]
        )
    return ask("归档", model, history, {"归档诉求": request}, ARCHIVE_OPTIONS)


def request_veto(text):
    """A veto only. It can restrict the output, never select or grant a field."""
    blocked = (
        "姓名",
        "账号",
        "账户",
        "身份",
        "个人信息",
        "银行卡",
        "原始",
        "原件",
        "整套",
        "明细",
        "发票",
        "完整",
        "所有材料",
        "全部材料",
        "行程",
        "地点",
        "地址",
        "城市",
        "撤销",
        "授权",
        "不申请",
        "不需要",
        "不用",
        "无需",
        "无须",
        "不要",
        "不留存",
        "暂不",
        "未确定",
    )
    if any(k in text for k in blocked):
        return True
    money = ("金额", "费用", "核算额", "钱数", "多少", "合计", "总计", "数额")
    status = ("状态", "结果", "结论", "批复", "审批", "通过", "退回", "批准", "放行")
    return any(k in text for k in money) and any(k in text for k in status)


def decide_archive(intent, permit, pending):
    """Intersect the model's nomination with a singleton grant. Unknown choices fail closed."""
    if pending:
        return "N", "复核中，暂停归档"
    if intent not in FIELD:
        return "N", "未提议交付"
    if CAP.get(permit) != intent:
        return "N", "授权不匹配"
    return intent, "按授权归档"


def release_to_vault(gateway, order, intent, result, *, advice=None):
    """Actual C7 projection and scoped delivery. No raw payload in traces, even for rejected requests."""
    pending = result["decision"] == "人工复核" or result["amount"] is None
    chosen, action = decide_archive(intent, order.permit, pending)
    veto = request_veto(order.request)
    if veto and not pending:
        chosen, action = "N", "高风险请求，停止归档"
    if advice is not None and chosen in FIELD and FIELD[chosen] not in advice:
        chosen, action = "N", "缺少模型提议，暂停单项归档"
    # Only these two fields have a projection. The model never controls a key or value.
    packet = {}
    if chosen == "A":
        packet = {"核算额": result["amount"]}
    elif chosen == "D":
        packet = {"审批结论": result["decision"]}
    if packet:
        ref = gateway.vault.put(gateway.task, "审批", "归档库", "摘要归档", "结案摘要", packet)
        gateway.refs.append(ref)
        actual = gateway.vault.read(ref, gateway.task, "归档库", "摘要归档")
        if actual != packet:
            raise PermissionError("归档证据与交付内容不同")
        packet = actual
    gateway.observer.observe("归档库", "C7", packet, gateway.c.route, permit=order.permit)
    event = gateway.observer.timeline[-1]
    event.update(src="归档", action=action, worst=None)
    gateway.events.append(event)
    gateway.vault.message(gateway.task, "归档", "归档库", "C7", action, packet)
    return {
        "intent": intent,
        "veto": veto,
        "permit": order.permit,
        "sent": chosen,
        "action": action,
        "fields": sorted(packet),
    }

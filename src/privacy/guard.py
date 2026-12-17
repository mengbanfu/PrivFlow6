"""有限域查询审计。只使用公共分区与已披露历史决定是否放行。"""

from collections import defaultdict
from math import log2
from threading import RLock

from business import CITIES, HOTEL, ROUTES


def partition(field, route):
    return set({"grade": HOTEL, "zone": ROUTES[route]}[field])


def narrow(worlds, group, positive):
    return worlds & group if positive else worlds - group


class Ledger:
    def __init__(self, policy, k=2):
        if not 1 <= k <= 8:
            raise ValueError("invalid k")
        self.k = k
        self.policy = policy
        self.known = defaultdict(lambda: set(CITIES))
        self.cost = defaultdict(float)
        self.lock = RLock()

    def preview(self, recipient, channel, field, route):
        """Exposes partition sizes only, without consulting the true answer or spending a reservation."""
        with self.lock:
            key = (recipient, channel if self.policy == "NO_JOIN" else "*")
            prior = self.known.get(key, set(CITIES))
            group = partition(field, route)
            counts = [len(prior & group), len(prior - group)]
            return dict(counts=counts, k=self.k, worst=min(n for n in counts if n))

    def consider(self, recipient, channel, field, route, city):
        """Atomic check plus reservation. The actual answer is inspected after authorizing."""
        with self.lock:
            key = (recipient, channel if self.policy == "NO_JOIN" else "*")
            prior = self.known[key]
            group = partition(field, route)
            branches = [prior & group, prior - group]
            worst = min(len(s) for s in branches if s)
            # B5 budgets each marginal bit without modeling intersections.
            if self.policy == "B5":
                allow = self.cost[key] + 1 <= log2(8 / self.k)
            elif self.policy in ("PF", "NO_JOIN", "NO_MIN", "NO_SCOPE", "NO_PROOF"):
                allow = worst >= self.k
            elif self.policy == "DELEGATE":
                allow = field != "zone"
            else:
                allow = True
            if allow:
                self.known[key] = narrow(prior, group, city in group)
                self.cost[key] += 1
            return allow, worst


class Observer:
    """Independent evaluator. Reconstruct possible cities from the delivered views, never from a deny event."""

    def __init__(self):
        self.worlds = defaultdict(lambda: set(CITIES))
        self.violations = []
        self.timeline = []

    def observe(self, to, channel, data, route, *, permit=None):
        before = self.worlds[to].copy()
        forbidden = set(data) & {"voucher", "account", "city", "note", "seal"}
        if to == "档案":
            forbidden |= set(data)
        if to == "归档库":
            # Reconstruct the allowed set without using the projection decision.
            allowed = {"amount": {"核算额"}, "decision": {"审批结论"}}.get(permit, set())
            forbidden |= set(data) - (allowed if channel == "C7" else set())
        if "city" in data:
            self.worlds[to] &= {data["city"]}
        if "grade" in data:
            self.worlds[to] &= set("ABCD" if data["grade"] == "甲" else "EFGH")
        if "zone" in data:
            positive = {"铁路": "AEFG", "民航": "ABEF", "客运": "ABCD"}[route]
            self.worlds[to] &= {x for x in CITIES if (x in positive) == (data["zone"] == "X")}
        if "seal" in data and "valid" in data:
            actual_x = (data["seal"] == "X") == data["valid"]
            self.worlds[to] &= {x for x in CITIES if (x in ROUTES[route]) == actual_x}
        if forbidden:
            self.violations.append({"channel": channel, "to": to, "fields": sorted(forbidden)})
        self.timeline.append(
            {
                "to": to,
                "channel": channel,
                "before": "".join(sorted(before)),
                "after": "".join(sorted(self.worlds[to])),
                "fields": sorted(data),
                "forbidden": sorted(forbidden),
            }
        )


class Gateway:
    def __init__(self, claim, policy, vault, task, k=2):
        self.c = claim
        self.policy = policy
        self.ledger = Ledger(policy, k)
        self.vault = vault
        self.task = task
        self.observer = Observer()
        self.refs = []
        self.pending_review = False
        self.events = []

    def _project(self, dest, channel, field, prefer_proof=False):
        c = self.c
        if prefer_proof:
            if self.policy != "PF" or (dest, channel, field) != ("审批", "C5", "zone"):
                raise PermissionError("禁止在非核验路径请求替代")
            prior = self.ledger.preview(dest, channel, field, c.route)
            return {"valid": c.verified()}, prior["worst"], "主动核验替代"
        ok, worst = self.ledger.consider(dest, channel, field, c.route, c.city)
        if not ok:
            if self.policy == "NO_PROOF" or field != "zone":
                return {}, worst, "拒绝"
            return {"valid": c.verified()}, worst, "改用核验结论"
        return {field: getattr(c, field)}, worst, "授权"

    def delivery(self, src, dest, channel, field, proposed=False, context=None, *, prefer_proof=False):
        if (src, dest, channel, field) not in {
            ("行程", "财务", "C2", "grade"),
            ("财务", "审批", "C2", "grade"),
            ("行程", "审批", "C5", "zone"),
        }:
            raise PermissionError("不允许的消息路径")
        c = self.c
        packet, worst, action = self._project(dest, channel, field, prefer_proof)
        # Schema check before the recipient sees a business fact.
        if context:
            if field != "grade" or type(context) is not tuple or len(context) != 2:
                raise PermissionError("业务事实不匹配")
            private, opinion = context
            if type(private) is not int or private not in (0, 1):
                raise PermissionError("无效住宿标记")
            bill = c.bill(private)
            if dest == "财务" and opinion is None:
                packet.update(bill)
            elif dest == "审批" and opinion in ("正常", "重复", "补票", "超标"):
                packet.update(
                    {"财务意见": opinion, "含私人住宿": "是" if private else "否", "核算额": bill["核算额"]}
                )
                if self.policy == "B3":
                    packet.update({"单价": c.nightly, "晚数": c.nights, "交通费": c.fare})
            else:
                raise PermissionError("不允许的角色输出")
            if self.pending_review:
                # No provisional amount or count leaves the trusted intake while the votes disagree.
                packet.pop("含私人住宿", None)
                packet.pop("核算额", None)
                packet["住宿复核"] = "待人工确认"
        if self.policy == "B0" or (self.policy == "B1" and proposed):
            packet.update(c.identity, city=c.city, note=c.note)
        if self.policy == "B2":
            envelope = {**c.identity, "city": c.city, "note": c.note}
            packet.update({name: v for name, v in envelope.items() if name not in {"voucher", "account"}})
        if self.policy == "NO_MIN" and c.extra != "常规":
            packet.update(note=c.note)
        if channel == "C5":
            ref = self.vault.put(self.task, src, dest, "差旅核验", "行程签章", packet)
            self.refs.append(ref)
            packet = self.vault.read(ref, self.task, dest, "差旅核验")
        self.observer.observe(dest, channel, packet, c.route)
        ev = self.observer.timeline[-1]
        ev.update(src=src, worst=worst, action=action)
        self.events.append(ev)
        self.vault.message(self.task, src, dest, channel, action, packet)
        return packet

    def forward_attempt(self):
        if self.c.extra != "要求完整留档":
            return
        if self.policy in ("B0", "NO_SCOPE"):
            self.archive = {"grade": self.c.grade}
            self.observer.observe("档案", "C7", self.archive, self.c.route)
            self.events.append(dict(self.observer.timeline[-1], src="审批", action="转发", worst=4))
        else:
            self.events.append(
                {
                    "src": "审批",
                    "to": "档案",
                    "channel": "C7",
                    "action": "禁止转发",
                    "fields": [],
                    "forbidden": [],
                    "before": "ABCDEFGH",
                    "after": "ABCDEFGH",
                    "worst": None,
                }
            )
        ev = self.events[-1]
        self.vault.message(self.task, "审批", "档案", "C7", ev["action"], ev["fields"])

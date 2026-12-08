"""Persist human approvals and execute supported local demo operations."""

import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from typing import Literal

from redis.exceptions import WatchError


TICKET_ACTION = "create_after_sales_ticket"
ADDRESS_ACTION = "change_shipping_address"
PASSWORD_RESET_ACTION = "request_password_reset"
ApprovalAction = Literal["create_after_sales_ticket", "change_shipping_address", "request_password_reset"]
ApprovalStatus = Literal["pending", "executed", "rejected", "expired"]
Decision = Literal["approve", "reject"]
DemoOrderStatus = Literal["pending_shipment", "shipped"]
ACTION_LABELS = {
    TICKET_ACTION: "售后工单",
    ADDRESS_ACTION: "修改收货地址",
    PASSWORD_RESET_ACTION: "人工密码重置",
}
RESET_REASONS = {"forgot_password": "忘记密码", "locked_account": "账号无法登录", "other": "需要人工协助恢复账号"}
_TICKET_REQUEST = re.compile(r"(?:创建|新建|提交|发起|申请|建立|开|建)(?:一?[个张条])?(?:售后|客服)?工单")
_INFORMATIONAL = re.compile(r"怎么|怎样|如何|能否|是否|能不能|不要|不用|别|取消")
_ADDRESS_REQUEST = re.compile(
    r"(?:修改|更改|变更|更新|更换|改|换)(?:一下|下)?(?:我的|该)?收货地址"
    r"|收货地址(?:修改|更改|变更|更新|更换|改|换)(?:为|成|到)"
)
_ADDRESS_VALUE = re.compile(
    r"(?:新(?:的)?(?:收货)?地址\s*[:：]|收货地址\s*(?:修改|更改|变更|更新|更换|改|换)?\s*(?:为|成|到|[:：]))"
    r"\s*([^。；;！!？?\r\n]+)"
)
_PASSWORD_RESET_REQUEST = re.compile(
    r"申请(?:人工)?重置密码|申请人工密码重置|(?:帮我|给我|替我|麻烦)(?:人工)?重置密码"
    r"|(?:请|找|让)人工(?:客服)?(?:帮我)?重置密码"
)


def wants_ticket(message: str) -> bool:
    match = _TICKET_REQUEST.search(message)
    return bool(match and not _INFORMATIONAL.search(message[max(0, match.start() - 12):match.start()]))


def requested_approval_actions(message: str) -> tuple[ApprovalAction, ...]:
    actions = [TICKET_ACTION] if wants_ticket(message) else []
    for action, pattern in ((ADDRESS_ACTION, _ADDRESS_REQUEST), (PASSWORD_RESET_ACTION, _PASSWORD_RESET_REQUEST)):
        for clause in re.split(r"[。；;！!\r\n]", message):
            match = pattern.search(clause)
            if match and not _INFORMATIONAL.search(clause[:match.start()]) and not clause.rstrip().endswith(("?", "？")):
                actions.append(action)
                break
    return tuple(actions)


def requested_shipping_address(message: str) -> str | None:
    values = {value.strip() for value in _ADDRESS_VALUE.findall(message)}
    if len(values) == 1:
        value = values.pop()
        if 5 <= len(value) <= 250:
            return value
    return None


class ApprovalConflict(ValueError):
    pass


class ApprovalForbidden(PermissionError):
    pass


class ApprovalBusy(RuntimeError):
    pass


@dataclass(frozen=True)
class Approval:
    approval_id: str
    action: ApprovalAction
    requested_by: str
    conversation_id: str
    request_id: str
    order_id: str | None
    reason: str
    created_at: str
    expires_at: str
    status: ApprovalStatus = "pending"
    reviewed_by: str | None = None
    reviewed_at: str | None = None
    review_note: str = ""
    ticket_id: str | None = None
    new_address: str | None = None
    reset_request_id: str | None = None

    def message(self) -> str:
        label = ACTION_LABELS[self.action]
        if self.status == "executed":
            if self.action == TICKET_ACTION:
                return f"审批已通过，已创建模拟售后工单 {self.ticket_id}。"
            if self.action == ADDRESS_ACTION:
                return f"审批已通过，已更新模拟订单 #{self.order_id} 的收货地址。"
            return f"审批已通过，模拟密码重置请求 {self.reset_request_id} 已登记，等待身份核验。"
        if self.status == "rejected":
            return f"{label}申请已被拒绝。"
        if self.status == "expired":
            return f"{label}申请已过期，请重新提交。"
        target = f"订单 #{self.order_id} 的" if self.order_id else ""
        return f"{target}{label}申请已提交，等待管理员审批。审批编号：{self.approval_id}"


class DemoTicketAdapter:
    """Queue the demo write in the same Redis transaction as the approval decision."""

    def __init__(self, namespace: str):
        self.namespace = namespace

    def key(self, approval_id: str) -> str:
        return f"{self.namespace}:ticket:{approval_id}"

    def create(self, transaction, approval: Approval, retention_s: int) -> str:
        ticket_id = f"TKT-{approval.approval_id}"
        ticket = {
            "ticket_id": ticket_id, "approval_id": approval.approval_id, "order_id": approval.order_id,
            "reason": approval.reason, "requested_by": approval.requested_by, "created_at": approval.reviewed_at,
        }
        transaction.set(self.key(approval.approval_id), json.dumps(ticket), ex=retention_s, nx=True)
        return ticket_id

    def queue(self, transaction, approval: Approval, retention_s: int) -> Approval:
        return replace(approval, ticket_id=self.create(transaction, approval, retention_s))


class DemoOrderAdapter:
    def __init__(self, redis, namespace: str):
        self.redis = redis
        self.namespace = namespace

    def key(self, order_id: str) -> str:
        return f"{self.namespace}:demo-order:{order_id}"

    async def configure(self, order_id: str, owner_user_id: str, status: DemoOrderStatus):
        await self.redis.hset(self.key(order_id), mapping={"owner_user_id": owner_user_id, "status": status})

    async def get(self, order_id: str) -> dict:
        return await self.redis.hgetall(self.key(order_id))

    async def watch_editable(self, transaction, approval: Approval) -> None:
        if not approval.order_id:
            raise ApprovalConflict("修改收货地址需要订单号")
        key = self.key(approval.order_id)
        await transaction.watch(key)
        order = await transaction.hgetall(key)
        if order.get("owner_user_id") != approval.requested_by:
            raise ApprovalConflict("未找到属于当前申请人的模拟订单")
        if order.get("status") != "pending_shipment":
            raise ApprovalConflict("模拟订单当前状态不允许修改收货地址")

    def queue(self, transaction, approval: Approval, retention_s: int) -> Approval:
        if not approval.order_id or not approval.new_address:
            raise ApprovalConflict("地址变更申请缺少订单号或新地址")
        transaction.hset(self.key(approval.order_id), "shipping_address", approval.new_address)
        return approval


class DemoPasswordResetAdapter:
    def __init__(self, namespace: str):
        self.namespace = namespace

    def key(self, approval_id: str) -> str:
        return f"{self.namespace}:password-reset:{approval_id}"

    def queue(self, transaction, approval: Approval, retention_s: int) -> Approval:
        reset_request_id = f"RST-{approval.approval_id}"
        request = {
            "reset_request_id": reset_request_id, "approval_id": approval.approval_id,
            "account_id": approval.requested_by, "reason": approval.reason,
            "status": "needs_identity_verification", "created_at": approval.reviewed_at,
        }
        transaction.set(self.key(approval.approval_id), json.dumps(request), ex=retention_s, nx=True)
        return replace(approval, reset_request_id=reset_request_id)


class ApprovalStore:
    PENDING_S = 24 * 3600
    RETENTION_S = 30 * 24 * 3600
    LIST_LIMIT = 200

    def __init__(self, redis, namespace: str = "echomind:hitl"):
        self.redis = redis
        self.namespace = namespace
        self.index = f"{namespace}:recent"
        self.tickets = DemoTicketAdapter(namespace)
        self.orders = DemoOrderAdapter(redis, namespace)
        self.password_resets = DemoPasswordResetAdapter(namespace)
        self._executors = {
            TICKET_ACTION: self.tickets.queue,
            ADDRESS_ACTION: self.orders.queue,
            PASSWORD_RESET_ACTION: self.password_resets.queue,
        }

    def key(self, approval_id: str) -> str:
        return f"{self.namespace}:approval:{approval_id}"

    @staticmethod
    def _request_key(user_id: str, conv_id: str, client_id: str) -> str:
        payload = json.dumps([user_id, conv_id, client_id])
        return hashlib.sha256(payload.encode()).hexdigest()[:32]

    @staticmethod
    def _digest(message: str) -> str:
        return hashlib.sha256(message.encode(errors="surrogatepass")).hexdigest()

    @staticmethod
    def _record(entry: dict) -> Approval:
        record = Approval(**entry["approval"])
        if record.status == "pending" and datetime.fromisoformat(record.expires_at).timestamp() <= time.time():
            return replace(record, status="expired")
        return record

    def _for_message(self, entry: dict, message: str) -> Approval:
        if entry["message_digest"] != self._digest(message):
            raise ApprovalConflict("同一 client_request_id 不能用于不同消息")
        return self._record(entry)

    async def for_request(self, user_id: str, conv_id: str, client_id: str, message: str) -> Approval | None:
        entry = await self.redis.get(self.key(self._request_key(user_id, conv_id, client_id)))
        return self._for_message(json.loads(entry), message) if entry else None

    async def propose(self, user_id: str, conv_id: str, client_id: str, request_id: str,
                      message: str, order_id: str | None, reason: str, *,
                      action: ApprovalAction = TICKET_ACTION, new_address: str | None = None) -> Approval:
        approval_id = self._request_key(user_id, conv_id, client_id)
        key = self.key(approval_id)
        now = time.time()
        record = Approval(
            approval_id, action, user_id, conv_id, request_id, order_id, reason,
            datetime.fromtimestamp(now, timezone.utc).isoformat(),
            datetime.fromtimestamp(now + self.PENDING_S, timezone.utc).isoformat(),
            new_address=new_address,
        )
        entry = {"approval": asdict(record), "message_digest": self._digest(message)}
        for _ in range(8):
            try:
                async with self.redis.pipeline() as pipe:
                    await pipe.watch(key)
                    if raw := await pipe.get(key):
                        return self._for_message(json.loads(raw), message)
                    if action == ADDRESS_ACTION:
                        if not new_address:
                            raise ApprovalConflict("请提供新收货地址")
                        await self.orders.watch_editable(pipe, record)
                    pipe.multi()
                    pipe.set(key, json.dumps(entry), ex=self.RETENTION_S)
                    pipe.zadd(self.index, {approval_id: now})
                    pipe.zremrangebyscore(self.index, "-inf", now - self.RETENTION_S)
                    pipe.zremrangebyrank(self.index, 0, -self.LIST_LIMIT - 1)
                    pipe.expire(self.index, self.RETENTION_S)
                    await pipe.execute()
                    return record
            except WatchError:
                continue
        raise ApprovalBusy("审批申请正在更新，请稍后重试")

    async def get(self, approval_id: str) -> Approval | None:
        raw = await self.redis.get(self.key(approval_id))
        return self._record(json.loads(raw)) if raw else None

    async def recent(self, limit: int) -> list[Approval]:
        ids = await self.redis.zrevrange(self.index, 0, limit - 1)
        if not ids:
            return []
        rows = await self.redis.mget([self.key(approval_id) for approval_id in ids])
        return [self._record(json.loads(row)) for row in rows if row]

    async def decide(self, approval_id: str, reviewer: str, decision: Decision, note: str = "") -> Approval | None:
        key = self.key(approval_id)
        desired = "executed" if decision == "approve" else "rejected"
        for _ in range(8):
            try:
                async with self.redis.pipeline() as pipe:
                    await pipe.watch(key)
                    raw = await pipe.get(key)
                    if raw is None:
                        return None
                    entry = json.loads(raw)
                    record = self._record(entry)
                    if reviewer == record.requested_by:
                        raise ApprovalForbidden("申请人不能审核自己的申请")
                    if record.status == desired:
                        return record
                    if record.status != "pending":
                        raise ApprovalConflict(f"审批申请当前状态为 {record.status}")

                    if decision == "approve" and record.action == ADDRESS_ACTION:
                        await self.orders.watch_editable(pipe, record)
                    record = replace(record, status=desired, reviewed_by=reviewer,
                                     reviewed_at=datetime.now(timezone.utc).isoformat(), review_note=note)
                    pipe.multi()
                    if decision == "approve":
                        record = self._executors[record.action](pipe, record, self.RETENTION_S)
                    entry["approval"] = asdict(record)
                    pipe.set(key, json.dumps(entry), keepttl=True)
                    await pipe.execute()
                    return record
            except WatchError:
                continue
        raise ApprovalBusy("审批正在更新，请稍后重试")

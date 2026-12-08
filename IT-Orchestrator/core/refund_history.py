"""Resolve explicit references to earlier refund conversations."""

import re
import time
from dataclasses import dataclass, field
from typing import Literal

from core.conversation_state import extract_channels, extract_order_ids, extract_products


HISTORY_FIELDS = ("order_id", "product", "channel", "amount")
_REFERENCE = re.compile(
    r"(?:上次|上一次|上回|前几天|之前|上一回|上个会话)(?:的|我|曾|先前|申请的|咨询的|提交的|"
    r"那(?:一)?笔|那单|那次|那张){0,5}(?:退款|退货|退费|订单)|"
    r"(?:上次|上一次|上回|前几天|之前)(?:那(?:一)?笔|那单)|"
    r"(?:继续|接着|续接)(?:处理|聊|聊一下)?(?:上次|上一次|上回|之前)|"
    r"\b(?:last|previous)\s+refund\b", re.I,
)
_REJECT_REFERENCE = re.compile(r"(?:不是|不用|别查|无需查)(?:上次|上一次|上回|之前)")
_ORDINAL = re.compile(r"^(?:选|选第|第)?([1-5一二三四五])(?:笔|个|条)?[。！!\s]*$")
_ORDER_SELECTION = re.compile(
    r"^(?:(?:我选|选择|选|确认|是|就)\s*)?(?:订单号?|order(?:_id)?)?\s*[:：#]?\s*"
    r"([A-Za-z0-9_-]{4,32})[。！!\s]*$", re.I,
)


@dataclass(frozen=True)
class RefundRecord:
    order_id: str
    entities: dict[str, list[str]]
    sources: dict[str, str]
    source_conversation_id: str
    source_request_id: str
    updated_at: str
    status: Literal["needs_verification"] = "needs_verification"

    def conversation_state(self) -> dict:
        return {
            "domain": "commerce", "topic": "refund",
            "entities": self.entities, "sources": self.sources,
            "refund_verified_sources": self.sources,
        }


@dataclass(frozen=True)
class RefundCandidate:
    order_id: str
    product: list[str]
    updated_at: str


@dataclass(frozen=True)
class RefundResume:
    status: Literal["resumed", "needs_confirmation", "not_found", "needs_login"]
    record: RefundRecord | None = None
    candidates: list[RefundCandidate] = field(default_factory=list)


@dataclass(frozen=True)
class RefundReference:
    message: str
    orders: list[str]
    selected: str = ""

    @classmethod
    def parse(cls, message: str, state: dict) -> "RefundReference | None":
        if _REFERENCE.search(message) and not _REJECT_REFERENCE.search(message):
            return cls(message, extract_order_ids(message))

        pending = state.get("refund_pending")
        if not pending or pending["expires_at"] <= time.time():
            return None
        candidates = pending["order_ids"]
        text = message.strip()
        if ordinal := _ORDINAL.fullmatch(text):
            value = ordinal[1]
            index = int(value) - 1 if value.isascii() else "一二三四五".index(value)
            if index < len(candidates):
                return cls(pending["message"], [], candidates[index])
        order = _ORDER_SELECTION.fullmatch(text)
        if order and order[1] in candidates:
            return cls(pending["message"], [], order[1])
        return None

    def matches(self, record: RefundRecord) -> bool:
        if self.selected:
            return record.order_id == self.selected
        products = extract_products(self.message)
        channels = extract_channels(self.message)
        if self.orders:
            return record.order_id in self.orders
        return all(
            not values or bool(set(values).intersection(record.entities.get(field, [])))
            for field, values in (("product", products), ("channel", channels))
        )

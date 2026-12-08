"""Applicability metadata shared by knowledge import and retrieval."""

from datetime import date

from core.conversation_state import normalize_knowledge_label


UNSCOPED_METADATA = {
    "policy_scope_version": 1,
    "product": "",
    "channel": "",
    "effective_from": "",
    "effective_to": "",
    "effective_from_day": date.min.toordinal(),
    "effective_to_day": date.max.toordinal(),
}


def document_scope(document):
    if not any(document.get(key) is not None for key in ("product", "channel", "effective_from", "effective_to")):
        return {}

    labels = {key: document.get(key) for key in ("product", "channel")}
    if any(value is not None and not isinstance(value, str) for value in labels.values()):
        raise ValueError("product 和 channel 必须为字符串")
    product = normalize_knowledge_label(labels["product"] or "*")
    channel = normalize_knowledge_label(labels["channel"] or "*", channel=True)
    start = _parse_date(document.get("effective_from"), "effective_from")
    end = _parse_date(document.get("effective_to"), "effective_to")
    if start and end and start > end:
        raise ValueError("effective_to 不能早于 effective_from")
    return {
        "policy_scope_version": 2,
        "product": product,
        "channel": channel,
        "effective_from": start.isoformat() if start else "",
        "effective_to": end.isoformat() if end else "",
        "effective_from_day": (start or date.min).toordinal(),
        "effective_to_day": (end or date.max).toordinal(),
    }


def _parse_date(value, name):
    if value is None:
        return None
    if type(value) is date:
        return value
    try:
        if isinstance(value, str):
            parsed = date.fromisoformat(value)
            if parsed.isoformat() == value:
                return parsed
    except ValueError:
        pass
    raise ValueError(f"{name} 必须为 YYYY-MM-DD")


def search_context(*, product=None, channel=None, as_of=None, policy=False):
    explicit_date = _parse_date(as_of, "as_of")
    return {"knowledge_scope": {
        "product": normalize_knowledge_label(product) if product else "",
        "channel": normalize_knowledge_label(channel, channel=True) if channel else "",
        "day": (explicit_date or date.today()).toordinal(),
        "explicit_date": explicit_date is not None,
        "policy": policy,
    }}


def scope_filter(context=None):
    scope = (context or {}).get("knowledge_scope") or search_context()["knowledge_scope"]
    day = scope["day"]
    rules = [
        {"policy_scope_version": 2},
        {"effective_from_day": {"$lte": day}},
        {"effective_to_day": {"$gte": day}},
    ]
    for field in ("product", "channel"):
        value = scope[field]
        if value and value != "*":
            accepted = [value, "*"]
            if field == "product" and value in {"年付订阅", "月付订阅"}:
                accepted.append("订阅")
            rules.append({field: {"$in": accepted}})
        elif value == "*" or scope["policy"]:
            rules.append({field: "*"})

    applicable = {"$and": rules}
    if scope["product"] or scope["channel"] or scope["explicit_date"]:
        return applicable
    # Records written before V2 remain available when no scope was specified.
    return {"$or": [{"policy_scope_version": {"$ne": 2}}, applicable]}

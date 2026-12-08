"""Track the active customer-service task and resolve refund follow-ups."""

import re
from dataclasses import dataclass


_ORDER = re.compile(r"(?:订单号?|\border(?:_id)?|#)\s*[:：#]?\s*([A-Za-z0-9_-]{4,32})", re.I)
_NEW_TASK = re.compile(r"(?:换个|换一个|新的|另一个|新)(?P<kind>问题|订单)|(?:换|另外|另)一笔")
_REFUND = re.compile(r"退款|退货|退费|退钱|退回款项|(?:能|可不可以|可以|怎么|如何)退|\brefund\b", re.I)
_OTHER_TOPIC = re.compile(r"发票|开票|物流|快递|多久(?:能)?发货|什么时候发货|登录|报错|崩溃|提现|转账|人工客服|转人工")
_TIMING = re.compile(r"多久|多长时间|几[天日]|什么时候|何时|时限|时效|期限|时间|周期|工作日")
_PROGRESS = re.compile(r"进度|查一下|帮我查|处理到哪|到哪了|到了吗|到账[了没][吗有]?|到账了吗|还没到账|还没退|退了没|审核过了吗|退款状态")
_ARRIVAL = re.compile(r"到账|到[卡户]|退[回到]|原路|(?:能|会)到|收到退款")
_POLICY = re.compile(r"政策|规则|条款|条件|资格|能退|能不能退|可以退|可不可以退|可退|退吗|怎么退|如何退|怎么申请|如何申请|步骤|流程|手续费|退多少|退全款|退到哪|需要.*材料")
_ELIGIBILITY_FOLLOWUP = re.compile(r"^(?:那|这样|这笔|这种情况)?(?:还|也)?(?:可以|能办|行)吗[？?。\s]*$")
_ACTION = re.compile(r"^(?:请)?(?:帮我|给我|替我|麻烦)(?:现在|直接|马上)?(?:申请|办理|提交|取消)?退款")
_PRODUCTS = (
    ("年付订阅", re.compile(r"年付|包年|年度订阅|年费订阅")),
    ("月付订阅", re.compile(r"月付|包月|月度订阅|月费订阅")),
    ("硬件商品", re.compile(r"硬件|实体商品|实物商品")),
    ("订阅", re.compile(r"订阅")),
)
_CHANNELS = (
    ("官网", re.compile(r"官网|官方网站|官方网页|官方商城")),
    ("app store", re.compile(r"\bapp\s*store\b|苹果应用商店", re.I)),
    ("google play", re.compile(r"\bgoogle\s*play\b|谷歌应用商店", re.I)),
    ("微信小程序", re.compile(r"微信小程序")),
    ("线下门店", re.compile(r"线下门店|线下商店|实体店")),
    ("京东", re.compile(r"京东")),
    ("淘宝", re.compile(r"淘宝")),
    ("天猫", re.compile(r"天猫")),
)


@dataclass(frozen=True)
class RefundTurn:
    task_id: str
    topic: str
    message: str
    policy_query: str
    clarification: str
    reset: bool


def extract_order_ids(message: str) -> list[str]:
    return list(dict.fromkeys(_ORDER.findall(message)))


def extract_products(message: str) -> list[str]:
    products = [name for name, pattern in _PRODUCTS if pattern.search(message)]
    if "订阅" in products and ("年付订阅" in products or "月付订阅" in products):
        products.remove("订阅")
    return products


def extract_channels(message: str) -> list[str]:
    return [name for name, pattern in _CHANNELS if pattern.search(message)]


def normalize_knowledge_label(value: str, *, channel: bool = False) -> str:
    label = " ".join(value.split()).casefold()
    if label in {"", "*", "通用", "不限", "all"}:
        return "*"
    aliases = _CHANNELS if channel else _PRODUCTS
    return next((name for name, pattern in aliases if pattern.fullmatch(label)), label)

def _task_changed(previous_orders, orders, message):
    return bool(_NEW_TASK.search(message) or
                (orders and previous_orders and set(orders) != set(previous_orders)))


def resolve_refund_turn(previous, message: str, request_id: str, *, resumed=False) -> RefundTurn:
    """Resolve the subject from the current task before classifying a short follow-up."""
    previous = previous if isinstance(previous, dict) else {}
    old_entities = previous.get("entities")
    old_entities = old_entities if isinstance(old_entities, dict) else {}
    orders = [] if resumed else extract_order_ids(message)
    reset = not resumed and _task_changed(old_entities.get("order_id"), orders, message)
    explicit_refund = bool(_REFUND.search(message))
    other_topic = not explicit_refund and _OTHER_TOPIC.search(message)
    switch = _NEW_TASK.search(message)
    new_question = switch and switch.group("kind") == "问题"
    refund_context = not new_question and not other_topic and previous.get("topic") == "refund"
    topic = "refund" if resumed or explicit_refund or refund_context else ""
    task_id = previous.get("task_id", "") if not reset else ""
    if not task_id and (topic or orders or reset):
        task_id = request_id

    progress = bool(_PROGRESS.search(message))
    timing = bool(_TIMING.search(message))
    arrival = bool(_ARRIVAL.search(message))
    policy = bool(_POLICY.search(message) or timing or (refund_context and _ELIGIBILITY_FOLLOWUP.fullmatch(message.strip())))
    effective_orders = orders if reset or orders else old_entities.get("order_id") or []
    clarification = ""
    if topic and len(effective_orders) > 1:
        clarification = "请确认您要咨询哪一笔订单的退款。"
    elif not topic and not other_topic and arrival and (timing or progress) and len(message) <= 30:
        clarification = "请确认您想问的是退款到账时间，还是其他款项？"

    normalized = message
    query = ""
    if topic and (policy or progress) and not clarification:
        products = extract_products(message) or ([] if reset else old_entities.get("product") or [])
        product = products[0] if len(products) == 1 else ""
        if progress:
            subject = "退款进度"
        elif timing and arrival:
            subject = "退款到账时限"
        elif timing:
            subject = "退款处理时限"
        else:
            subject = "退款政策"
        prefix = " ".join(part for part in (product, subject) if part)
        if not explicit_refund:
            normalized = f"{prefix}。{message}"
        if policy and not progress and not _ACTION.match(message.strip()):
            # Retain details such as 「未拆封」 and omit the individual order identifier.
            details = _ORDER.sub("", message).strip(" ，,：:")
            query = f"{prefix}。{details}"[:2000]

    return RefundTurn(task_id, topic, normalized, query, clarification, reset)


def merge_state(previous, entities, intent_group, message, request_id, *, turn=None):
    previous = previous if isinstance(previous, dict) else {}
    domain = {"billing": "commerce", "query": "commerce"}.get(intent_group, intent_group)
    neutral = domain in {"greeting", "feedback", "other", "complaint", "request", "escalation"}
    old = previous.get("entities", {})
    sources = previous.get("sources", {})
    old = old if isinstance(old, dict) else {}
    sources = sources if isinstance(sources, dict) else {}

    reset = turn.reset if turn else _task_changed(old.get("order_id"), entities.get("order_id"), message)
    if neutral:
        default_domain = "commerce" if entities.get("order_id") else "general"
        domain = default_domain if reset else previous.get("domain", default_domain)
    keep = not reset and (neutral or domain == previous.get("domain"))
    merged = {
        key: list(value) for key, value in old.items() if isinstance(value, list)
    } if keep else {}
    origins = dict(sources) if keep else {}
    for key, value in entities.items():
        if value:
            merged[key] = list(value)
            origins[key] = request_id
        else:
            merged.setdefault(key, [])

    state = {"domain": domain, "entities": merged, "sources": origins}
    verified = previous.get("refund_verified_sources", {}) if keep else {}
    if verified:
        state["refund_verified_sources"] = {
            key: origin for key, origin in verified.items() if origins.get(key) == origin
        }
    if turn and turn.task_id:
        state["task_id"] = turn.task_id
        if turn.topic:
            state["topic"] = turn.topic
    return state

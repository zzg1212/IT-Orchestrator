"""HTTP 链路回归：使用 Redis 协议模拟器验证锁、事务、记忆和幂等行为。"""
import asyncio
import json
import sys
import types
from collections import deque
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import fakeredis.aioredis
import httpx
import pytest
import pytest_asyncio
from prometheus_client import CollectorRegistry

try:
    import chromadb
except ModuleNotFoundError:
    sys.modules["chromadb"] = types.ModuleType("chromadb")

import api.main as api
from agents.agent_orchestrator import (
    AgentOrchestrator, AgentType, BillingAgent, GeneralAgent, TechnicalAgent,
    ResponseComposer,
)
from agents.tools import AgentToolSpec, build_shared_rag_tools
from core.approvals import ADDRESS_ACTION, PASSWORD_RESET_ACTION, TICKET_ACTION, ApprovalStore
from evaluation.evaluator import EndToEndEvaluator, QualityScores
from core.concurrency import KeyedLocks
from core.intent_recognizer import IntentCategory, IntentRecognizer, IntentResult, UrgencyLevel
from core.refund_history import RefundReference
from memory.conversation_memory import MemoryManager
from monitor.performance_monitor import PerformanceMonitor


def text_response(text="回复完成", stop="end_turn"):
    return SimpleNamespace(content=[{"type": "text", "text": text}], stop_reason=stop)


@pytest_asyncio.fixture
async def services(monkeypatch):
    monkeypatch.setenv("ECHOMIND_ENV", "development")
    monkeypatch.delenv("ECHOMIND_API_TOKENS", raising=False)
    memory = MemoryManager.__new__(MemoryManager)
    memory._redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    memory._request_locks = KeyedLocks()
    memory._query_episodic = AsyncMock(return_value={})
    memory._get_profile = AsyncMock(return_value={})
    client = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(return_value=text_response())))
    orch = AgentOrchestrator.__new__(AgentOrchestrator)
    orch._pool = {
        kind: [cls(client, "test-model")]
        for kind, cls in [(AgentType.GENERAL, GeneralAgent), (AgentType.BILLING, BillingAgent),
                          (AgentType.TECHNICAL, TechnicalAgent)]
    }
    orch._composer = ResponseComposer(client, "test-model")
    orch._recent_tool_traces = deque(maxlen=200)
    recognizer = IntentRecognizer.__new__(IntentRecognizer)

    async def recognize(message, history=None):
        return IntentResult(IntentCategory.REFUND, .95, UrgencyLevel.LOW, "billing",
                            recognizer._extract_entities(message), "test", 0)

    orch.recognize_intent = AsyncMock(side_effect=recognize)
    monkeypatch.setattr(api, "_memory", memory)
    monkeypatch.setattr(api, "_orchestrator", orch)
    monkeypatch.setattr(api, "_profile_updater", None)
    monkeypatch.setattr(api, "_monitor", None)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as http:
        yield memory, orch, client, http
    await memory._redis.aclose()


def body(message="退款规则", request_id="one", conv_id="c"):
    return {"message": message, "user_id": "u", "conv_id": conv_id, "client_request_id": request_id}


@pytest.fixture
def approval_accounts(monkeypatch):
    accounts = {}
    tokens = {}
    for user, role in (("owner", "user"), ("other", "user"), ("reviewer", "admin"), ("reviewer2", "admin")):
        token = f"{user}-test-approval-token-000000"
        tokens[token] = {"user_id": user, "role": role}
        accounts[user] = {"Authorization": f"Bearer {token}"}
    monkeypatch.setenv("ECHOMIND_API_TOKENS", json.dumps(tokens))
    return accounts


async def ticket_request(http, model, headers, request_id="ticket", reason="商品收到后发现损坏"):
    model.messages.create.return_value = SimpleNamespace(
        content=[{"type": "tool_use", "id": "ticket-tool", "name": TICKET_ACTION,
                  "input": {"order_id": "12345", "reason": reason}}],
        stop_reason="tool_use",
    )
    return await http.post("/chat", headers=headers, json=body(
        "订单 #12345 收到的商品损坏了，请帮我创建售后工单", request_id,
    ))


@pytest.mark.asyncio
async def test_ticket_write_requires_approval_and_is_idempotent(services, approval_accounts):
    memory, _, model, http = services
    owner, reviewer = approval_accounts["owner"], approval_accounts["reviewer"]
    pending = await ticket_request(http, model, owner)
    assert pending.status_code == 200
    record = pending.json()["approval"]
    assert record["status"] == "pending" and not record["ticket_id"]
    assert record["requested_by"] == "owner" and record["order_id"] == "12345"
    assert model.messages.create.await_count == 1
    approval_id = record["approval_id"]
    target = f"/approvals/{approval_id}"
    ticket_key = memory.approvals.tickets.key(approval_id)
    assert not await memory._redis.exists(ticket_key)

    repeated = await ticket_request(http, model, owner, reason="另一套模型参数")
    assert repeated.json() == pending.json() and model.messages.create.await_count == 1
    assert (await http.get(target, headers=approval_accounts["other"])).status_code == 404
    assert (await http.get("/approvals", headers=owner)).status_code == 403
    assert (await http.get("/approvals", headers=reviewer)).json()[0]["approval_id"] == approval_id
    assert (await http.post(target + "/decision", headers=owner, json={"decision": "approve"})).status_code == 403
    assert not await memory._redis.exists(ticket_key)

    approved, duplicate = await asyncio.gather(*[
        http.post(target + "/decision", headers=reviewer, json={"decision": "approve", "note": "已核对"})
        for _ in range(2)
    ])
    assert approved.status_code == duplicate.status_code == 200
    assert approved.json() == duplicate.json()
    final = approved.json()
    assert final["status"] == "executed" and final["reviewed_by"] == "reviewer"
    assert final["review_note"] == "已核对" and final["reviewed_at"]
    tickets = await memory._redis.keys("echomind:hitl:ticket:*")
    assert tickets == [ticket_key]
    ticket = json.loads(await memory._redis.get(ticket_key))
    assert ticket["ticket_id"] == final["ticket_id"] and ticket["reason"] == record["reason"]
    assert (await http.get(target, headers=owner)).json() == final
    assert (await http.post(target + "/decision", headers=reviewer, json={"decision": "reject"})).status_code == 409


@pytest.mark.asyncio
async def test_rejection_expiry_and_self_review_never_create_tickets(services, approval_accounts, monkeypatch):
    memory, _, model, http = services
    reviewer = approval_accounts["reviewer"]
    created = await ticket_request(http, model, reviewer, "self")
    approval_id = created.json()["approval"]["approval_id"]
    route = f"/approvals/{approval_id}/decision"
    assert (await http.post(route, headers=reviewer, json={"decision": "approve"})).status_code == 403
    rejected = await http.post(route, headers=approval_accounts["reviewer2"], json={"decision": "reject"})
    assert rejected.json()["status"] == "rejected"
    assert (await http.post(route, headers=reviewer, json={"decision": "approve"})).status_code == 403
    assert (await http.post(route, headers=approval_accounts["reviewer2"], json={"decision": "approve"})).status_code == 409

    monkeypatch.setattr(ApprovalStore, "PENDING_S", -1)
    expired = await ticket_request(http, model, approval_accounts["owner"], "expires")
    path = f"/approvals/{expired.json()['approval']['approval_id']}"
    assert (await http.get(path, headers=reviewer)).json()["status"] == "expired"
    assert (await http.post(path + "/decision", headers=reviewer, json={"decision": "approve"})).status_code == 409
    assert not await memory._redis.keys("echomind:hitl:ticket:*")


@pytest.mark.asyncio
async def test_ticket_proposal_recovers_when_chat_receipt_is_missing(services, approval_accounts):
    memory, _, model, http = services
    owner = approval_accounts["owner"]
    first = await ticket_request(http, model, owner, "recover")
    record = first.json()["approval"]
    await memory._redis.delete(memory.receipt_key("owner", "c", "recover"))
    conflict = await http.post("/chat", headers=owner, json=body("另一条消息", "recover"))
    assert conflict.status_code == 409
    recovered = await ticket_request(http, model, owner, "recover", "改动模型建议")
    assert recovered.json()["approval"] == record
    assert model.messages.create.await_count == 1
    assert len(await memory.approvals.recent(10)) == 1


@pytest.mark.asyncio
async def test_decision_with_lost_response_can_be_verified_without_second_ticket(services, approval_accounts, monkeypatch):
    memory, _, model, http = services
    owner, reviewer = approval_accounts["owner"], approval_accounts["reviewer"]
    record = (await ticket_request(http, model, owner)).json()["approval"]
    path = f"/approvals/{record['approval_id']}"
    decide = ApprovalStore.decide

    async def lost_response(self, *args):
        await decide(self, *args)
        raise TimeoutError()

    monkeypatch.setattr(ApprovalStore, "decide", lost_response)
    unknown = await http.post(path + "/decision", headers=reviewer, json={"decision": "approve"})
    assert unknown.status_code == 503 and unknown.json()["detail"]["status"] == "outcome_unknown"
    assert (await http.get(path, headers=owner)).json()["status"] == "executed"
    monkeypatch.setattr(ApprovalStore, "decide", decide)
    retry = await http.post(path + "/decision", headers=reviewer, json={"decision": "approve"})
    assert retry.status_code == 200
    assert len(await memory._redis.keys("echomind:hitl:ticket:*")) == 1


@pytest.mark.asyncio
async def test_ticket_intent_requires_auth_and_informational_question_has_no_approval(services):
    memory, _, model, http = services
    blocked = await ticket_request(http, model, {})
    assert blocked.status_code == 401
    model.messages.create.assert_not_awaited()
    model.messages.create.return_value = text_response("可以提交工单申请。")
    question = await http.post("/chat", json=body("怎么创建售后工单？"))
    assert question.status_code == 200 and question.json()["approval"] is None
    assert not await memory.approvals.recent(10)


@pytest.mark.asyncio
async def test_ticket_tool_rejects_an_order_not_provided_by_the_user(services, approval_accounts):
    memory, _, model, http = services
    proposal = SimpleNamespace(
        content=[{"type": "tool_use", "id": "wrong-order", "name": TICKET_ACTION,
                  "input": {"order_id": "98765", "reason": "商品损坏"}}],
        stop_reason="tool_use",
    )
    model.messages.create.side_effect = [proposal, text_response("请确认要建单的订单号。")]
    response = await http.post("/chat", headers=approval_accounts["owner"], json=body(
        "订单 #12345 商品损坏，帮我创建售后工单",
    ))
    assert response.status_code == 200 and response.json()["approval"] is None
    assert "请确认" in response.json()["response"]
    assert not await memory.approvals.recent(10)


async def request_approval_action(http, model, headers, action, message, args, request_id):
    model.messages.create.return_value = SimpleNamespace(
        content=[{"type": "tool_use", "id": request_id, "name": action, "input": args}],
        stop_reason="tool_use",
    )
    return await http.post("/chat", headers=headers, json=body(message, request_id))


DEMO_ORDER = "/approvals/demo-orders/12345"
ADDRESS_MESSAGE = "请把订单 #12345 的收货地址改为深圳市测试路10号。"


@pytest.mark.asyncio
async def test_address_change_freezes_user_address_and_applies_only_after_approval(services, approval_accounts):
    _, _, model, http = services
    owner, reviewer = approval_accounts["owner"], approval_accounts["reviewer"]
    order = {"owner_user_id": "owner", "status": "pending_shipment"}
    assert (await http.put(DEMO_ORDER, headers=owner, json=order)).status_code == 403
    assert (await http.put(DEMO_ORDER, headers=reviewer, json=order)).status_code == 200
    reply = await request_approval_action(http, model, owner, ADDRESS_ACTION, ADDRESS_MESSAGE,
                                          {"order_id": "12345"}, "address")
    assert reply.status_code == 200
    pending = reply.json()["approval"]
    assert pending["action"] == ADDRESS_ACTION and pending["status"] == "pending"
    assert pending["new_address"] == "深圳市测试路10号"
    assert "shipping_address" not in (await http.get(DEMO_ORDER, headers=reviewer)).json()
    path = f"/approvals/{pending['approval_id']}/decision"
    approved, duplicate = await asyncio.gather(*(
        http.post(path, headers=reviewer, json={"decision": "approve"}) for _ in range(2)
    ))
    assert approved.status_code == duplicate.status_code == 200
    assert approved.json() == duplicate.json()
    assert approved.json()["status"] == "executed"
    assert (await http.get(DEMO_ORDER, headers=reviewer)).json()["shipping_address"] == pending["new_address"]


@pytest.mark.asyncio
async def test_address_approval_conflicts_when_order_ships_during_transaction(services, approval_accounts, monkeypatch):
    memory, _, model, http = services
    owner, reviewer = approval_accounts["owner"], approval_accounts["reviewer"]
    order = {"owner_user_id": "owner", "status": "pending_shipment"}
    assert (await http.put(DEMO_ORDER, headers=reviewer, json=order)).status_code == 200
    reply = await request_approval_action(http, model, owner, ADDRESS_ACTION, ADDRESS_MESSAGE,
                                          {"order_id": "12345"}, "shipped")
    approval_id = reply.json()["approval"]["approval_id"]
    store = memory.approvals
    adapter = type(store.orders)
    watch_editable = adapter.watch_editable
    changed = False

    async def ship_after_read(self, pipe, approval):
        nonlocal changed
        await watch_editable(self, pipe, approval)
        if not changed:
            changed = True
            await self.configure("12345", "owner", "shipped")

    monkeypatch.setattr(adapter, "watch_editable", ship_after_read)
    result = await http.post(f"/approvals/{approval_id}/decision", headers=reviewer, json={"decision": "approve"})
    assert changed and result.status_code == 409
    assert (await store.get(approval_id)).status == "pending"
    assert (await store.orders.get("12345")) == {"owner_user_id": "owner", "status": "shipped"}


@pytest.mark.asyncio
async def test_address_proposal_rejects_wrong_order_and_other_account(services, approval_accounts):
    memory, _, model, http = services
    owner, reviewer = approval_accounts["owner"], approval_accounts["reviewer"]
    assert (await http.put(DEMO_ORDER, headers=reviewer, json={
        "owner_user_id": "other", "status": "pending_shipment",
    })).status_code == 200
    for order_id, expected_error in (("67890", "本轮提供的订单号"), ("12345", "当前申请人的模拟订单")):
        model.messages.create.side_effect = [
            SimpleNamespace(content=[{"type": "tool_use", "id": "address-tool", "name": ADDRESS_ACTION,
                                      "input": {"order_id": order_id}}], stop_reason="tool_use"),
            text_response("请核对订单号。"),
        ]
        reply = await http.post("/chat", headers=owner, json=body(ADDRESS_MESSAGE, order_id))
        assert reply.status_code == 200 and reply.json()["approval"] is None
        assert expected_error in str(model.messages.create.await_args.kwargs["messages"])
    assert not await memory.approvals.recent(10)


@pytest.mark.asyncio
async def test_password_reset_creates_simulated_request_bound_to_authenticated_user(services, approval_accounts):
    memory, _, model, http = services
    owner, reviewer = approval_accounts["owner"], approval_accounts["reviewer"]
    reply = await request_approval_action(http, model, owner, PASSWORD_RESET_ACTION,
                                         "我忘记了密码，请帮我申请人工重置密码。",
                                         {"reason_code": "forgot_password"}, "password-reset")
    assert reply.status_code == 200
    pending = reply.json()["approval"]
    assert pending["action"] == PASSWORD_RESET_ACTION and pending["status"] == "pending"
    assert pending["requested_by"] == "owner" and pending["order_id"] is None
    tool_specs = model.messages.create.await_args.kwargs["tools"]
    assert [spec["name"] for spec in tool_specs] == [PASSWORD_RESET_ACTION]
    assert set(tool_specs[0]["input_schema"]["properties"]) == {"reason_code"}
    reset_key = memory.approvals.password_resets.key(pending["approval_id"])
    assert not await memory._redis.exists(reset_key)
    path = f"/approvals/{pending['approval_id']}/decision"
    assert (await http.post(path, headers=owner, json={"decision": "approve"})).status_code == 403
    approved = (await http.post(path, headers=reviewer, json={"decision": "approve"})).json()
    retried = (await http.post(path, headers=reviewer, json={"decision": "approve"})).json()
    assert approved == retried and approved["status"] == "executed"
    assert json.loads(await memory._redis.get(reset_key)) == {
        "reset_request_id": approved["reset_request_id"], "approval_id": pending["approval_id"],
        "account_id": "owner", "reason": "忘记密码", "status": "needs_identity_verification",
        "created_at": approved["reviewed_at"],
    }


@pytest.mark.asyncio
async def test_new_approval_actions_require_clear_single_request(services, approval_accounts):
    memory, _, model, http = services
    owner = approval_accounts["owner"]
    explicit = "请帮我申请人工重置密码。"
    assert (await http.post("/chat", json=body(explicit))).status_code == 401
    incomplete = await http.post("/chat", headers=owner, json=body("请修改收货地址", "incomplete"))
    assert "订单号" in incomplete.json()["response"] and incomplete.json()["approval"] is None
    mixed = await http.post("/chat", headers=owner, json=body(ADDRESS_MESSAGE + explicit, "mixed"))
    assert "一项操作" in mixed.json()["response"] and mixed.json()["approval"] is None
    model.messages.create.assert_not_awaited()
    for index, message in enumerate(("如何申请人工重置密码？", "不要修改收货地址。")):
        question = await http.post("/chat", headers=owner, json=body(message, f"info-{index}"))
        assert question.status_code == 200 and question.json()["approval"] is None
    assert not await memory.approvals.recent(10)


def refund_knowledge(orch, model, quote, *, selected=None):
    document = {"title": "退款政策", "document_id": "refund-policy", "version": "v1",
                "chunk": 2, "section_path": "退款 / 到账时限", "content": quote}
    search = AsyncMock(return_value=SimpleNamespace(success=True, data=[document], reranked=False))
    for agents in orch._pool.values():
        for agent in agents:
            agent.set_shared_tools(build_shared_rag_tools(SimpleNamespace(search_with_rewrite=search)))
    model.messages.create.return_value = text_response(json.dumps({
        "citations": [{"source": 1, "quote": selected if selected is not None else quote}]
    }))
    return search


@pytest.mark.asyncio
async def test_refund_followup_uses_current_task_and_cites_retrieved_clause(services):
    _, orch, model, http = services
    await http.post("/chat", json=body("订单 #12345，昨天在官网付了99元买年付订阅，我想退款", "first"))
    quote = "年付订阅退款审核通过后，款项将在 3 个工作日内原路退回。"
    search = refund_knowledge(orch, model, quote, selected="3 个工作日内原路退回。")
    response = (await http.post("/chat", json=body("那一般多久能到账？", "second"))).json()
    assert "退款到账时限" in orch.recognize_intent.await_args.args[0]
    assert "年付订阅" in search.await_args.args[1] and "退款到账时限" in search.await_args.args[1]
    assert "12345" not in search.await_args.args[1]
    scope = search.await_args.kwargs["context"]["knowledge_scope"]
    assert scope["product"] == "年付订阅" and scope["channel"] == "官网" and scope["policy"]
    assert response["entities"]["order_id"] == ["12345"]
    assert response["knowledge_used"] and quote in response["response"]
    assert response["citations"] == [dict(title="退款政策", document_id="refund-policy",
                                         version="v1", chunk=2, quote=quote, section_path="退款 / 到账时限")]
    replay = (await http.post("/chat", json=body("那一般多久能到账？", "second"))).json()
    assert replay == response and search.await_count == 1


@pytest.mark.asyncio
async def test_refund_order_switch_excludes_old_context_in_later_turns(services):
    memory, orch, model, http = services
    await http.post("/chat", json=body("订单 #12345，昨天付了99元买年付订阅，我想退款", "first"))
    await memory._redis.set(memory._summary_key("u", "c"), "订单 12345 的年付订阅和99元")
    memory._get_profile.return_value = {"old_order": "12345", "old_product": "年付订阅"}
    memory._query_episodic.return_value = {"documents": [["订单 12345 的旧政策"]]}
    await http.post("/chat", json=body("换一笔，#56789 是买硬件的", "switch"))
    search = refund_knowledge(orch, model, "硬件商品退款审核通过后 5 个工作日内原路退回。")
    response = (await http.post("/chat", json=body("那一般多久能到账？", "followup"))).json()
    assert response["entities"]["order_id"] == ["56789"]
    assert response["entities"]["product"] == ["硬件商品"]
    assert not response["entities"]["amount"] and not response["entities"]["date"]
    assert "硬件商品" in search.await_args.args[1]
    prompt = str(orch.recognize_intent.await_args) + str(model.messages.create.await_args)
    assert all(value not in prompt for value in ("12345", "年付订阅", "99元", "旧政策"))


@pytest.mark.asyncio
async def test_refund_policy_rejects_invented_quotes_and_clarifies_missing_task(services):
    _, orch, model, http = services
    search = refund_knowledge(orch, model, "退款需审核。", selected="保证当天到账。")
    response = (await http.post("/chat", json=body("退款多久能到账？", "policy"))).json()
    assert response["citations"] == [] and "保证当天到账" not in response["response"]
    assert "核实" in response["response"]
    response = (await http.post("/chat", json=body("那一般多久能到账？", "ask", "new"))).json()
    assert "请确认" in response["response"] and search.await_count == 1


@pytest.mark.asyncio
async def test_refund_progress_uses_business_flow_instead_of_policy_excerpts(services):
    _, orch, model, http = services
    await http.post("/chat", json=body("订单 #12345，我想申请退款", "first"))
    search = refund_knowledge(orch, model, "退款审核通过后，3 个工作日内原路退回。")
    model.messages.create.return_value = text_response("需要核验这笔退款的实际进度。")
    response = (await http.post("/chat", json=body("那笔到账了吗？", "progress"))).json()
    assert "退款进度" in orch.recognize_intent.await_args.args[0]
    assert "实际进度" in response["response"] and not response["citations"]
    search.assert_not_awaited()


@pytest.mark.asyncio
async def test_refund_resume_is_bound_to_the_authenticated_account(services, monkeypatch):
    memory, orch, model, http = services
    alice = "refund-alice-test-token-000001"
    bob = "refund-bob-test-token-00000002"
    monkeypatch.setenv("ECHOMIND_API_TOKENS", json.dumps({
        alice: {"user_id": "alice", "role": "user"},
        bob: {"user_id": "bob", "role": "user"},
    }))
    alice_headers = {"Authorization": f"Bearer {alice}"}
    bob_headers = {"Authorization": f"Bearer {bob}"}
    order = await http.post("/chat", headers=alice_headers, json=body(
        "订单 #12345 昨天在官网付了99元买年付订阅，我想退款", "start", "old",
    ))
    await memory._redis.delete(memory._state_key("alice", "old"), memory._wm_key("alice", "old"))
    blocked = await http.post("/chat", headers=bob_headers, json={
        **body("上次订单 #12345 的退款", "lookup", "new"), "user_id": "alice",
    })
    assert blocked.json()["refund_resume"]["status"] == "not_found"
    assert blocked.json()["entities"] == {}

    unsafe = AsyncMock()
    for agent in orch._pool[AgentType.BILLING]:
        agent.set_shared_tools({"change_refund": AgentToolSpec(
            "change_refund", "write", {"type": "object"}, unsafe, retry_safe=False,
        )})
    resumed = (await http.post("/chat", headers=alice_headers, json=body(
        "上次那笔退款到哪了？", "resume", "new",
    ))).json()
    record = resumed["refund_resume"]["record"]
    assert resumed["refund_resume"]["status"] == "resumed"
    assert record["source_conversation_id"] == "old"
    assert record["sources"]["order_id"] == order.json()["request_id"]
    assert record["status"] == "needs_verification" and record["updated_at"].endswith("+00:00")
    assert resumed["entities"]["order_id"] == ["12345"] and resumed["entities"]["channel"] == ["官网"]
    assert not resumed["entities"]["date"]
    assert "实际退款状态待业务系统核验" in resumed["response"]
    assert "change_refund" not in str(model.messages.create.await_args.kwargs.get("tools"))
    unsafe.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("by_number", [False, True])
async def test_ambiguous_resume_waits_for_confirmation_and_keeps_original_question(services, monkeypatch, by_number):
    memory, orch, model, http = services
    token = "refund-reader-test-token-000003"
    monkeypatch.setenv("ECHOMIND_API_TOKENS", json.dumps({token: {"user_id": "alice", "role": "user"}}))
    headers = {"Authorization": f"Bearer {token}"}
    for order, product in [("12345", "年付订阅"), ("56789", "硬件")]:
        await http.post("/chat", headers=headers, json=body(
            f"订单 #{order} 买了{product}，我要退款", order, order,
        ))
    model.messages.create.reset_mock()
    question = await http.post("/chat", headers=headers, json=body(
        "上次那笔退款一般多久能到账？", "ask", "latest",
    ))
    result = question.json()
    assert result["refund_resume"]["status"] == "needs_confirmation"
    choices = [item["order_id"] for item in result["refund_resume"]["candidates"]]
    assert set(choices) == {"12345", "56789"}
    assert result["refund_resume"]["record"] is None
    model.messages.create.assert_not_awaited()
    pending = json.loads(await memory._redis.get(memory._state_key("alice", "latest")))
    assert RefundReference.parse("查订单 #12345 的物流", pending) is None

    search = refund_knowledge(orch, model, "年付订阅退款审核通过后 3 个工作日到账。")
    selection = f"第{choices.index('12345') + 1}笔" if by_number else "12345"
    selected = (await http.post("/chat", headers=headers, json=body(selection, "pick", "latest"))).json()
    assert selected["refund_resume"]["record"]["order_id"] == "12345"
    assert selected["entities"]["product"] == ["年付订阅"]
    assert "退款到账时限" in search.await_args.args[1] and "56789" not in search.await_args.args[1]
    assert selected["citations"]
    replay = (await http.post("/chat", headers=headers, json=body(selection, "pick", "latest"))).json()
    assert replay == selected and search.await_count == 1


@pytest.mark.asyncio
async def test_development_identity_cannot_open_history(services):
    memory, orch, model, http = services
    await http.post("/chat", json=body("订单 #12345，我想退款", "first", "old"))
    assert not await memory._redis.exists(memory._refund_index("u"))
    model.messages.create.reset_mock()
    result = (await http.post("/chat", json=body("上次那笔退款", "ask", "new"))).json()
    assert result["refund_resume"]["status"] == "needs_login"
    model.messages.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_refund_archive_merges_only_current_fields_and_expires(services):
    memory, _, _, _ = services
    user_id = "alice"
    prior = await memory._redis.ttl(memory._refund_index(user_id))
    assert prior == -2

    async def save(conv_id, request_id, field, value):
        fields = {"order_id": ["12345"], field: [value]}
        sources = {"order_id": "verified", field: request_id}
        await memory.commit_turn(
            user_id, conv_id, request_id, "refund", {"request_id": request_id, "response": "ok"},
            state={"topic": "refund", "entities": fields, "sources": sources,
                   "refund_verified_sources": {"order_id": "verified"}},
            archive_refund=True,
        )

    await asyncio.gather(save("first", "p", "product", "年付订阅"), save("second", "c", "channel", "官网"))
    reference = RefundReference("上次那笔退款", ["12345"])
    records = await memory.find_refund_records(user_id, reference)
    assert len(records) == 1
    assert records[0].entities == {"order_id": ["12345"], "product": ["年付订阅"], "channel": ["官网"]}
    assert records[0].sources == {"order_id": "verified", "product": "p", "channel": "c"}
    key = memory._refund_key(memory._refund_index(user_id), "12345")
    assert 0 < await memory._redis.ttl(key) <= 30 * 86400
    await memory._redis.expire(key, 0)
    assert await memory.find_refund_records(user_id, reference) == []


@pytest.mark.asyncio
async def test_failed_turn_can_retry_after_recovery_without_duplicate_history(services):
    memory, orch, model, http = services
    model.messages.create.side_effect = RuntimeError("provider down")
    first = await http.post("/chat", json=body())
    assert first.status_code == 503
    assert first.json()["status"] == "failed" and first.json()["retryable"]
    assert await memory._redis.llen(memory._wm_key("u", "c")) == 0
    assert not await memory._redis.exists(memory._state_key("u", "c"))
    assert (await http.post("/chat", json=body("另一条消息"))).status_code == 409
    model.messages.create.side_effect = None
    recovered = await http.post("/chat", json=body())
    repeat = await http.post("/chat", json=body())
    assert recovered.status_code == repeat.status_code == 200
    assert recovered.json() == repeat.json()
    assert recovered.json()["status"] == "success"
    assert model.messages.create.await_count == 3  # 两次失败尝试 + 一次成功
    assert await memory._redis.llen(memory._wm_key("u", "c")) == 2
    assert await memory.get_trace(recovered.json()["request_id"])


@pytest.mark.asyncio
@pytest.mark.parametrize("text,stop,status,http_status", [
    ("", "end_turn", "failed", 503),
    ("退款需要先", "max_tokens", "partial", 200),
])
async def test_empty_and_truncated_answers_are_not_recorded_as_complete(services, text, stop, status, http_status):
    memory, orch, model, http = services
    model.messages.create.return_value = text_response(text, stop)
    response = await http.post("/chat", json=body())
    assert response.status_code == http_status and response.json()["status"] == status
    assert orch._pool[AgentType.BILLING][0].stats.success == 0
    if status == "partial":
        repeat = await http.post("/chat", json=body())
        assert repeat.json() == response.json()
        assert model.messages.create.await_count == 1


@pytest.mark.asyncio
async def test_unsafe_tool_is_recorded_before_execution_and_not_replayed(services):
    memory, orch, model, http = services
    writes = []

    async def write(req, args):
        marker = await memory.get_turn_receipt("u", "c", "one")
        assert marker["response"]["error_code"] == "tool_outcome_unknown"
        assert not marker["response"]["retryable"]
        writes.append(args)
        return {"success": True}

    orch.set_shared_tools({"write": AgentToolSpec("write", "test", {"type": "object"}, write, retry_safe=False)})
    model.messages.create.side_effect = [
        SimpleNamespace(content=[{"type": "tool_use", "id": "w", "name": "write", "input": {}}]),
        RuntimeError("lost model response"), RuntimeError("fallback down"),
    ]
    first = await http.post("/chat", json=body())
    assert first.status_code == 503 and not first.json()["retryable"]
    model.messages.create.side_effect = None
    repeat = await http.post("/chat", json=body())
    assert repeat.json() == first.json()
    assert len(writes) == 1 and model.messages.create.await_count == 2


@pytest.mark.asyncio
async def test_repeated_write_within_one_model_tool_loop_executes_once(services):
    memory, orch, model, http = services
    write = AsyncMock(return_value={"success": True})
    orch.set_shared_tools({"write": AgentToolSpec("write", "test", {"type": "object"}, write, retry_safe=False)})
    model.messages.create.side_effect = [
        SimpleNamespace(content=[{"type": "tool_use", "id": "w1", "name": "write", "input": {}}]),
        SimpleNamespace(content=[{"type": "tool_use", "id": "w2", "name": "write", "input": {}}]),
        text_response("已处理"),
    ]
    response = await http.post("/chat", json=body())
    assert response.status_code == 200 and write.await_count == 1
    trace = await memory.get_trace(response.json()["request_id"])
    assert trace["tool_calls"][1]["success"] is False


@pytest.mark.asyncio
async def test_unsafe_tool_timeout_preserves_non_replayable_receipt(services, monkeypatch):
    memory, orch, model, http = services
    calls = 0

    async def generate(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return SimpleNamespace(content=[{"type": "tool_use", "id": "w", "name": "write", "input": {}}])
        await asyncio.Event().wait()

    write = AsyncMock(return_value={"success": True})
    orch.set_shared_tools({"write": AgentToolSpec("write", "test", {"type": "object"}, write, retry_safe=False)})
    model.messages.create.side_effect = generate
    original_timeout = asyncio.timeout
    monkeypatch.setattr(api.asyncio, "timeout", lambda seconds: original_timeout(.2))
    first = await http.post("/chat", json=body())
    assert first.status_code == 504
    repeat = await http.post("/chat", json=body())
    assert repeat.status_code == 503 and not repeat.json()["retryable"]
    assert write.await_count == 1 and calls == 2
    assert await memory._redis.llen(memory._wm_key("u", "c")) == 0


@pytest.mark.asyncio
async def test_concurrent_retries_execute_once_and_bind_authenticated_identity(services, monkeypatch):
    memory, orch, model, http = services
    token = "test-token-with-at-least-24-characters"
    monkeypatch.setenv("ECHOMIND_API_TOKENS", json.dumps({token: {"user_id": "real", "role": "user"}}))
    headers = {"Authorization": "Bearer " + token}
    first, second = await asyncio.gather(*(http.post("/chat", json=body(), headers=headers) for _ in range(2)))
    assert first.status_code == second.status_code == 200
    assert first.json() == second.json() and model.messages.create.await_count == 1
    assert await memory._redis.llen(memory._wm_key("real", "c")) == 2
    assert not await memory._redis.exists(memory._wm_key("u", "c"))
    assert (await http.get("/monitor", headers=headers)).status_code == 403
    assert (await http.post("/chat", json=body())).status_code == 401


@pytest.mark.asyncio
async def test_slots_survive_turns_but_reset_for_another_order_or_conversation(services):
    memory, orch, model, http = services
    await http.post("/chat", json=body("订单号 #12345，昨天支付99元", "first"))
    second = await http.post("/chat", json=body("退款多久到？", "second"))
    assert second.json()["entities"]["order_id"] == ["12345"]
    assert second.json()["entities"]["amount"] == ["99元"]
    assert second.json()["entities"]["date"] == ["昨天"]
    third = await http.post("/chat", json=body("另一笔订单 #67890", "third"))
    assert third.json()["entities"]["order_id"] == ["67890"]
    assert not third.json()["entities"]["amount"] and not third.json()["entities"]["date"]
    other = await http.post("/chat", json=body("退款多久到？", "fourth", "other"))
    assert not other.json()["entities"]["order_id"]
    state = json.loads(await memory._redis.get(memory._state_key("u", "c")))
    assert state["sources"]["order_id"] == third.json()["request_id"]


@pytest.mark.asyncio
async def test_dialog_evaluation_uses_same_slot_merge_as_chat(services):
    memory, orch, model, http = services
    orch._intent_recognizer = SimpleNamespace(recognize=orch.recognize_intent)
    evaluator = EndToEndEvaluator.__new__(EndToEndEvaluator)
    evaluator._orchestrator = orch
    evaluator._judge = SimpleNamespace(judge=AsyncMock(return_value=QualityScores(1, 1, 1, 1)))
    results = await evaluator._evaluate_dialog_case({
        "turns": ["订单号 #12345，昨天支付99元", "退款多久到？"],
        "expected_entities": {"order_id": ["12345"], "amount": ["99元"]},
    }, 0)
    assert results[-1].passed and results[-1].metadata["deterministic_checks"]["entities"]
    assert results[-1].metadata["entities"]["date"] == ["昨天"]


def raw_message(index):
    return json.dumps({"role": "user", "content": f"old-{index}",
                       "ts": datetime.now().isoformat(), "metadata": {}})


@pytest.mark.asyncio
async def test_background_compression_does_not_block_chat_or_drop_new_messages(services):
    memory, orch, model, http = services
    started, finish = asyncio.Event(), asyncio.Event()

    async def summarize(**kwargs):
        started.set()
        await finish.wait()
        return text_response("有效摘要")

    memory._client = SimpleNamespace(messages=SimpleNamespace(create=summarize))
    memory._model = "fake"
    memory._merge_summary = AsyncMock(return_value="有效摘要")
    memory._store_episodic = AsyncMock()
    memory.update_profile = AsyncMock()
    key = memory._wm_key("u", "c")
    await memory._redis.rpush(key, *(raw_message(i) for i in reversed(range(25))))
    maintain = asyncio.create_task(memory.maintain("u", "c"))
    try:
        await asyncio.wait_for(started.wait(), 1)
        response = await asyncio.wait_for(http.post("/chat", json=body()), 1)
        assert response.status_code == 200 and not maintain.done()
        finish.set()
        await maintain
        rows = [json.loads(row) for row in await memory._redis.lrange(key, 0, -1)]
        assert len(rows) == 7 and rows[0]["role"] == "assistant" and rows[1]["content"] == "退款规则"
        assert await memory._redis.get(memory._summary_key("u", "c")) == "有效摘要"
        memory._store_episodic.assert_awaited_once()
    finally:
        finish.set()
        await asyncio.gather(maintain, return_exceptions=True)


@pytest.mark.asyncio
async def test_concurrent_compression_commits_only_one_snapshot(services):
    memory, *_ = services
    count = 0
    started, finish = asyncio.Event(), asyncio.Event()

    async def summarize(**kwargs):
        nonlocal count
        count += 1
        if count == 2:
            started.set()
        await finish.wait()
        return text_response("有效摘要")

    memory._client = SimpleNamespace(messages=SimpleNamespace(create=summarize))
    memory._model = "fake"
    memory._merge_summary = AsyncMock(return_value="有效摘要")
    memory._store_episodic = AsyncMock()
    key = memory._wm_key("u", "c")
    await memory._redis.rpush(key, *(raw_message(i) for i in reversed(range(25))))
    tasks = [asyncio.create_task(memory._compress("u", "c")) for _ in range(2)]
    try:
        await asyncio.wait_for(started.wait(), 1)
        finish.set()
        await asyncio.gather(*tasks)
        assert await memory._redis.llen(key) == 5
        memory._store_episodic.assert_awaited_once()
    finally:
        finish.set()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_http_timing_includes_memory_commit_and_metrics_work_without_extra_port(services, monkeypatch):
    memory, orch, model, http = services
    registry = CollectorRegistry()
    monitor = PerformanceMonitor(orch, SimpleNamespace(), registry=registry)
    monkeypatch.setattr(api, "_monitor", monitor)
    original_commit = memory.commit_turn

    async def delayed_commit(*args, **kwargs):
        await asyncio.sleep(.025)
        return await original_commit(*args, **kwargs)

    monkeypatch.setattr(memory, "commit_turn", delayed_commit)
    response = await http.post("/chat", json=body())
    total = float(response.headers["Server-Timing"].split("=")[1])
    assert total >= response.json()["latency_ms"] + 20
    samples = [s for metric in registry.collect() for s in metric.samples]
    assert next(s.value for s in samples if s.name == "requests_total") == 1
    assert next(s.value for s in samples if s.name == "chat_latency_ms_count") == 1
    histogram = monitor._prom["agent_latency_ms"].labels(agent="bucket-check")
    histogram.observe(3000)
    assert next(s.value for s in histogram.collect()[0].samples
                if s.name.endswith("_bucket") and s.labels["le"] == "3000.0") == 1

"""
EchoMind 智能客服系统 — FastAPI 入口

启动时打印小熊饼干图案。
所有核心组件在 lifespan 中初始化，通过环境变量配置。
"""
import asyncio
import logging
import os
import pathlib
import sys
import time
import uuid
from contextlib import asynccontextmanager
from datetime import date
from typing import Annotated, Any, Dict, List, Literal, Optional


_ROOT = str(pathlib.Path(__file__).parent.parent.resolve())
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Response, UploadFile, File, Form, Path, Query, Request as HTTPRequest
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field, StringConstraints
from redis.exceptions import RedisError

from agents.tools import PolicyCitation
from core.approvals import (
    ADDRESS_ACTION, PASSWORD_RESET_ACTION, RESET_REASONS, TICKET_ACTION,
    Approval, ApprovalBusy, ApprovalConflict, ApprovalForbidden, Decision, DemoOrderStatus,
    requested_approval_actions, requested_shipping_address,
)
from core.conversation_state import extract_order_ids
from core.knowledge_scope import search_context
from core.refund_history import RefundCandidate, RefundReference, RefundResume

load_dotenv()

logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO")),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

BANNER = r"""
    ʕ•ᴥ•ʔ  ʕ•ᴥ•ʔ  ʕ•ᴥ•ʔ
   ╔══════════════════════╗
   ║   EchoMind  v2.0     ║
   ║   智能客服 AI 系统    ║
   ╚══════════════════════╝
    ʕ•ᴥ•ʔ  ʕ•ᴥ•ʔ  ʕ•ᴥ•ʔ
"""

# ── 全局组件（lifespan 中初始化）─────────────────────────────────────────────
_orchestrator = None
_memory       = None
_tool_manager = None
_monitor      = None
_evaluator    = None
_eval_orchestrator = None
_eval_tool_manager = None
_skill_manager = None
_profile_updater = None
_mcp_client = None
from evaluation.jobs import EvaluationJobs
_eval_jobs = EvaluationJobs()

def _anthropic_cfg() -> Dict[str, Any]:
    key = os.getenv("ANTHROPIC_API_KEY", "")
    if not key:
        raise RuntimeError("未设置 ANTHROPIC_API_KEY")
    cfg: Dict[str, Any] = {
        "api_key":  key,
        "model":    os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022").strip(),
    }
    base_url = os.getenv("ANTHROPIC_BASE_URL", "").strip()
    if base_url:
        cfg["base_url"] = base_url
    return cfg


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _eval_orchestrator, _eval_tool_manager, _orchestrator, _memory, _tool_manager, _monitor, _evaluator, _skill_manager, _profile_updater, _mcp_client

    from core.access import identity
    identity("")  # 启动时验证生产鉴权配置
    print(BANNER, flush=True)

    from agents.agent_orchestrator import AgentOrchestrator, Request, build_shared_rag_tools
    from core.intent_recognizer import IntentRecognizer
    from evaluation.evaluator import EndToEndEvaluator
    from tooling.knowledge_base import KnowledgeBase
    from tooling.tool_manager import MCPToolManager, Tool
    from memory.conversation_memory import MemoryManager
    from monitor.performance_monitor import PerformanceMonitor
    from core.skill_loader import SkillManager

    cfg = _anthropic_cfg()
    logger.info(f"模型: {cfg['model']}  base_url: {cfg.get('base_url', '(官方)')}")

    # 意图识别器（Orchestrator 内部也会创建，这里单独暴露给 Evaluator）
    recognizer = IntentRecognizer(
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
    )

    # Skills：启动时从目录加载业务能力说明，并在 Agent 调用 LLM 时动态注入。
    # 读取环境变量 ECHOMIND_SKILLS_DIR 作为 Skills 目录。如果没有设置，就使用项目根目录下的 skills 文件夹
    skills_dir = os.getenv("ECHOMIND_SKILLS_DIR", str(pathlib.Path(_ROOT) / "skills"))
    _skill_manager = SkillManager(
        root_dir=skills_dir,   # 告诉它从哪个目录找 Skill 文件。
        # 设置最多提供多少字符的 Skill 提示文字，默认 5000
        max_prompt_chars=int(os.getenv("ECHOMIND_SKILLS_MAX_PROMPT_CHARS", "5000")),
    )
    # 让管理器读取并加载目录中的 Skill
    _skill_manager.load()

    # Agent 编排器
    _orchestrator = AgentOrchestrator(
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
        skill_manager=_skill_manager,
    )

    # 记忆管理器（Redis 工作记忆 + ChromaDB 情景记忆/用户画像）
    _memory = MemoryManager(
        redis_url=os.getenv("REDIS_URL", "redis://redis:6379/0"),
        chroma_host=os.getenv("CHROMA_HOST", "chromadb"),
        chroma_port=int(os.getenv("CHROMA_PORT", "8000")),
        chroma_path=os.getenv("CHROMA_PERSIST_DIRECTORY", "/app/data/chroma"),
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
    )

    # MCP 工具管理器 + RAG 知识库（基于 ChromaDB 的真实检索）
    _tool_manager = MCPToolManager(
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
    )

    # 创建一个 KnowledgeBase 实例,并把它赋给变量 kb.有连接 ChromaDB 所需的配置
    kb = KnowledgeBase(
        chroma_host=os.getenv("CHROMA_HOST", "chromadb"),
        chroma_port=int(os.getenv("CHROMA_PORT", "8000")),
        chroma_path=os.getenv("CHROMA_PERSIST_DIRECTORY", "/app/data/chroma"),
    )
    logger.info(f"知识库已加载: {await kb.doc_count_async()} 个文档片段")

    def knowledge_fallback(params: Dict[str, Any], context: Optional[Dict[str, Any]], error: str):
        query = params.get("query", "")
        return [{
            "title": "知识库降级结果",
            "content": f"知识库暂时不可用，未能完成对“{query}”的语义检索。请稍后重试，或转人工客服确认。",
            "score": 0.0,
            "fallback": True,
            "error": error,
        }]

    # 这段代码是在把知识库搜索工具登记到 _tool_manager 里，供后续按名称查找和调用。
    _tool_manager.register(Tool(
        # 指定工具名和用途说明，供工具管理器识别，也可能展示给调用方
        name="knowledge_search",
        description="搜索知识库（向量与 BM25 混合召回）",
        # 登记真正负责搜索的方法。这里没有括号，所以是保存方法引用，并没有调用它。
        # kb.search_handler 是绑定方法，已经关联了 kb 这个实例；管理器调用它时，只需传入约定的参数
        handler=kb.search_handler,
        # 规定工具参数格式
        schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 1, "maxLength": 2000},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 20},
            },
            "required": ["query"],
        },
        supports_rerank=True,
        hybrid_retrieval=True,
        fallback=knowledge_fallback,
    ))

    from tooling.mcp_client import StandardMCPClient, load_servers
    from tooling.mcp_server import configure
    configure(kb, _tool_manager)
    mcp_config = pathlib.Path(os.getenv("MCP_SERVERS_CONFIG", str(pathlib.Path(_ROOT) / "config/mcp_servers.json")))
    enabled = os.getenv("MCP_EXTERNAL_ENABLED", "true").lower() in {"1", "true", "yes"}
    _mcp_client = StandardMCPClient(_tool_manager, load_servers(mcp_config) if enabled else [], _refresh_agent_tools)
    _refresh_agent_tools()
    await _mcp_client.start()

    # 性能监控（可选启动 Prometheus）
    prom_port = int(os.getenv("PROMETHEUS_PORT", "0")) or None
    _monitor = PerformanceMonitor(
        orchestrator=_orchestrator,
        tool_manager=_tool_manager,
        interval_s=float(os.getenv("MONITOR_INTERVAL", "10")),
        webhook_url=os.getenv("ALERT_WEBHOOK_URL") or None,
        prometheus_port=prom_port,
    )
    await _monitor.start()

    # 评测与线上使用独立路由状态、工具缓存和熔断器。
    _eval_tool_manager = _tool_manager.fork()
    _eval_orchestrator = AgentOrchestrator(api_key=cfg["api_key"], base_url=cfg.get("base_url"),
        model=cfg["model"], skill_manager=_skill_manager)
    _refresh_agent_tools()
    _evaluator = EndToEndEvaluator(
        orchestrator=_eval_orchestrator,
        recognizer=recognizer,
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
        baseline_path=os.getenv("EVAL_BASELINE_PATH", "/app/data/eval/baseline.json"),
    )

    from core.concurrency import ProfileUpdater
    _profile_updater = ProfileUpdater(_memory, workers=int(os.getenv("PROFILE_UPDATE_WORKERS", "4")))
    _profile_updater.start()
    logger.info("EchoMind 已就绪")
    async with standard_mcp_server.session_manager.run():
        try:
            yield
        finally:
            await _eval_jobs.close()
            await _profile_updater.close()
            await _mcp_client.close()
            await _monitor.stop()
            if _memory is not None:
                await _memory.close()
            configure(None)
            logger.info("EchoMind 已关闭")


def _refresh_agent_tools():
    from agents.tools import build_shared_rag_tools
    if _orchestrator is not None and _tool_manager is not None:
        tools = build_shared_rag_tools(_tool_manager)
        if _mcp_client is not None:
            tools.update(_mcp_client.agent_tools())
        _orchestrator.set_shared_tools(tools)
    if _eval_orchestrator is not None:
        from dataclasses import replace
        for name in list(_eval_tool_manager._tools):
            if name not in _tool_manager._tools:
                _eval_tool_manager.unregister(name)
        for name, tool in _tool_manager._tools.items():
            if name not in _eval_tool_manager._tools or _eval_tool_manager._tools[name].handler is not tool.handler or _eval_tool_manager._tools[name].schema != tool.schema:
                _eval_tool_manager.register(replace(tool))
        eval_tools = build_shared_rag_tools(_eval_tool_manager)
        if _mcp_client is not None:
            eval_tools.update(_mcp_client.agent_tools(_eval_tool_manager))
        _eval_orchestrator.set_shared_tools({name: spec for name, spec in eval_tools.items() if spec.retry_safe})


from tooling.mcp_server import http_app as standard_mcp_app, server as standard_mcp_server


# ── FastAPI ───────────────────────────────────────────────────────────────────
app = FastAPI(
    title="EchoMind 智能客服",
    version="2.0.0",
    lifespan=lifespan,
    docs_url="/docs",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def access_control(request: HTTPRequest, call_next):
    from core.access import identity
    from fastapi.responses import JSONResponse
    
    # 没报错代表有token 
    try:
        # 鉴别token
        account = identity(request.headers.get("authorization", ""))
    except (ValueError, TypeError):
        return JSONResponse({"detail": "服务鉴权配置无效"}, status_code=503)
    # 把账号信息挂到本次请求上
    request.state.account = account
    if account is not None and request.url.path != "/health" and request.method != "OPTIONS":

        if not account:
            return JSONResponse({"detail": "需要有效 Bearer Token"}, status_code=401)
        
        # 判断当前路径是否属于普通用户允许访问的路径，并把结果保存到 reader
        approval_status = request.method == "GET" and request.url.path.rsplit("/", 1)[0] == "/approvals"
        reader = approval_status or request.url.path in {"/chat", "/search", "/knowledge/stats", "/skills", "/mcp", "/mcp/"}
        if not reader and account["role"] != "admin":
            return JSONResponse({"detail": "该接口需要管理员权限"}, status_code=403)
    is_chat = request.url.path == "/chat" and request.method == "POST"
    started = time.monotonic()
    # 如果是聊天请求，而且监控对象及对应计数器存在，就把 requests_total 加 1，表示收到了一次聊天请求。
    if is_chat and _monitor is not None and "requests_total" in _monitor._prom:
        _monitor._prom["requests_total"].inc()
    response = await call_next(request)
    if is_chat:
        elapsed = (time.monotonic() - started) * 1000                   # 换算成毫秒
        response.headers["Server-Timing"] = f"chat;dur={elapsed:.1f}"   # 在响应头里写入服务端耗时
        if _monitor is not None and "chat_latency_ms" in _monitor._prom:
            _monitor._prom["chat_latency_ms"].labels(status=str(response.status_code)).observe(elapsed)
    return response


# 定义了聊天接口接收的字段
# ── 请求/响应模型 ─────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    message:     str = Field(min_length=1, max_length=12000)
    client_request_id: Optional[str] = Field(default=None, min_length=1, max_length=128)
    user_id:     str = "anonymous"
    conv_id:     Optional[str] = None


class ChatResponse(BaseModel):
    conv_id:     str
    request_id:  str = ""
    response:    str
    intent:      str
    intent_group: str = "other"
    agent_type:  str
    agent_types: List[str] = Field(default_factory=list)
    primary_agent: str = ""
    supporting_agents: List[str] = Field(default_factory=list)
    tools_used: List[str] = Field(default_factory=list)
    routing_reason: str = ""
    routing_confidence: float = 0.0
    escalated:   bool
    latency_ms:  float
    knowledge_used: bool = False
    citations: List[PolicyCitation] = Field(default_factory=list)
    refund_resume: Optional[RefundResume] = None
    approval: Optional[Approval] = None
    entities: Dict[str, List[str]] = Field(default_factory=dict)
    intent_confidence: float = 0.0
    intent_source_scores: Dict[str, float] = Field(default_factory=dict)
    intent_embedding_source: str = "local-ngram"
    status: Literal["success", "partial", "failed"] = "success"
    retryable: bool = False
    error_code: Optional[str] = None


class ToolTraceResponse(BaseModel):
    request_id: str
    found: bool
    trace: Dict[str, Any] = Field(default_factory=dict)


class RecentToolTracesResponse(BaseModel):
    items: List[Dict[str, Any]] = Field(default_factory=list)


# ── 路由 ──────────────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    if _orchestrator is None:
        raise HTTPException(503, "服务未就绪")
    return {"status": "ok", "agents": {} if os.getenv("ECHOMIND_API_TOKENS") else _orchestrator.get_stats()}


@app.get("/skills", tags=["Skills"])
async def skills_summary():
    """查看当前已加载的 Skills，便于确认热加载结果和排查解析错误。"""
    if _skill_manager is None:
        raise HTTPException(503, "Skills 未初始化")
    return _skill_manager.summary()


@app.post("/skills/reload", tags=["Skills"])
async def reload_skills():
    """运行时重新扫描 Skill 目录，不需要重启服务。"""
    if _skill_manager is None:
        raise HTTPException(503, "Skills 未初始化")
    _skill_manager.reload()
    if _orchestrator is not None:
        _orchestrator.set_skill_manager(_skill_manager)
    return _skill_manager.summary()


async def _resume_refund(user_id: str, reference: RefundReference, authenticated: bool):
    if not authenticated:
        return RefundResume("needs_login"), "请用已认证的账号查询历史退款事项。", None
    records = await _memory.find_refund_records(user_id, reference)
    if not records:
        return RefundResume("not_found"), "暂未找到可续接的退款记录。请提供订单号和要处理的退款问题。", None
    if len(records) == 1:
        return RefundResume("resumed", record=records[0]), "", None

    candidates = [RefundCandidate(record.order_id, record.entities.get("product", []), record.updated_at)
                  for record in records[:5]]
    choices = "\n".join(
        f"{index}. 订单 #{item.order_id}{'（' + '、'.join(item.product) + '）' if item.product else ''}"
        for index, item in enumerate(candidates, 1)
    )
    pending = {"order_ids": [record.order_id for record in records], "message": reference.message,
               "expires_at": time.time() + 15 * 60}
    answer = f"找到多笔历史退款事项，请回复序号或完整订单号确认。\n\n{choices}"
    return RefundResume("needs_confirmation", candidates=candidates), answer, pending


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, http_request: HTTPRequest):
    """
    主对话接口。完整流程：
      记忆读取 → 意图识别 → Agent 路由 → 执行 → 记忆写入
    """
    if _orchestrator is None or _memory is None:
        raise HTTPException(503, "服务未就绪")

    # 从当前 HTTP 请求的 state 中读取 account
    account = getattr(http_request.state, "account", None)
    actions = requested_approval_actions(req.message)
    action = actions[0] if len(actions) == 1 else None
    # 也就是说，配置了 Token 身份认证时，后端用 Token 对应的账号确定用户身份，而不是直接信任请求正文里传来的 user_id
    if account:
        req.user_id = account["user_id"]
    elif actions:
        raise HTTPException(401, "请用已认证的账号提交审批申请")
    from agents.agent_orchestrator import Request as OrcReq

    client_id = req.client_request_id or str(uuid.uuid4())
    conv_id = req.conv_id or str(uuid.uuid5(uuid.NAMESPACE_URL, req.user_id + ":" + client_id))
    started = time.monotonic()

    def render(reply):
        if reply.status == "failed":
            from fastapi.responses import JSONResponse
            return JSONResponse(reply.model_dump(), status_code=503)
        return reply

    from core.concurrency import ConversationBusyError, LeaseLostError
    try:
        async with asyncio.timeout(50), _memory.conversation(req.user_id, conv_id):
            # 这段代码是在决定：**本次请求直接返回以前保存的结果，还是继续执行后面的聊天流程
            receipt = await _memory.get_turn_receipt(req.user_id, conv_id, client_id)  # 获取回执
            if receipt:
                # 问的问题不一摸一样
                if receipt["message"] != req.message:
                    raise HTTPException(409, "同一 client_request_id 不能用于不同消息")
                # 这个问题以前问过且问的一摸一样，就取出回答
                previous = ChatResponse(**receipt["response"])
                if not account and previous.approval:
                    raise HTTPException(401, "请用已认证的账号查看审批申请")
                if not account and previous.refund_resume and previous.refund_resume.status != "needs_login":
                    raise HTTPException(401, "请用已认证的账号查询历史退款事项")
                if previous.status != "failed" or not previous.retryable:
                    return render(previous)
            approvals = _memory.approvals if account else None
            if approvals:
                # Recover an already-persisted proposal even if the chat receipt was interrupted.
                existing = await approvals.for_request(req.user_id, conv_id, client_id, req.message)
                if existing:
                    return ChatResponse(
                        conv_id=conv_id, request_id=existing.request_id, response=existing.message(),
                        intent="request", intent_group="request", escalated=False,
                        agent_type="billing" if existing.action == TICKET_ACTION else "general",
                        latency_ms=round((time.monotonic() - started) * 1000, 1), approval=existing,
                    )
            # 1. 读取记忆上下文( 按用户和会话取旧记录，再找与当前问题有关的历史 )
            # 在处理当前问题前，读取这个用户、这个会话已有的记忆，并整理成一个 MemoryContext 对象
            mem_ctx = await _memory.get_context(req.user_id, conv_id, query=req.message)
            session_state = mem_ctx.state if isinstance(mem_ctx.state, dict) else {}
            address = requested_shipping_address(req.message) if action == ADDRESS_ACTION else None
            address_orders = extract_order_ids(req.message) if action == ADDRESS_ACTION else []
            approval_clarification = ""
            if len(actions) > 1:
                approval_clarification = "检测到多种审批请求。请每次只提交一项操作。"
            elif action == ADDRESS_ACTION and (len(address_orders) != 1 or not address):
                approval_clarification = "请在同一条消息中提供唯一的订单号和新收货地址，例如：把订单 #12345 的收货地址改为某市某路 1 号。"
            if approval_clarification:
                response = ChatResponse(
                    conv_id=conv_id, request_id=str(uuid.uuid4()), response=approval_clarification,
                    intent="request", intent_group="request", agent_type="general", escalated=False,
                    latency_ms=round((time.monotonic() - started) * 1000, 1),
                    routing_reason="审批事项待确认",
                )
                await _memory.commit_turn(req.user_id, conv_id, client_id, req.message, response.model_dump(),
                                          state=session_state)
                return response
            resume = None
            reference = None if action else RefundReference.parse(req.message, session_state)
            if reference:
                resume, prompt, pending = await _resume_refund(req.user_id, reference, bool(account))
                if prompt:
                    state = dict(session_state)
                    state.pop("refund_pending", None)
                    if pending:
                        state["refund_pending"] = pending
                    response = ChatResponse(
                        conv_id=conv_id, request_id=str(uuid.uuid4()), response=prompt, intent="refund",
                        intent_group="billing", agent_type="general", escalated=False,
                        latency_ms=round((time.monotonic() - started) * 1000, 1),
                        routing_reason="历史退款事项确认", refund_resume=resume,
                    )
                    await _memory.commit_turn(req.user_id, conv_id, client_id, req.message, response.model_dump(),
                                              state=state)
                    return response

            # 先解析追问和切单，再将同一事项的历史交给意图识别和 Agent。
            orch_req = OrcReq(
                message=reference.message if resume else req.message,
                user_id=req.user_id,
                conv_id=conv_id,
                context=mem_ctx.to_prompt_text(),
                history=mem_ctx.agent_history(),
                conversation_state=resume.record.conversation_state() if resume else session_state,
                refund_history_record=resume.record if resume else None,
                approval_action=action,
            )
            # 追问补全
            orch_req.prepare_context()

            intent_result = await _orchestrator.recognize_intent(
                orch_req.refund_turn.message, history=orch_req.history[-5:] if orch_req.history else None,
            )

            # 把已经识别出来的意图结果写进当前请求 orch_req
            orch_req.set_intent(intent_result)

            if approvals and action:
                async def propose_approval(tool_action, args):
                    if tool_action != action:
                        raise ValueError("工具与本轮明确申请的操作不一致")
                    order_id = args.get("order_id")
                    if action == PASSWORD_RESET_ACTION:
                        reason = RESET_REASONS[args["reason_code"]]
                    elif action == ADDRESS_ACTION:
                        if address_orders != [order_id]:
                            raise ValueError("订单号必须与用户本轮提供的订单号一致")
                        reason = "用户申请修改收货地址"
                    else:
                        if orch_req.entities.get("order_id") != [order_id]:
                            raise ValueError("请由用户提供并确认唯一的订单号")
                        reason = args["reason"].strip()
                        if not reason:
                            raise ValueError("请提供工单原因")
                    return await approvals.propose(req.user_id, conv_id, client_id, orch_req.request_id,
                                                   req.message, order_id, reason, action=action, new_address=address)
                orch_req.propose_approval = propose_approval

            # 给可能修改外部数据的工具加一道“执行前保护
            async def before_unsafe_tool(name):
                # 在产生副作用之前持久化；超时/崩溃后同一 ID 不会重放未知结果。
                marker = ChatResponse(conv_id=conv_id, request_id=orch_req.request_id,
                    response="该请求涉及可能修改数据的工具，请先核验执行结果再发起新的请求。",
                    intent=intent_result.intent.value, agent_type="unknown", escalated=False,
                    latency_ms=(time.monotonic() - started) * 1000,
                    status="failed", retryable=False, error_code="tool_outcome_unknown")
                # 把标记和原消息一起提交。这样如果工具调用期间进程崩溃，或响应没能正常提交，下次用相同的消息编号和正文请求时，
                # 服务端可以读到这张不可重试的回执，避免盲目重复调用工具。
                await _memory.commit_turn(req.user_id, conv_id, client_id, req.message, marker.model_dump())
            orch_req.before_unsafe_tool = before_unsafe_tool

            # 3. 执行（这次编排执行的汇总结果）（根据请求内容选择专门的 Agent）
            result = await _orchestrator.run(orch_req)

            answer = result.response
            if resume and result.status != "failed":
                answer = f"已续接订单 #{resume.record.order_id} 的历史退款咨询。实际退款状态待业务系统核验。\n\n{answer}"
            if orch_req.approval:
                answer = orch_req.approval.message()
            response = ChatResponse(
                conv_id=conv_id,
                request_id=result.request_id,
                response=answer,
                intent=result.intent.value if result.intent else "other",
                intent_group=intent_result.intent_group,
                agent_type=result.agent_type.value,
                agent_types=[agent_type.value for agent_type in result.agent_types],
                primary_agent=result.primary_agent.value if result.primary_agent else result.agent_type.value,
                supporting_agents=[agent_type.value for agent_type in result.supporting_agents],
                tools_used=result.tools_used,
                routing_reason=result.routing_reason,
                routing_confidence=result.routing_confidence,
                escalated=result.escalated,
                latency_ms=round((time.monotonic() - started) * 1000, 1),
                knowledge_used=any(
                    t.get("tool_name") == "search_knowledge_base" and t.get("result_success") is True for t in result.tool_traces),
                citations=result.citations,
                refund_resume=resume,
                approval=orch_req.approval,
                entities=orch_req.entities,
                intent_confidence=round(intent_result.confidence, 4),
                intent_source_scores=intent_result.source_scores,
                intent_embedding_source=getattr(intent_result, "embedding_source", "local-ngram"),
                status=result.status,
                retryable=result.retryable,
                error_code=result.error_code,
            )
            # 先把消息、响应、工具轨迹和会话状态提交到 Redis
            await _memory.commit_turn(req.user_id, conv_id, client_id, req.message, response.model_dump(),
                                      _orchestrator.get_tool_trace(result.request_id), state=orch_req.conversation_state,
                                      archive_refund=bool(account))
            # 如果本轮不是 failed，且画像更新器存在，就把“更新这个用户画像”的任务放进后台队列
            if response.status != "failed" and _profile_updater is not None:
                _profile_updater.submit(req.user_id, conv_id)
            
            # 把已经生成的 reply 包装成 HTTP 响应
            return render(response)
    except TimeoutError as ex:
        raise HTTPException(504, "本轮处理超过 50 秒，请使用相同 client_request_id 重试") from ex
    except (ConversationBusyError, LeaseLostError) as ex:
        raise HTTPException(503, str(ex)) from ex
    except ApprovalConflict as ex:
        raise HTTPException(409, str(ex)) from ex


ApprovalID = Annotated[str, Path(pattern=r"^[0-9a-f]{32}$")]
DemoOrderID = Annotated[str, Path(pattern=r"^[A-Za-z0-9_-]{4,32}$")]


class ReviewApproval(BaseModel):
    decision: Decision
    note: str = Field(default="", max_length=500)


class DemoOrderInput(BaseModel):
    owner_user_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]
    status: DemoOrderStatus


def _approval_access(request: HTTPRequest, *, reviewer: bool = False):
    account = getattr(request.state, "account", None)
    if not account:
        raise HTTPException(401, "请用已认证的账号访问审批")
    if reviewer and account["role"] != "admin":
        raise HTTPException(403, "办理审批需要管理员权限")
    if _memory is None:
        raise HTTPException(503, "服务未就绪")
    return _memory.approvals, account


@app.put("/approvals/demo-orders/{order_id}", tags=["审批"])
async def configure_demo_order(order_id: DemoOrderID, body: DemoOrderInput, request: HTTPRequest):
    """在开发环境维护模拟订单归属和发货状态，供地址变更审批演示。"""
    store, _ = _approval_access(request, reviewer=True)
    if os.getenv("ECHOMIND_ENV", "development").lower() != "development":
        raise HTTPException(404, "模拟订单仅在开发环境可用")
    await store.orders.configure(order_id, body.owner_user_id, body.status)
    return {"order_id": order_id, **await store.orders.get(order_id)}


@app.get("/approvals/demo-orders/{order_id}", tags=["审批"])
async def get_demo_order(order_id: DemoOrderID, request: HTTPRequest):
    store, _ = _approval_access(request, reviewer=True)
    if os.getenv("ECHOMIND_ENV", "development").lower() != "development":
        raise HTTPException(404, "模拟订单仅在开发环境可用")
    order = await store.orders.get(order_id)
    if not order:
        raise HTTPException(404, "模拟订单不存在")
    return {"order_id": order_id, **order}


@app.get("/approvals", response_model=list[Approval], tags=["审批"])
async def list_approvals(request: HTTPRequest, limit: int = Query(default=20, ge=1, le=100)):
    store, _ = _approval_access(request, reviewer=True)
    return await store.recent(limit)


@app.get("/approvals/{approval_id}", response_model=Approval, tags=["审批"])
async def approval_status(approval_id: ApprovalID, request: HTTPRequest):
    store, account = _approval_access(request)
    record = await store.get(approval_id)
    if record is None or (account["role"] != "admin" and record.requested_by != account["user_id"]):
        raise HTTPException(404, "审批申请不存在")
    return record


@app.post("/approvals/{approval_id}/decision", response_model=Approval, tags=["审批"])
async def decide_approval(approval_id: ApprovalID, body: ReviewApproval, request: HTTPRequest):
    store, account = _approval_access(request, reviewer=True)
    try:
        async with asyncio.timeout(8):
            record = await store.decide(approval_id, account["user_id"], body.decision, body.note.strip())
    except ApprovalForbidden as ex:
        raise HTTPException(403, str(ex)) from ex
    except ApprovalConflict as ex:
        raise HTTPException(409, str(ex)) from ex
    except ApprovalBusy as ex:
        raise HTTPException(503, str(ex)) from ex
    except (TimeoutError, RedisError) as ex:
        raise HTTPException(503, {
            "approval_id": approval_id, "status": "outcome_unknown", "message": "请查询审批记录以核验执行结果",
        }) from ex
    if record is None:
        raise HTTPException(404, "审批申请不存在")
    return record


@app.get("/monitor")
async def monitor_summary():
    """实时监控摘要：Agent 成功率、工具统计、告警、优化建议。"""
    if _monitor is None:
        raise HTTPException(503, "服务未就绪")
    return _monitor.summary()


@app.get("/trace/tool/{request_id}", response_model=ToolTraceResponse)
async def get_tool_trace(request_id: str):
    """查看某次请求的工具调用明细。"""
    if _orchestrator is None:
        raise HTTPException(503, "服务未就绪")
    trace = await _memory.get_trace(request_id) if _memory else None
    trace = trace or _orchestrator.get_tool_trace(request_id)
    return ToolTraceResponse(
        request_id=request_id,
        found=trace is not None,
        trace=trace or {},
    )


@app.get("/trace/tools", response_model=RecentToolTracesResponse)
async def list_recent_tool_traces(limit: int = 20):
    """查看最近 N 次请求的工具调用明细。"""
    if _orchestrator is None:
        raise HTTPException(503, "服务未就绪")
    return RecentToolTracesResponse(items=await _memory.recent_traces(limit) if _memory else _orchestrator.get_recent_tool_traces(limit=limit))


@app.get("/metrics")
async def prometheus_metrics():
    """Prometheus 指标入口。"""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/search")
async def search(
    query: str = Query(min_length=1, max_length=2000),
    top_k: int = Query(default=5, ge=1, le=20),
    product: Optional[str] = Query(default=None, min_length=1, max_length=120),
    channel: Optional[str] = Query(default=None, min_length=1, max_length=120),
    as_of: Optional[date] = Query(default=None),
):
    """
    按适用范围过滤，BM25 与向量并行召回，RRF 融合后对前部候选重排。
    展示 MCP 工具调用的核心亮点。
    """
    if _tool_manager is None:
        raise HTTPException(503, "服务未就绪")
    result = await _tool_manager.search_with_rewrite(
        "knowledge_search", query, top_k=top_k,
        context=search_context(product=product, channel=channel, as_of=as_of),
    )
    return {"query": query, "results": result.data, "reranked": result.reranked}


class DocInput(BaseModel):
    """单篇文档输入。"""
    title:   str
    content: str
    document_id: Optional[str] = None
    product: Optional[str] = Field(default=None, min_length=1, max_length=120)
    channel: Optional[str] = Field(default=None, min_length=1, max_length=120)
    effective_from: Optional[date] = None
    effective_to: Optional[date] = None

# 整个请求要有一个 documents 字段
class BatchDocInput(BaseModel):
    """批量文档导入请求体。"""
    documents: List[DocInput]


class EvalIntentInput(BaseModel):
    """意图识别评测用例。"""
    message: str
    expected_intent: str
    context: Optional[Dict[str, Any]] = None


class EvalDialogInput(BaseModel):
    """对话质量评测用例。question 单轮,turns 多轮。"""
    question: Optional[str] = None
    reference_answer: Optional[str] = Field(default=None, max_length=12000)
    evidence: Optional[str] = Field(default=None, max_length=20000)
    turns: Optional[List[str]] = Field(default=None, max_length=50)
    user_id: Optional[str] = None
    conv_id: Optional[str] = None
    expected_agent: Optional[Literal["general", "technical", "billing", "escalation"]] = None
    expected_intent: Optional[str] = None
    required_tools: List[str] = Field(default_factory=list, max_length=20)
    expected_entities: Dict[str, List[str]] = Field(default_factory=dict)


class EvalRunInput(BaseModel):
    """评测请求。为空时使用内置默认用例。"""
    intent_cases: Optional[List[EvalIntentInput]] = Field(default=None, max_length=200)
    dialog_cases: Optional[List[EvalDialogInput]] = Field(default=None, max_length=100)

# 用于批量导入文档到知识库
@app.post("/knowledge/add", tags=["知识库"])
# title:str  content:str  document_id:Optional[str] = None
async def add_knowledge(body: BatchDocInput):
    """
    批量导入文档到知识库。

    Markdown 按标题分段，正文切片后存入 ChromaDB。可传 product、channel、
    effective_from 和 effective_to，生效和失效日期都包含当天。
    同名政策可按产品、渠道、生效日保留多个版本；传 document_id 可明确更新某个版本。

    示例请求体：
    ```json
    {
      "documents": [
        {"title": "退款政策", "content": "用户在购买后 7 天内可以申请无理由退款..."},
        {"title": "配送说明", "content": "标准配送 3-5 个工作日..."}
      ]
    }
    ```
    """
    # 从工具管理器中查找 knowledge_search 工具。如果工具管理器或这个工具不存在，就返回 503，表示知识库没有初始化好
    tool = _tool_manager._tools.get("knowledge_search") if _tool_manager else None
    if tool is None:
        raise HTTPException(503, "知识库未初始化")
    # 取出绑定在 tool.handler 上的对象，也就是实际负责知识库操作的对象 kb。后面通过它导入文档和查询文档总量。
    kb = tool.handler.__self__
    try:
        # 逐个把请求中的文档对象转成字典，再交给知识库异步导入。`exclude_none=True` 表示省略值为 None 的字段
        # 文档会由 add_documents_async() 按项目规则处理，例如切片并存入 ChromaDB。`count` 是这次写入的文档片段数
        count = await kb.add_documents_async(
                        [d.model_dump(exclude_none=True) for d in body.documents]
        )
    except ValueError as ex:
        raise HTTPException(400, str(ex)) from ex
    # 无论导入成功还是发生错误，都会让 knowledge_search 相关缓存失效，避免之后的搜索继续使用旧数据
    finally:
        _tool_manager.invalidate_cache("knowledge_search")
        if _eval_tool_manager is not None:
            _eval_tool_manager.invalidate_cache("knowledge_search")
    # added_chunks：本次处理出的片段数。 total_chunks：知识库当前的片段总数。
    total = await kb.doc_count_async()
    return {
        "message": f"成功导入 {count} 个文档片段", 
        "added_chunks": count, 
        "total_chunks": total
    }


@app.post("/knowledge/upload", tags=["知识库"])
async def upload_knowledge(
    file: UploadFile = File(...),
    product: Optional[str] = Form(default=None, min_length=1, max_length=120),
    channel: Optional[str] = Form(default=None, min_length=1, max_length=120),
    effective_from: Optional[date] = Form(default=None),
    effective_to: Optional[date] = Form(default=None),
):
    """
    上传文件导入知识库。

    支持格式：
    - `.txt` / `.md`：整个文件作为一篇文档，文件名作为标题
    - `.json`:JSON 数组格式，每篇可以声明自己的适用范围，优先于表单默认值

    文件大小限制:10MB
    """
    tool = _tool_manager._tools.get("knowledge_search") if _tool_manager else None
    if tool is None:
        raise HTTPException(503, "知识库未初始化")
    kb = tool.handler.__self__

    filename = file.filename or "unknown"
    if pathlib.Path(filename).suffix.lower() not in {".txt", ".md", ".json"}:
        raise HTTPException(400, "仅支持 .txt、.md、.json 文件")
    content = await file.read(10 * 1024 * 1024 + 1)
    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(413, "文件大小超过 10MB 限制")

    text = content.decode("utf-8", errors="ignore")
    filename = file.filename or "unknown"

    if filename.lower().endswith(".json"):
        import json as _json
        try:
            docs = _json.loads(text)
            if not isinstance(docs, list):
                raise HTTPException(400, "JSON 文件应为数组格式: [{title, content}, ...]")
        except _json.JSONDecodeError as e:
            raise HTTPException(400, f"JSON 解析失败: {e}")
    else:
        # txt / md：整个文件作为一篇文档
        title = filename.rsplit(".", 1)[0] if "." in filename else filename
        docs = [{"title": title, "content": text}]

    defaults = {key: value for key, value in {
        "product": product, "channel": channel, "effective_from": effective_from, "effective_to": effective_to,
    }.items() if value is not None}
    try:
        if any(not isinstance(doc, dict) for doc in docs):
            raise ValueError("每篇文档必须是 JSON 对象")
        validated = [DocInput.model_validate({**defaults, **doc}).model_dump(exclude_none=True) for doc in docs]
        count = await kb.add_documents_async(validated)
    except ValueError as ex:
        raise HTTPException(400, str(ex)) from ex
    finally:
        _tool_manager.invalidate_cache("knowledge_search")
        if _eval_tool_manager is not None:
            _eval_tool_manager.invalidate_cache("knowledge_search")
    total = await kb.doc_count_async()
    return {
        "message": f"文件 {filename} 导入成功",
        "added_chunks": count,
        "total_chunks": total,
    }


@app.get("/knowledge/stats", tags=["知识库"])
async def knowledge_stats():
    """查看知识库统计信息（文档片段总数）。"""
    tool = _tool_manager._tools.get("knowledge_search") if _tool_manager else None
    if tool is None:
        raise HTTPException(503, "知识库未初始化")
    kb = tool.handler.__self__
    return {"total_chunks": await kb.doc_count_async()}


@app.post("/eval/run", status_code=202)
async def run_eval(body: Optional[EvalRunInput] = None):
    # 如果评测器还没初始化，就返回 HTTP 503，说明服务未就绪
    if _evaluator is None:
        raise HTTPException(503, "服务未就绪")
    # 如果收到请求参数，就做一份深拷贝
    snapshot = body.model_copy(deep=True) if body else None
    try:
        return _eval_jobs.submit(lambda progress: _execute_eval(snapshot, progress))
    except RuntimeError as ex:
        raise HTTPException(429, str(ex)) from ex


@app.get("/eval/jobs/{job_id}")
async def get_eval_job(job_id: str):
    job = _eval_jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "评测任务不存在或已过期；服务重启后需要重新提交")
    return job


async def _execute_eval(body: Optional[EvalRunInput] = None, progress=None):
    """运行内置评测用例，返回评测报告。"""
    if _evaluator is None:
        raise HTTPException(503, "服务未就绪")
    from evaluation.evaluator import DEFAULT_DIALOG_CASES, DEFAULT_INTENT_CASES, IntentTestCase

    if body and body.intent_cases is not None:
        intent_cases = [
            IntentTestCase(
                message=c.message,
                expected_intent=c.expected_intent,
                context=c.context,
            )
            for c in body.intent_cases
        ]
    else:
        intent_cases = DEFAULT_INTENT_CASES

    if body and body.dialog_cases is not None:
        dialog_cases = [
            c.model_dump(exclude_none=True)
            for c in body.dialog_cases
        ]
    else:
        dialog_cases = DEFAULT_DIALOG_CASES

    report = await _evaluator.run(
        intent_cases=intent_cases,
        dialog_cases=dialog_cases,
        progress=progress,
    )
    return {
        "pass_rate":       report.pass_rate,
        "scope":           "orchestrator",
        "status":          report.status,
        "suite_id":        report.suite_id,
        "regression_note": report.regression_note,
        "valid_total":     report.valid_total,
        "evaluation_errors": report.evaluation_errors,
        "total":           report.total,
        "passed":          report.passed,
        "avg_scores":      report.avg_scores,
        "regressions":     report.regressions,
        "recommendations": report.recommendations,
        "results": [
            {
                "test_id": r.test_id,
                "passed": r.passed,
                "scores": r.scores,
                "detail": r.detail,
                "metadata": r.metadata,
            }
            for r in report.results
        ],
    }


class MCPCallInput(BaseModel):
    name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)


@app.get("/integrations/embedding", tags=["Embedding"])
async def embedding_status():
    if _orchestrator is None:
        raise HTTPException(503, "服务未就绪")
    return _orchestrator._intent_recognizer._embedding.status()


@app.get("/integrations/mcp", tags=["MCP"])
async def mcp_status():
    """查看外部标准 MCP 连接状态和已发现的白名单工具。"""
    if _mcp_client is None:
        raise HTTPException(503, "MCP 尚未初始化")
    return _mcp_client.summary()


@app.post("/integrations/mcp/call", tags=["MCP"])
async def mcp_call(body: MCPCallInput):
    """调试已配置的外部 MCP 工具，无需先调用 LLM。"""
    if _mcp_client is None or _tool_manager is None:
        raise HTTPException(503, "MCP 尚未初始化")
    if not _mcp_client.owns_tool(body.name):
        raise HTTPException(404, "MCP 工具未连接或未在配置白名单中")
    result = await _tool_manager.call(body.name, body.arguments)
    return {"success": result.success, "data": result.data, "error": result.error,
            "cached": result.cached, "latency_ms": round(result.latency_ms, 1)}


app.mount("/mcp", standard_mcp_app)


# ── 交互式 CLI ────────────────────────────────────────────────────────────────
async def _cli():
    print(BANNER)
    print("EchoMind CLI — 输入 quit 退出\n")

    from agents.agent_orchestrator import AgentOrchestrator, Request
    from memory.conversation_memory import MemoryManager, MsgRole
    from core.skill_loader import SkillManager

    cfg = _anthropic_cfg()
    skill_manager = SkillManager(
        root_dir=os.getenv("ECHOMIND_SKILLS_DIR", str(pathlib.Path(_ROOT) / "skills")),
        max_prompt_chars=int(os.getenv("ECHOMIND_SKILLS_MAX_PROMPT_CHARS", "5000")),
    )
    skill_manager.load()
    orch = AgentOrchestrator(
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
        skill_manager=skill_manager,
    )
    mem  = MemoryManager(
        redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
        chroma_host=os.getenv("CHROMA_HOST", "localhost"),
        chroma_port=int(os.getenv("CHROMA_PORT", "8000")),
        chroma_path=os.getenv("CHROMA_PERSIST_DIRECTORY", "/tmp/chroma"),
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
    )

    from tooling.tool_manager import MCPToolManager, Tool
    from tooling.knowledge_base import KnowledgeBase
    from tooling.mcp_client import StandardMCPClient, load_servers
    from agents.tools import build_shared_rag_tools
    manager = MCPToolManager(**cfg)
    kb = KnowledgeBase(chroma_host=os.getenv("CHROMA_HOST", "localhost"),
                       chroma_port=int(os.getenv("CHROMA_PORT", "8000")),
                       chroma_path=os.getenv("CHROMA_PERSIST_DIRECTORY", "/tmp/chroma"))
    manager.register(Tool(name="knowledge_search", description="本地知识库混合检索",
                          handler=kb.search_handler, schema={"type":"object", "properties":{
                              "query":{"type":"string"}, "top_k":{"type":"integer", "minimum":1}},
                              "required":["query"]}, supports_rerank=True, hybrid_retrieval=True))
    bridge = None
    def refresh():
        tools = build_shared_rag_tools(manager)
        if bridge is not None:
            tools.update(bridge.agent_tools())
        orch.set_shared_tools(tools)
    path = pathlib.Path(os.getenv("MCP_SERVERS_CONFIG", str(pathlib.Path(_ROOT) / "config/mcp_servers.json")))
    enabled = os.getenv("MCP_EXTERNAL_ENABLED", "true").lower() in {"1", "true", "yes"}
    bridge = StandardMCPClient(manager, load_servers(path) if enabled else [], refresh)
    refresh()
    await bridge.start()

    user_id, conv_id = "cli_user", str(uuid.uuid4())
    state = {}

    try:
        while True:
            try:
                msg = (await asyncio.to_thread(input, "你: ")).strip()
            except (EOFError, KeyboardInterrupt):
                print("\n再见 ʕ•ᴥ•ʔ")
                break
            if not msg or msg.lower() in ("quit", "exit", "退出"):
                print("再见 ʕ•ᴥ•ʔ")
                break

            ctx = await mem.get_context(user_id, conv_id, query=msg)
            req = Request(message=msg, user_id=user_id, conv_id=conv_id, context=ctx.to_prompt_text(),
                          history=ctx.agent_history(), conversation_state=state)
            result = await orch.run(req)
            if result.status != "failed":
                state = req.conversation_state
                metadata = {"task_id": state["task_id"]} if "task_id" in state else None
                await mem.add_message(user_id, conv_id, MsgRole.USER, msg, metadata)
                await mem.add_message(user_id, conv_id, MsgRole.ASSISTANT, result.response, metadata)

            print(f"\nEchoMind [{result.agent_type.value}]: {result.response}\n")
    finally:
        await bridge.close()
        await manager._client.close()
        await mem.close()


if __name__ == "__main__":
    if "--cli" in sys.argv:
        asyncio.run(_cli())
    else:
        uvicorn.run(
            "api.main:app",
            host=os.getenv("API_HOST", "0.0.0.0"),
            port=int(os.getenv("API_PORT", "8000")),
            reload=os.getenv("APP_ENV") == "development",
        )

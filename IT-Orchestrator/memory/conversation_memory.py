"""
亮点：多轮对话记忆管理

三级记忆架构，模拟人类记忆机制：
  1. 工作记忆（Redis）—— 当前会话的最近 N 条消息，毫秒级读写
  2. 情景记忆（ChromaDB）—— 跨会话的历史对话，按语义相似度检索
  3. 用户画像（ChromaDB）—— 从对话中提炼的长期偏好和实体

关键设计：
  - 上下文构建时三级记忆融合，按重要性 + 时效性排序
  - 工作记忆超过阈值时自动压缩（LLM 摘要），防止 context 爆炸
  - Embedding 由 ChromaDB 默认模型生成，LLM 用于摘要和画像提炼
"""
import hashlib
import asyncio
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

import chromadb
import redis.asyncio as redis
from redis.exceptions import WatchError
from anthropic import AsyncAnthropic

from core.llm_utils import extract_text_content
from core.approvals import ApprovalStore
from core.concurrency import KeyedLocks, redis_lease
from core.refund_history import HISTORY_FIELDS, RefundRecord, RefundReference

logger = logging.getLogger(__name__)

_SAVE_REFUND_RECORD = """
local incoming = cjson.decode(ARGV[1])
local raw = redis.call('GET', KEYS[1])
if raw then
    local current = cjson.decode(raw)
    for field, value in pairs(incoming.entities) do
        if incoming.sources[field] == incoming.source_request_id or not current.entities[field] then
            current.entities[field] = value
            current.sources[field] = incoming.sources[field]
        end
    end
    current.updated_at = incoming.updated_at
    current.source_conversation_id = incoming.source_conversation_id
    current.source_request_id = incoming.source_request_id
    incoming = current
end
local ttl = tonumber(ARGV[2])
local now = tonumber(ARGV[3])
redis.call('SETEX', KEYS[1], ttl, cjson.encode(incoming))
redis.call('ZADD', KEYS[2], now, incoming.order_id)
redis.call('ZREMRANGEBYSCORE', KEYS[2], '-inf', now - ttl)
redis.call('ZREMRANGEBYRANK', KEYS[2], 0, -tonumber(ARGV[4]) - 1)
redis.call('EXPIRE', KEYS[2], ttl)
"""


class MsgRole(Enum):
    USER      = "user"
    ASSISTANT = "assistant"
    SYSTEM    = "system"


@dataclass
class Message:
    role:       MsgRole
    content:    str
    timestamp:  datetime = field(default_factory=datetime.now)
    metadata:   Dict[str, Any] = field(default_factory=dict)


@dataclass
class MemoryContext:
    """传给 Agent 的完整上下文。"""
    recent_messages:  List[Message]   # 工作记忆：最近对话
    relevant_history: List[str]       # 情景记忆：语义相关的历史片段
    user_profile:     Dict[str, Any]  # 用户画像：偏好、常用实体
    summary:          str             # 当前会话摘要（压缩后）
    state: Dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def _clean(text: str) -> str:
        """移除 Unicode 代理字符，防止编码错误。"""
        return text.encode("utf-8", errors="ignore").decode("utf-8")

    def agent_history(self) -> List[Dict[str, str]]:
        history = []
        for message in self.recent_messages[-8:]:
            item = {"role": message.role.value, "content": self._clean(message.content)}
            if task_id := message.metadata.get("task_id"):
                item["task_id"] = task_id
            history.append(item)
        return history

    def to_prompt_text(self) -> str:
        """将记忆上下文格式化为 LLM 可用的文本。"""
        parts = []
        if self.summary:
            parts.append(f"[会话摘要]\n{self._clean(self.summary)}")
        if self.relevant_history:
            parts.append("[相关历史]\n" + "\n".join(f"- {self._clean(h)}" for h in self.relevant_history[:3]))
        if self.user_profile:
            parts.append(f"[用户画像]\n{json.dumps(self.user_profile, ensure_ascii=True)}")
        if self.recent_messages:
            parts.append("[最近对话]")
            for m in self.recent_messages[-8:]:
                parts.append(f"{m.role.value}: {self._clean(m.content)}")
        return "\n\n".join(parts)


class MemoryManager:
    """
    三级记忆管理器。

    工作记忆存 Redis(TTL 24h),情景记忆和用户画像存 ChromaDB(持久化)。
    """

    WORKING_MAX   = 20    # 工作记忆最大条数，超过则触发压缩
    COMPRESS_AT   = 15    # 达到此条数时压缩，保留摘要 + 最近 5 条
    HISTORY_TOP_K = 5     # 情景记忆检索返回条数
    SUMMARY_MAX_CHARS = 800
    PROFILE_DOC_PREFIX = "user_profile:"
    REFUND_HISTORY_TTL = 30 * 86400
    REFUND_HISTORY_LIMIT = 50

    def __init__(
        self,
        redis_url:    str = "redis://localhost:6379/0",
        chroma_host:  str = "localhost",
        chroma_port:  int = 8000,
        chroma_path:  str = "./data/chroma",
        api_key:      str = "",
        base_url:     Optional[str] = None,
        model:        str = "claude-3-5-sonnet-20241022",
    ):
        kwargs: Dict[str, Any] = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self._client = AsyncAnthropic(**kwargs)
        self._model  = model

        self._redis = redis.from_url(redis_url, decode_responses=True)
        self._request_locks = KeyedLocks()

        # ChromaDB：优先连接独立服务（docker compose 模式），连不上则降级为本地嵌入式
        try:
            # HttpClient 默认也会初始化 ChromaDB telemetry；显式关闭避免 posthog 兼容性错误日志。
            chroma = chromadb.HttpClient(
                host=chroma_host,
                port=chroma_port,
                settings=chromadb.Settings(anonymized_telemetry=False),
            )
            chroma.heartbeat()  # 测试连接
            logger.info(f"ChromaDB 已连接: {chroma_host}:{chroma_port}")
        except Exception as ex:
            if os.getenv("ECHOMIND_ENV", "development").lower() == "production":
                raise RuntimeError("生产环境记忆 ChromaDB 不可用，禁止切换到本地库") from ex
            logger.info(f"ChromaDB 服务不可用，使用本地嵌入式模式: {chroma_path}")
            chroma = chromadb.PersistentClient(
                path=chroma_path,
                settings=chromadb.Settings(anonymized_telemetry=False),
            )

        # 情景记忆：存储历史对话片段
        self._episodic = chroma.get_or_create_collection("episodic")
        # 用户画像：存储提炼出的偏好和实体
        self._profile  = chroma.get_or_create_collection("user_profile")

    @asynccontextmanager
    async def conversation(self, user_id: str, conv_id: str):
        # 哈希避免 user_id/conv_id 中的分隔符引起锁键碰撞
        # 给用户和会话生成同一个锁键
        digest = hashlib.sha256(json.dumps([self._safe_text(user_id), self._safe_text(conv_id)]).encode()).hexdigest()
        # 先取得进程内的锁
        async with self._request_locks.hold(digest):
            # 再取得 Redis 锁
            async with redis_lease(self._redis, f"lock:conversation:{digest}"):
                await self._migrate_legacy_keys(user_id, conv_id)
                yield

    @property
    def approvals(self) -> ApprovalStore:
        return ApprovalStore(self._redis)

    # ── 写入 ──────────────────────────────────────────────────────────────────

    # 生成回执键(turn_receipt:<会话哈希>:<消息编号哈希>)
    def receipt_key(self, user_id, conv_id, request_id):
        return "turn_receipt:" + self._conversation_id(user_id, conv_id) + ":" + hashlib.sha256(request_id.encode()).hexdigest()

    async def get_turn_receipt(self, user_id, conv_id, request_id):
        # receipt_key(...) 根据这三个值生成 Redis 键
        raw = await self._redis.get(self.receipt_key(user_id, conv_id, request_id))
        return json.loads(raw) if raw else None

    # 把本轮聊天结果写进 Redis
    async def commit_turn(self, user_id, conv_id, request_id, message, response, trace=None, *, state=None,
                          archive_refund=False):
        """原子保存一整轮及响应回执；由 conversation 锁保护。"""
        # 检查并迁移可能存在的旧格式会话数据，为后续写入做准备
        await self._migrate_legacy_keys(user_id, conv_id)

        refund_record = None
        if archive_refund and state and response.get("status") != "failed":
            state = dict(state)
            refund_record = self._refund_record(state, conv_id, response["request_id"])

        # 把一条消息转换成 JSON
        resume_info = response.get("refund_resume")
        bind_to_task = not resume_info or resume_info["status"] == "resumed"

        def raw(role, content):
            metadata = {"request_id": request_id}
            if bind_to_task and state and state.get("task_id"):
                metadata["task_id"] = state["task_id"]
            return json.dumps({
                "role": role, 
                "content": self._safe_text(content),
                "ts": datetime.now().isoformat(), 
                "metadata": metadata,
            })
        
        key = self._wm_key(user_id, conv_id)
        # 开启 Redis 事务 pipeline：先把多条写入命令排好，再由最后的 pipe.execute() 一起执行
        async with self._redis.pipeline(transaction=True) as pipe:
            # 只有状态不是 failed 时，才保存正常的对话消息和会话状态
            if response.get("status") != "failed":
                pipe.lpush(key, raw("user", message), raw("assistant", response["response"]))
                pipe.expire(key, 86400)
                if state is not None:
                    pipe.setex(self._state_key(user_id, conv_id), 86400, json.dumps(state))
                if refund_record:
                    index = self._refund_index(user_id)
                    pipe.eval(_SAVE_REFUND_RECORD, 2, self._refund_key(index, refund_record["order_id"]), index,
                              json.dumps(refund_record), self.REFUND_HISTORY_TTL, time.time(), self.REFUND_HISTORY_LIMIT)
            pipe.setex(self.receipt_key(user_id, conv_id, request_id), 86400,
                        json.dumps({"message": message, "response": response}))
            if trace:
                from core.redaction import redact
                encoded_trace = json.dumps(redact(trace))
                pipe.setex("trace:" + response["request_id"], 7 * 86400, encoded_trace)
                pipe.lpush("trace:recent", response["request_id"])
                pipe.ltrim("trace:recent", 0, 199)
            # 真正执行前面排队的 Redis 命令
            await pipe.execute()

    @staticmethod
    def _refund_record(state, conv_id, request_id):
        entities = state.get("entities", {})
        sources = state.get("sources", {})
        previous = state.get("refund_verified_sources", {})
        verified = {field: sources[field] for field in HISTORY_FIELDS if sources.get(field)
                    and (sources[field] == request_id or sources[field] == previous.get(field))}
        state["refund_verified_sources"] = verified
        orders = entities.get("order_id", [])
        if state.get("topic") != "refund" or len(orders) != 1 or "order_id" not in verified:
            return None
        return {
            "order_id": orders[0],
            "entities": {field: entities[field] for field in verified if entities.get(field)},
            "sources": verified,
            "source_conversation_id": conv_id,
            "source_request_id": request_id,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "status": "needs_verification",
        }

    async def find_refund_records(self, user_id: str, reference: RefundReference) -> list[RefundRecord]:
        index = self._refund_index(user_id)
        if reference.selected:
            order_ids = [reference.selected]
        elif reference.orders:
            order_ids = reference.orders
        else:
            order_ids = await self._redis.zrevrange(index, 0, self.REFUND_HISTORY_LIMIT - 1)
        if not order_ids:
            return []
        rows = await self._redis.mget([self._refund_key(index, order_id) for order_id in order_ids])
        records = [RefundRecord(**json.loads(raw)) for raw in rows if raw]
        return [record for record in records if reference.matches(record)]

    @classmethod
    def _refund_index(cls, user_id: str) -> str:
        digest = hashlib.sha256(cls._safe_text(user_id).encode()).hexdigest()
        return "refund_history:" + digest

    @staticmethod
    def _refund_key(index: str, order_id: str) -> str:
        return index + ":" + hashlib.sha256(order_id.encode()).hexdigest()

    async def get_trace(self, request_id):
        raw = await self._redis.get("trace:" + request_id)
        return json.loads(raw) if raw else None

    async def recent_traces(self, limit):
        keys = await self._redis.lrange("trace:recent", 0, max(1, min(limit, 200))-1)
        if not keys:
            return []
        rows = await self._redis.mget(["trace:" + key for key in keys])
        return [json.loads(row) for row in rows if row]

    async def maintain(self, user_id, conv_id):
        # 先尝试压缩会话，最多等 30 秒；压缩完成后再更新用户画像。
        # 若压缩超时，本次 maintain() 会失败，画像更新不会继续执行。
        # _compress 的快照与 WATCH 提交已保护一致性；生成摘要不占聊天锁。
        await asyncio.wait_for(self._compress(user_id, conv_id), 30)
        await self.update_profile(user_id, conv_id)

    async def add_message(
        self,
        user_id: str,
        conv_id: str,
        role:    MsgRole,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """将一条消息写入工作记忆，超阈值时自动压缩。"""
        user_id = self._safe_text(user_id)
        conv_id = self._safe_text(conv_id)
        clean_metadata = {
            self._safe_text(k): self._safe_metadata_value(v)
            for k, v in (metadata or {}).items()
        }
        msg = Message(role=role, content=self._safe_text(content), metadata=clean_metadata)
        await self._migrate_legacy_keys(user_id, conv_id)
        key = self._wm_key(user_id, conv_id)

        # 追加到 Redis 列表（左推，最新在前）
        await self._redis.lpush(key, json.dumps({
            "role":      msg.role.value,
            "content":   msg.content,
            "ts":        msg.timestamp.isoformat(),
            "metadata":  msg.metadata,
        }))
        await self._redis.expire(key, 86400)  # 24h TTL

        # 超过压缩阈值时触发压缩
        if await self._redis.llen(key) >= self.COMPRESS_AT:
            await self._compress(user_id, conv_id)

    async def update_profile(self, user_id: str, conv_id: str) -> None:
        digest = hashlib.sha256(self._safe_text(user_id).encode()).hexdigest()
        async with redis_lease(self._redis, f"lock:profile:{digest}"):
            await self._update_profile(user_id, conv_id)

    async def _update_profile(self, user_id: str, conv_id: str) -> None:
        """
        从当前工作记忆中提炼用户偏好，更新用户画像。
        用 LLM 提炼偏好，然后存入 ChromaDB（ChromaDB 内置 embedding,不依赖外部 API）。
        """
        user_id = self._safe_text(user_id)
        conv_id = self._safe_text(conv_id)
        messages = await self._get_working_memory(user_id, conv_id)
        if not messages:
            return

        current_profile = await self._get_profile(user_id)

        text = self._safe_text("\n".join(f"{m.role.value}: {m.content}" for m in messages[-10:]))
        profile_ctx = json.dumps(current_profile, ensure_ascii=False) if current_profile else "{}"
        prompt = f"""从以下对话和已有用户画像中提炼或更新用户偏好和关键实体，返回 JSON。
                对话:
                {text}

                已有画像:
                {profile_ctx}

                返回格式: {{"preferences": ["..."], "entities": {{"产品": [], "问题类型": []}}}}"""
        prompt = self._safe_text(prompt)

        try:
            resp = await asyncio.wait_for(self._client.messages.create(
                model=self._model, max_tokens=512, temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            ), timeout=15)
            raw = extract_text_content(resp.content)
            s, e = raw.find("{"), raw.rfind("}") + 1
            profile_data = json.loads(raw[s:e])

            doc_id = self._profile_doc_id(user_id)
            doc_text = self._safe_text(json.dumps(profile_data, ensure_ascii=False))

            # 直接传 documents，让 ChromaDB 内置模型生成 embedding（不依赖 Voyage API）
            await asyncio.to_thread(
                self._profile.upsert,
                ids=[doc_id],
                documents=[doc_text],
                metadatas=[{
                    "user_id": user_id,
                    "conv_id": conv_id,
                    "updated_at": datetime.now().isoformat(),
                }],
            )
            logger.info(f"用户画像已更新: {user_id}")
        except Exception as ex:
            logger.warning(f"更新用户画像失败: {ex}")

    # ── 读取 ──────────────────────────────────────────────────────────────────
    async def get_context(self, user_id: str, conv_id: str, query: str = "") -> MemoryContext:
        """
        构建完整的记忆上下文。
        query 用于从情景记忆中检索语义相关的历史片段。
        """
        # 1. 工作记忆（当前会话最近消息）
        # 保证这几个值是普通字符串，并尽量去掉不能编码的字符
        user_id = self._safe_text(user_id)
        conv_id = self._safe_text(conv_id)
        query = self._safe_text(query)

        # 从 Redis 读取某个用户、某个会话最近保存的聊天消息，并还原成 Message 对象列表
        recent = await self._get_working_memory(user_id, conv_id)

        # 2. 情景记忆（不足5条跨会话语义检索）
        # 用当前问题去 ChromaDB 中搜索相关的历史记忆片段，最后返回字符串列表。
        history = await self._search_episodic(
            user_id,
            conv_id,
            query or (recent[-1].content if recent else ""),
        )

        # 3. 用户画像，读取指定用户最新的画像信息，并以字典形式返回
        profile = await self._get_profile(user_id)

        # 4. 会话摘要（如果已压缩过）
        summary = await self._redis.get(self._summary_key(user_id, conv_id)) or ""
        state_raw = await self._redis.get(self._state_key(user_id, conv_id))

        return MemoryContext(
            recent_messages=recent,
            relevant_history=history,
            user_profile=profile,
            summary=summary,
            state=json.loads(state_raw) if state_raw else {},
        )

    # ── 压缩（防止 context 爆炸）─────────────────────────────────────────────
    async def _compress(self, user_id: str, conv_id: str) -> None:
        """
        工作记忆压缩：
          1. 用 LLM 对旧消息生成摘要
          2. 摘要存 Redis(覆盖旧摘要)
          3. 旧消息存入情景记忆(ChromaDB)供跨会话检索
          4. 工作记忆只保留最近 5 条
        """
        # 生成工作记忆列表和会话摘要在 Redis 中的键
        key = self._wm_key(user_id, conv_id)
        skey = self._summary_key(user_id, conv_id)
        # 必须读取完整快照，不能只压缩最近 WORKING_MAX 条后删除整段列表。
        async with self._redis.pipeline(transaction=True) as pipe:
            # 出工作记忆列表中的全部消息；`-1` 表示列表末尾
            pipe.lrange(key, 0, -1)
            # 读取已有摘要
            pipe.get(skey)
            # Redis 事务把这两项读取放在一起执行，得到这一刻的消息快照 snapshot 和旧摘要
            snapshot, old_summary = await pipe.execute()
        if len(snapshot) < self.COMPRESS_AT:
            return
        old_summary = old_summary or ""
        messages = self._messages_from_raw(snapshot)
        to_compress = messages[:-5]
        text = self._safe_text("\n".join(f"{m.role.value}: {m.content}" for m in to_compress))
        prompt = self._safe_text(f"用 2-3 句话总结以下对话的关键信息：\n{text}")
        try:
            resp = await self._client.messages.create(
                model=self._model, max_tokens=1024, temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            summary = self._safe_text(extract_text_content(resp.content)).strip()
            if not summary or getattr(resp, "stop_reason", None) == "max_tokens":
                logger.warning("摘要为空或被截断，保留原始会话消息")
                return
        except Exception as ex:
            logger.warning("摘要生成失败，保留原始会话消息: %s", type(ex).__name__)
            return

        new_summary = await self._merge_summary(old_summary, summary)
        # WATCH/MULTI 同时保护列表和摘要；并发新增的消息保留在列表头部。
        for _ in range(3):
            async with self._redis.pipeline(transaction=True) as pipe:
                try:
                    await pipe.watch(key, skey)
                    current = await pipe.lrange(key, 0, -1)
                    current_summary = await pipe.get(skey) or ""
                    if len(current) < len(snapshot) or current[-len(snapshot):] != snapshot or current_summary != old_summary:
                        return  # 其他压缩任务已更新快照，不再覆盖它。
                    keep_count = len(current) - len(snapshot) + 5
                    pipe.multi()
                    pipe.setex(skey, 86400, new_summary)
                    pipe.ltrim(key, 0, keep_count - 1)
                    pipe.expire(key, 86400)
                    await pipe.execute()
                    logger.info("工作记忆压缩完成: %s/%s", user_id, conv_id)
                    await self._store_episodic(user_id, conv_id, text, summary)
                    return
                except WatchError:
                    continue
        logger.info("会话持续并发写入，本次压缩延期")

    @staticmethod
    def _messages_from_raw(raws: List[str]) -> List[Message]:
        msgs = []
        for raw in reversed(raws):
            d = json.loads(raw)
            msgs.append(Message(role=MsgRole(d["role"]), content=d["content"],
                                timestamp=datetime.fromisoformat(d["ts"]), metadata=d.get("metadata", {})))
        return msgs

    async def _get_working_memory(self, user_id: str, conv_id: str) -> List[Message]:
        await self._migrate_legacy_keys(user_id, conv_id)
        raws = await self._redis.lrange(self._wm_key(user_id, conv_id), 0, self.WORKING_MAX - 1)
        return self._messages_from_raw(raws)

    async def _search_episodic(self, user_id: str, conv_id: str, query: str) -> List[str]:
        """语义检索情景记忆。ChromaDB 内置 embedding,不依赖外部 API。"""
        query_text = self._safe_text(query).strip()
        if not query_text:
            return []
        try:
            results = await self._query_episodic(
                query_text,
                n_results=self.HISTORY_TOP_K,
                where={"$and": [{"user_id": self._safe_text(user_id)}, {"conv_id": self._safe_text(conv_id)}]},
            )
            docs = self._extract_docs(results)
            if len(docs) < self.HISTORY_TOP_K:
                fallback = await self._query_episodic(
                    query_text,
                    n_results=self.HISTORY_TOP_K,
                    where={"user_id": self._safe_text(user_id)},
                )
                docs.extend(self._extract_docs(fallback))
            return self._dedupe_texts(docs)[: self.HISTORY_TOP_K]
        except Exception as ex:
            logger.warning(f"情景记忆检索失败: {ex}")
            return []
    # 把本次压缩产生的摘要保存到 ChromaDB 的 episodic 集合，作为以后跨会话检索的线索。
    async def _store_episodic(self, user_id: str, conv_id: str, text: str, summary: str) -> None:
        """将压缩后的对话片段存入情景记忆。ChromaDB 内置 embedding,不依赖外部 API。"""
        try:
            user_id = self._safe_text(user_id)
            conv_id = self._safe_text(conv_id)
            text = self._safe_text(text)
            summary = self._safe_text(summary)
            doc_id = hashlib.md5(f"{user_id}{conv_id}{time.time()}".encode()).hexdigest()
            # 直接传 documents，ChromaDB 内置模型自动生成 embedding
            await asyncio.to_thread(
                self._episodic.add,
                ids=[doc_id],
                documents=[summary],
                metadatas=[{"user_id": user_id, "conv_id": conv_id,
                            "ts": datetime.now().isoformat(), "full_text": self._safe_text(text[:500])}],
            )
        except Exception as ex:
            logger.warning(f"存储情景记忆失败: {ex}")

    async def _get_profile(self, user_id: str) -> Dict[str, Any]:
        """获取用户画像（取最新一条）。"""
        try:
            doc_id = self._profile_doc_id(user_id)
            direct = await asyncio.to_thread(self._profile.get, ids=[doc_id])
            if direct.get("documents"):
                return json.loads(direct["documents"][0])

            results = await asyncio.to_thread(self._profile.get, where={"user_id": user_id})
            return self._latest_profile_from_results(results)
        except Exception:
            pass
        return {}

    async def close(self) -> None:
        """关闭异步 Redis 连接。"""
        await self._redis.aclose()
        await self._client.close()

    # 它把用户 ID 和会话 ID 组成 JSON 数组
    @classmethod
    def _conversation_id(cls, user_id: str, conv_id: str) -> str:
        # 再计算 SHA-256 哈希
        return hashlib.sha256(
            json.dumps([cls._safe_text(user_id), 
                        cls._safe_text(conv_id)], 
                        ensure_ascii=True
                      ).encode()).hexdigest()

    @classmethod
    def _wm_key(cls, user_id: str, conv_id: str) -> str:
        return f"wm_v2:{cls._conversation_id(user_id, conv_id)}"

    @classmethod
    def _summary_key(cls, user_id: str, conv_id: str) -> str:
        return f"summary_v2:{cls._conversation_id(user_id, conv_id)}"

    @classmethod
    def _state_key(cls, user_id: str, conv_id: str) -> str:
        return f"state_v1:{cls._conversation_id(user_id, conv_id)}"

    async def _migrate_legacy_keys(self, user_id: str, conv_id: str) -> None:
        # 带冒号的旧键无法确定原始归属，保留原数据但禁止自动读取/迁移。
        user_id, conv_id = self._safe_text(user_id), self._safe_text(conv_id)
        if ":" in user_id or ":" in conv_id:
            return
        # RENAMENX 原子迁移并保留 TTL；已有新数据时不覆盖。
        script = """
        if redis.call('EXISTS', KEYS[1]) == 1 and redis.call('EXISTS', KEYS[2]) == 0 then
            return redis.call('RENAMENX', KEYS[1], KEYS[2])
        end
        return 0
        """
        for old, new in [(f"wm:{user_id}:{conv_id}", self._wm_key(user_id, conv_id)),
                         (f"summary:{user_id}:{conv_id}", self._summary_key(user_id, conv_id))]:
            await self._redis.eval(script, 2, old, new)

    @classmethod
    def _profile_doc_id(cls, user_id: str) -> str:
        return f"{cls.PROFILE_DOC_PREFIX}{user_id}"

    @staticmethod
    def _safe_text(value: Any) -> str:
        """转成 ChromaDB 可接受的普通 UTF-8 字符串。"""
        if value is None:
            return ""
        if not isinstance(value, str):
            value = str(value)
        return value.encode("utf-8", errors="ignore").decode("utf-8")

    @classmethod
    def _safe_metadata_value(cls, value: Any) -> Any:
        """递归清洗 metadata,避免 Redis/ChromaDB 后续读写遇到非法 UTF-8。"""
        if isinstance(value, str):
            return cls._safe_text(value)
        if isinstance(value, dict):
            return {cls._safe_text(k): cls._safe_metadata_value(v) for k, v in value.items()}
        if isinstance(value, list):
            return [cls._safe_metadata_value(v) for v in value]
        return value

    async def _query_episodic(
        self,
        query_text: str,
        n_results: int,
        where: Dict[str, Any],
    ) -> Dict[str, Any]:
        return await asyncio.to_thread(
            self._episodic.query,
            query_texts=[query_text],
            n_results=n_results,
            where=where,
        )

    @staticmethod
    def _extract_docs(results: Dict[str, Any]) -> List[str]:
        docs = results.get("documents") or []
        if not docs:
            return []
        first = docs[0] if isinstance(docs[0], list) else docs
        return [doc for doc in first if isinstance(doc, str) and doc.strip()]

    @staticmethod
    def _dedupe_texts(values: List[str]) -> List[str]:
        seen = set()
        deduped: List[str] = []
        for value in values:
            text = value.strip()
            if not text or text in seen:
                continue
            seen.add(text)
            deduped.append(text)
        return deduped

    async def _merge_summary(self, old_summary: str, new_summary: str) -> str:
        old_summary = self._safe_text(old_summary).strip()
        new_summary = self._safe_text(new_summary).strip()
        if not old_summary:
            return new_summary[: self.SUMMARY_MAX_CHARS]
        if not new_summary:
            return old_summary[: self.SUMMARY_MAX_CHARS]

        prompt = self._safe_text(
            f"""你是对话摘要器。请把下面两段摘要合并为一段不超过 {self.SUMMARY_MAX_CHARS} 个中文字符的摘要。
保留：用户偏好、关键实体、待办事项、约束条件、未解决问题。
只输出摘要正文，不要编号，不要解释。

旧摘要:
{old_summary}

新增摘要:
{new_summary}
"""
        )
        try:
            resp = await self._client.messages.create(
                model=self._model,
                max_tokens=256,
                temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            merged = self._safe_text(extract_text_content(resp.content)).strip()
            if merged:
                return merged[: self.SUMMARY_MAX_CHARS]
        except Exception as ex:
            logger.warning(f"合并摘要失败，回退为截断拼接: {ex}")

        merged = self._safe_text(f"{old_summary}\n{new_summary}").strip()
        return merged[-self.SUMMARY_MAX_CHARS :]

    @staticmethod
    def _latest_profile_from_results(results: Dict[str, Any]) -> Dict[str, Any]:
        documents = results.get("documents") or []
        metadatas = results.get("metadatas") or []
        if not documents:
            return {}

        candidates: List[tuple[str, Dict[str, Any], str]] = []
        for idx, doc in enumerate(documents):
            if not doc:
                continue
            metadata = metadatas[idx] if idx < len(metadatas) and isinstance(metadatas[idx], dict) else {}
            ts = str(metadata.get("updated_at") or metadata.get("ts") or "")
            candidates.append((ts, metadata, doc))

        if not candidates:
            return {}

        candidates.sort(key=lambda item: item[0], reverse=True)
        latest_doc = candidates[0][2]
        try:
            return json.loads(latest_doc)
        except Exception:
            return {}

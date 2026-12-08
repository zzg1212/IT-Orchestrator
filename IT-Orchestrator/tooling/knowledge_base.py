"""
RAG 知识库 —— 基于 ChromaDB 的真实检索实现。

功能：
  1. 文档导入：将文本切片后存入 ChromaDB（自动生成 Embedding）
  2. 语义检索：根据 query 从知识库中检索最相关的文档片段
  3. 与 MCP 工具框架集成：作为 knowledge_search 工具的真实 handler

ChromaDB 在这里的角色：
  - memory/ 中用于存储对话记忆（情景记忆 + 用户画像）
  - 这里用于存储知识库文档（RAG 检索）
  两者是不同的 collection，互不干扰。
"""
import asyncio
import hashlib
import json
import logging
import re
import os
import threading
from typing import Any, Dict, List, Optional

import chromadb

from core.knowledge_scope import UNSCOPED_METADATA, document_scope, scope_filter
from tooling.hybrid_retrieval import RECALL_K, bm25_rank, reciprocal_rank_fusion

logger = logging.getLogger(__name__)


class KnowledgeBase:
    """
    基于 ChromaDB 的 RAG 知识库。

    ChromaDB 内置了 Embedding 模型（all-MiniLM-L6-v2），
    调用 add() 时自动生成向量，query() 时自动做语义匹配。
    不需要额外调用 Anthropic Embeddings API。
    """

    COLLECTION_NAME = "knowledge_base"

    def __init__(
        self,
        chroma_host: str = "localhost",
        chroma_port: int = 8000,
        chroma_path: str = "./data/chroma",
    ):
        # 优先连接独立 ChromaDB 服务；默认 embedding_function 在客户端生成向量。
        self._write_lock = threading.RLock()
        self._use_server = False
        try:
            # HttpClient 默认也会初始化 ChromaDB telemetry；显式关闭避免 posthog 兼容性错误日志。
            self._client = chromadb.HttpClient(
                host=chroma_host,
                port=chroma_port,
                settings=chromadb.Settings(anonymized_telemetry=False),
            )
            self._client.heartbeat()
            self._use_server = True
            logger.info(f"知识库 ChromaDB 已连接: {chroma_host}:{chroma_port}")
        except Exception as ex:
            if os.getenv("ECHOMIND_ENV", "development").lower() == "production":
                raise RuntimeError("生产环境知识库 ChromaDB 不可用，禁止切换到本地库") from ex
            logger.info(f"知识库 ChromaDB 服务不可用，使用本地模式: {chroma_path}")
            self._client = chromadb.PersistentClient(
                path=chroma_path,
                settings=chromadb.Settings(anonymized_telemetry=False),
            )

        # 不传 embedding_function 时使用 ChromaDB 客户端默认模型；
        # Docker 已预下载模型，本地运行首次使用可能触发下载。
        self._collection = self._client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"description": "EchoMind RAG 知识库"},
        )

        # 如果知识库为空，导入默认文档
        seed_demo = os.getenv("ECHOMIND_SEED_DEMO_DOCS", "true").lower() in {"1", "true", "yes"}
        if os.getenv("ECHOMIND_ENV", "development").lower() != "production" and seed_demo and self._collection.count() == 0:
            self._load_default_docs()

    # ── 文档管理 ──────────────────────────────────────────────────────────────
    # 把一批文档校验、去重、切片后写入 ChromaDB，并返回写入片段的总数.
    # 代码最后返回写入片段数
    def add_documents(self, documents: List[Dict[str, Any]]) -> int:
        """
        批量导入文档到知识库。

        documents 格式: [{"title": "...", "content": "..."}, ...]
        长文档会自动切片（每片 500 字）。
        """
        # 相同文档身份在同一批次只采用最后一个版本，避免重复 ID。
        prepared = {}
        # 逐份读取标题和正文.
        for doc in documents:
            # 缺少 title 或 content 时，先用空字符串代替。
            title, content = doc.get("title", ""), doc.get("content", "")
            if not isinstance(title, str) or not isinstance(content, str):
                raise ValueError("文档 title 和 content 必须是字符串")
            if not title.strip() or not content.strip():
                raise ValueError("文档标题和内容不能为空")
            # 读取可选的文档 ID。如果调用者提供了 document_id
            explicit_id = doc.get("document_id")
            if explicit_id is not None and (not isinstance(explicit_id, str) or not explicit_id.strip()):
                raise ValueError("document_id 必须是非空字符串")
            # 生成文档身份字符串
            scope = document_scope(doc)
            identity_fields = ["explicit", explicit_id] if explicit_id else ["title", title]
            if scope and explicit_id is None:
                identity_fields.extend([scope["product"], scope["channel"], scope["effective_from"]])
            identity = json.dumps(identity_fields, ensure_ascii=True)
            # 把文档放进 prepared。键是身份，值是标题、正文以及“是否用了显式 ID”的布尔值。
            prepared[identity] = (title, content, explicit_id is not None, scope)

        # count 用来累计片段数。
        count = 0
        # `_write_lock` 保证这一段写入操作不会被另一个同时执行的写入过程交叉打乱。
        with self._write_lock:
            # 逐份读取去重后的文档
            for identity, (title, content, explicit, scope) in prepared.items():
                # 对身份字符串计算 SHA-256 哈希，作为内部使用的稳定文档 ID
                document_id = hashlib.sha256(identity.encode()).hexdigest()
                # 调用 _chunk_text() 把正文切成片段，切片参数为 500。具体切片边界由 _chunk_text() 的实现决定
                sections = self._section_chunks(content)
                # 对完整正文计算哈希，用来标识这份文档内容的版本(version` 只根据正文计算，正文不变则版本不变。标题改了但显式编号不变，仍视为同一份资料。)
                version_data = json.dumps([content, scope], sort_keys=True) if scope else content
                version = hashlib.sha256(version_data.encode()).hexdigest()
                # 为每个片段生成 ID
                ids = [f"{document_id}:{i}" for i in range(len(sections))]
                # 从 ChromaDB 查找属于这个文档 ID 的已有片段，并把它们的 ID 放进 old_ids 集合
                existing = self._collection.get(where={"document_id": document_id}, include=["metadatas"])
                old_ids = set(existing["ids"])
                # 仅迁移归属可验证的旧身份；旧显式 ID 与 title: 前缀冲突时保留旧记录供核验。
                _, value, *variant = json.loads(identity)
                legacy_identity = value if explicit else f"title:{title}"
                # 如果没有显式 ID，就查找旧身份；如果有显式 ID，只有它不以 "title:" 开头时才尝试迁移。这个限制是为了避免把可能冲突的旧 ID 错认成当前文档
                if not variant and (not explicit or not value.startswith("title:")):
                    legacy_id = hashlib.sha256(legacy_identity.encode()).hexdigest()
                    previous = self._collection.get(where={"document_id": legacy_id}, include=["metadatas"])
                    # 标题检查进一步避免误删其他文档的片段。
                    old_ids.update(i for i, meta in zip(previous["ids"], previous["metadatas"])
                                   if (meta or {}).get("title") == title)
                if not explicit and not variant:
                    # 兼容旧版只有 title/chunk_index 元数据的片段。
                    legacy = self._collection.get(where={"title": title}, include=["metadatas"])
                    old_ids.update(i for i, meta in zip(legacy["ids"], legacy["metadatas"])
                                   if not (meta or {}).get("document_id"))
                self._collection.upsert(ids=ids, documents=[
                    f"{path[-200:]}\n{chunk}" if path else chunk for path, chunk in sections
                ], metadatas=[
                    {"title": title, "document_id": document_id, "version": version,
                     "chunk_index": i, "total_chunks": len(sections), "section_path": path,
                     **(scope or UNSCOPED_METADATA)}
                    for i, (path, _) in enumerate(sections)
                ])
                stale = old_ids - set(ids)
                if stale:
                    self._collection.delete(ids=list(stale))
                count += len(sections)
        logger.info("知识库写入 %s 个文档片段", count)
        return count

    async def add_documents_async(self, documents: List[Dict[str, Any]]) -> int:
        """异步导入文档;ChromaDB 客户端为同步实现，因此放入线程池执行。"""
        return await asyncio.to_thread(self.add_documents, documents)

    def search(self, query: str, top_k: int = 5, *, context=None) -> List[Dict[str, Any]]:
        """Vector-only search, also useful as a baseline for retrieval evaluation."""
        if type(top_k) is not int or not 1 <= top_k <= 20:
            raise ValueError("top_k 必须是 1-20 的整数")
        return self._vector_recall(query, top_k, scope_filter(context))

    @staticmethod
    def _chunk_row(chunk_id, doc, meta, score=0.0):
        meta = meta or {}
        section = meta.get("section_path", "")
        return {
            "chunk_id": chunk_id,
            "title": meta.get("title", ""),
            "content": doc.removeprefix(f"{section[-200:]}\n") if section else doc,
            "score": score,
            "chunk": meta.get("chunk_index", 0),
            "document_id": meta.get("document_id", ""),
            "version": meta.get("version", ""),
            "section_path": section,
            **{key: meta[key] for key in ("product", "channel", "effective_from", "effective_to") if meta.get(key)},
        }

    def _vector_recall(self, query, top_k, where):
        count = self._collection.count()
        if not count:
            return []
        result = self._collection.query(query_texts=[query], n_results=min(top_k, count), where=where)
        if not result["ids"]:
            return []
        return [
            self._chunk_row(chunk_id, doc, meta, round(1.0 - distance, 4))
            for chunk_id, doc, meta, distance in zip(
                result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
            )
        ]

    # BM25 关键词召回的入口
    def _keyword_recall(self, query, top_k, where):
        def eligible_chunks():
            page_size = 512
            offset = 0
            while True:
                rows = self._collection.get(where=where, include=["documents", "metadatas"],
                                            limit=page_size, offset=offset)
                for chunk_id, doc, meta in zip(rows["ids"], rows["documents"], rows["metadatas"]):
                    yield self._chunk_row(chunk_id, doc, meta)
                if len(rows["ids"]) < page_size:
                    break
                offset += page_size

        return bm25_rank(query, eligible_chunks(), top_k)

    def _current_candidates(self, ranked, where, top_k):
        if not ranked:
            return []
        ids = list(dict.fromkeys(chunk["chunk_id"] for chunk in ranked))
        rows = self._collection.get(ids=ids, where=where, include=["documents", "metadatas"])
        current = {chunk_id: self._chunk_row(chunk_id, doc, meta)
                   for chunk_id, doc, meta in zip(rows["ids"], rows["documents"], rows["metadatas"])}
        # An import may finish during recall. Do not send replaced excerpts to the reranker.
        return [chunk for chunk in ranked if chunk["chunk_id"] in current and all(
            chunk[key] == current[chunk["chunk_id"]][key] for key in ("version", "title", "content", "section_path")
        )][:top_k]

    async def search_async(self, query: str, top_k: int = 5, *, context=None) -> List[Dict[str, Any]]:
        """Run scoped BM25 and vector recall concurrently, then fuse by rank."""
        if type(top_k) is not int or not 1 <= top_k <= 20:
            raise ValueError("top_k 必须是 1-20 的整数")
        where = scope_filter(context)
        vector, keyword = await asyncio.gather(
            asyncio.to_thread(self._vector_recall, query, RECALL_K, where),
            asyncio.to_thread(self._keyword_recall, query, RECALL_K, where),
            return_exceptions=True,
        )
        if isinstance(vector, Exception) and isinstance(keyword, Exception):
            raise RuntimeError("向量与 BM25 召回均失败") from vector
        if isinstance(vector, Exception):
            logger.warning("向量召回失败，返回 BM25 结果: %s", type(vector).__name__)
            vector = []
        if isinstance(keyword, Exception):
            logger.warning("BM25 召回失败，返回向量结果: %s", type(keyword).__name__)
            keyword = []
        ranked = reciprocal_rank_fusion(vector, keyword)
        return await asyncio.to_thread(self._current_candidates, ranked, where, top_k)

    @property
    def doc_count(self) -> int:
        return self._collection.count()

    async def doc_count_async(self) -> int:
        """异步获取文档片段数量。"""
        return await asyncio.to_thread(self._collection.count)

    # ── MCP 工具 handler ─────────────────────────────────────────────────────
    # 把同步的 search() 放进线程池，避免阻塞异步服务
    async def search_handler(self, params: Dict[str, Any], context: Any) -> List[Dict]:
        """
        作为 MCP 工具的 handler 注册。

        MCPToolManager.register(Tool(
            name="knowledge_search",
            handler=kb.search_handler,
            ...
        ))
        """
        query = params.get("query", "")
        top_k = params.get("top_k", 5)
        return await self.search_async(query, top_k=top_k, context=context)

    # ── 内部方法 ──────────────────────────────────────────────────────────────

    def _section_chunks(self, text: str) -> list[tuple[str, str]]:
        """Keep Markdown headings with the paragraphs they describe."""
        headings = []
        lines = []
        sections = []
        fence = ""

        def flush():
            path = " / ".join(title for _, title in headings)
            sections.extend((path, chunk) for chunk in self._chunk_text("\n".join(lines).strip()))
            lines.clear()

        for line in text.splitlines():
            marker = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)$", line)
            if marker:
                token, tail = marker.groups()
                if not fence:
                    fence = token
                elif token.startswith(fence) and not tail.strip():
                    fence = ""
                lines.append(line)
                continue
            heading = re.match(r"^ {0,3}(#{1,6})\s+(.+?)\s*#*\s*$", line) if not fence else None
            if not heading:
                lines.append(line)
                continue
            flush()
            level, title = len(heading[1]), heading[2]
            while headings and headings[-1][0] >= level:
                headings.pop()
            headings.append((level, title))

        flush()
        return sections or [("", chunk) for chunk in self._chunk_text(text)]

    def _chunk_text(self, text: str, chunk_size: int = 500) -> List[str]:
        """Prefer sentence and paragraph boundaries without changing the original text."""
        if chunk_size < 1:
            raise ValueError("chunk_size 必须大于 0")
        chunks = []
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            if end < len(text):
                boundary = max(text.rfind(mark, start, end) for mark in "。！？\n")
                if boundary >= start:
                    end = boundary + 1
            chunk = text[start:end]
            if chunk.strip():
                chunks.append(chunk)
            start = end
        return chunks

    def _load_default_docs(self) -> None:
        """导入默认知识库文档（客服场景常见问题）。"""
        default_docs = [
            {
                "title": "退款政策",
                "content": (
                    "退款政策说明。"
                    "用户在购买后 7 天内可以申请无理由退款。"
                    "退款申请提交后，系统会在 1-3 个工作日内审核。"
                    "审核通过后，款项将在 5-7 个工作日内退回原支付账户。"
                    "如果商品已发货，需要先完成退货流程才能退款。"
                    "退货运费由用户承担，除非是商品质量问题。"
                    "超过 7 天但未超过 30 天的订单，需要提供商品质量问题的证据才能退款。"
                ),
            },
            {
                "title": "订单查询",
                "content": (
                    "订单查询指南。"
                    "用户可以通过订单号查询订单状态。"
                    "订单状态包括：待支付、已支付、已发货、运输中、已签收、已完成。"
                    "如果订单显示已发货但超过 7 天未收到，可以联系客服申请查件。"
                    "物流信息通常在发货后 24 小时内更新。"
                    "如果订单显示异常，请提供订单号联系客服处理。"
                ),
            },
            {
                "title": "账户安全",
                "content": (
                    "账户安全说明。"
                    "建议用户定期修改密码，密码长度至少 8 位，包含字母和数字。"
                    "如果忘记密码，可以通过绑定的手机号或邮箱重置。"
                    "发现账户异常登录时，系统会自动锁定账户并发送通知。"
                    "用户可以在安全设置中开启两步验证，提高账户安全性。"
                    "不要将密码分享给他人，客服人员不会索要用户密码。"
                ),
            },
            {
                "title": "技术故障排查",
                "content": (
                    "常见技术问题排查。"
                    "应用崩溃：请尝试清除缓存后重启应用，如果问题持续请更新到最新版本。"
                    "登录失败 401 错误：表示认证失败，请检查用户名密码是否正确，或尝试重置密码。"
                    "页面加载慢：检查网络连接，尝试切换 WiFi 或移动数据。"
                    "支付失败：确认银行卡余额充足，检查是否开启了网上支付功能。"
                    "500 服务器错误：这是服务端问题，请稍后重试，如果持续出现请联系技术支持。"
                ),
            },
            {
                "title": "会员与积分",
                "content": (
                    "会员积分规则。"
                    "每消费 1 元累积 1 积分。"
                    "积分可以在下次购物时抵扣，100 积分 = 1 元。"
                    "会员等级分为：普通会员、银卡会员（累计消费 1000 元）、金卡会员（累计消费 5000 元）。"
                    "银卡会员享受 95 折优惠，金卡会员享受 9 折优惠。"
                    "积分有效期为 1 年，过期自动清零。"
                    "生日当月消费可获得双倍积分。"
                ),
            },
            {
                "title": "配送说明",
                "content": (
                    "配送服务说明。"
                    "标准配送：3-5 个工作日送达，免运费（订单满 99 元）。"
                    "加急配送：1-2 个工作日送达，运费 15 元。"
                    "同城配送：当日达或次日达，运费 10 元。"
                    "偏远地区可能需要额外 2-3 天。"
                    "配送时间为每天 9:00-18:00，节假日可能延迟。"
                    "如果需要修改收货地址，请在发货前联系客服。"
                ),
            },
        ]
        self.add_documents(default_docs)
        logger.info(f"已导入默认知识库: {len(default_docs)} 篇文档")

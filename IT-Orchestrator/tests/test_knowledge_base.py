import sys
import types
import threading
import pytest

try:
    import chromadb
except ModuleNotFoundError:
    sys.modules['chromadb'] = types.ModuleType('chromadb')

from tooling.knowledge_base import KnowledgeBase
from core.knowledge_scope import search_context


class FakeCollection:
    def __init__(self):
        self.rows = {}
        self.calls = []

    def upsert(self, **kwargs):
        self.calls.append(kwargs)
        for i, doc, meta in zip(kwargs['ids'], kwargs['documents'], kwargs['metadatas']):
            self.rows[i] = (doc, {**self.rows.get(i, ("", {}))[1], **meta})

    def get(self, where, include, ids=None, limit=None, offset=0):
        rows = [(i, d, m) for i, (d, m) in self.rows.items()
                if (ids is None or i in ids) and self.matches(m, where)]
        rows = rows[offset:offset + limit] if limit is not None else rows[offset:]
        return {"ids": [i for i, _, _ in rows], "documents": [doc for _, doc, _ in rows],
                "metadatas": [meta for _, _, meta in rows]}

    def count(self):
        return len(self.rows)

    def query(self, query_texts, n_results, where):
        rows = [(i, doc, meta) for i, (doc, meta) in self.rows.items() if self.matches(meta, where)][:n_results]
        return {"ids": [[i for i, _, _ in rows]], "documents": [[doc for _, doc, _ in rows]],
                "metadatas": [[meta for _, _, meta in rows]],
                "distances": [[0] * len(rows)]}

    @staticmethod
    def matches(meta, where):
        field, value = next(iter(where.items()))
        if field == "$and":
            return all(FakeCollection.matches(meta, rule) for rule in value)
        if field == "$or":
            return any(FakeCollection.matches(meta, rule) for rule in value)
        actual = meta.get(field)
        if not isinstance(value, dict):
            return actual == value
        op, expected = next(iter(value.items()))
        if op == "$ne":
            return actual != expected
        if op == "$in":
            return actual in expected
        return actual is not None and (actual <= expected if op == "$lte" else actual >= expected)

    def delete(self, ids):
        for i in ids:
            self.rows.pop(i, None)


def make_kb():
    kb = KnowledgeBase.__new__(KnowledgeBase)
    kb._write_lock = threading.RLock()
    kb._collection = FakeCollection()
    return kb


def test_repeated_document_import_is_idempotent():
    kb = make_kb()
    doc = {'title': '退款政策', 'content': '7 天内可以申请退款。'}
    assert kb.add_documents([doc, doc]) == 1
    assert kb.add_documents([doc]) == 1
    assert len(kb._collection.rows) == 1


def test_shorter_document_replaces_chunks_and_legacy_data():
    kb = make_kb()
    kb._collection.rows['legacy'] = ('旧内容', {'title': '政策'})
    kb.add_documents([{'title': '政策', 'content': ('旧规则' * 100 + '。') * 5}])
    assert len(kb._collection.rows) > 1
    assert 'legacy' not in kb._collection.rows
    kb.add_documents([{'title': '政策', 'content': '新的政策'}])
    assert len(kb._collection.rows) == 1
    assert next(iter(kb._collection.rows.values()))[0] == '新的政策'


def test_explicit_ids_allow_documents_with_same_title():
    kb = make_kb()
    kb.add_documents([{'document_id': 'a', 'title': '政策', 'content': '甲'},
                      {'document_id': 'b', 'title': '政策', 'content': '乙'}])
    assert len(kb._collection.rows) == 2
    kb.add_documents([{'document_id': 'a', 'title': '改名', 'content': '新甲'}])
    assert len(kb._collection.rows) == 2
    assert {d for d, m in kb._collection.rows.values()} == {'新甲', '乙'}


def test_long_unpunctuated_text_respects_chunk_size():
    kb = make_kb()
    chunks = kb._chunk_text('长' * 1201, chunk_size=500)
    assert [len(c) for c in chunks] == [500, 500, 201]
    assert ''.join(chunks) == '长' * 1201
    text = "审核通过后退回。\n逾期请联系客服！"
    assert ''.join(kb._chunk_text(text, chunk_size=10)) == text


def test_matching_product_channel_and_date_are_filtered_before_top_k():
    kb = make_kb()
    base = {"title": "退款政策", "product": "年付订阅", "channel": "官方网站"}
    kb.add_documents([
        {**base, "content": "旧版", "effective_from": "2026-01-01", "effective_to": "2026-11-19"},
        {**base, "content": "其他渠道", "channel": "App Store"},
        {**base, "content": "其他产品", "product": "月付订阅"},
        {**base, "content": "未生效", "effective_from": "2026-11-21"},
        {**base, "content": "适用版", "effective_from": "2026-11-20", "effective_to": "2026-11-20"},
        {"title": "退款政策", "content": "旧资料没有适用范围"},
    ])
    assert kb.doc_count == 6
    context = search_context(product="年付", channel="官网", as_of="2026-11-20", policy=True)
    assert [r["content"] for r in kb.search("退款", 1, context=context)] == ["适用版"]
    old_context = search_context(product="年付", channel="官网", as_of="2026-11-19")
    assert [r["content"] for r in kb.search("退款", context=old_context)] == ["旧版"]
    unknown_channel = search_context(product="年付", as_of="2026-11-20", policy=True)
    assert kb.search("退款", context=unknown_channel) == []
    assert "旧资料没有适用范围" in {r["content"] for r in kb.search("退款")}


def test_markdown_chunks_keep_nested_heading_paths_and_return_original_body():
    kb = make_kb()
    kb.add_documents([{"title": "客服手册", "content": (
        "# 退款\n\n## 到账时限\n审核通过后五天内退回。\n\n"
        "## 例外\n例外以订单页面为准。\n# 发票\n查看发票处理说明。"
    )}])
    results = kb.search("退款")
    assert [item["section_path"] for item in results] == ["退款 / 到账时限", "退款 / 例外", "发票"]
    assert results[0]["content"] == "审核通过后五天内退回。"
    assert next(iter(kb._collection.rows.values()))[0].startswith("退款 / 到账时限\n")


def test_updates_remove_old_scope_and_reject_invalid_ranges_before_writing():
    kb = make_kb()
    kb.add_documents([{"document_id": "a", "title": "政策", "content": "正文", "product": "年付"}])
    kb.add_documents([{"document_id": "a", "title": "政策", "content": "无标签正文"}])
    assert kb.search("政策", context=search_context(product="年付")) == []
    assert kb.search("政策")[0]["content"] == "无标签正文"
    with pytest.raises(ValueError, match="effective_to"):
        kb.add_documents([
            {"title": "正常文档", "content": "正文"},
            {"title": "错误日期", "content": "正文", "effective_from": "2026-11-21", "effective_to": "2026-11-20"},
        ])
    assert kb.doc_count == 1


@pytest.mark.asyncio
async def test_hybrid_recovers_exact_sku_outside_vector_pool_and_filters_policy_scope(monkeypatch):
    kb = make_kb()
    product = {"product": "硬件", "channel": "官网"}
    kb.add_documents([
        *[{"title": f"操作说明 {i}", "content": "关机、断电后请联系技术支持。", **product} for i in range(25)],
        {"title": "准确型号", "content": "XR-401.A 属于此保修范围。", **product},
        {"title": "渠道不符", "content": "XR-401.A XR-401.A", **product, "channel": "线下门店"},
        {"title": "已过期", "content": "XR-401.A XR-401.A", **product, "effective_to": "2026-11-19"},
    ])
    context = search_context(product="硬件", channel="官网", as_of="2026-11-20")
    assert all(row["title"] != "准确型号" for row in kb.search("XR-401.A", 20, context=context))

    barrier = threading.Barrier(2, timeout=2)
    vector, keyword = kb._vector_recall, kb._keyword_recall
    def synchronized(recall, *args):
        barrier.wait()
        return recall(*args)
    monkeypatch.setattr(kb, "_vector_recall", lambda *args: synchronized(vector, *args))
    monkeypatch.setattr(kb, "_keyword_recall", lambda *args: synchronized(keyword, *args))
    hits = await kb.search_async("XR-401.A", context=context)
    assert hits[0]["title"] == "准确型号" and hits[0]["retrieval_ranks"] == {"bm25": 1}
    assert all(hit["title"] not in {"渠道不符", "已过期"} for hit in hits)


@pytest.mark.asyncio
async def test_hybrid_fuses_duplicate_chunks_and_validates_updates(monkeypatch):
    kb = make_kb()
    doc = {"document_id": "models", "title": "型号说明", "content": "XR-401.A"}
    kb.add_documents([doc])
    before = await kb.search_async("XR-401.A")
    assert len(before) == 1 and before[0]["retrieval_ranks"] == {"bm25": 1, "vector": 1}
    assert before[0]["score"] == pytest.approx(2 / 61)

    validate = kb._current_candidates
    def update_during_recall(*args):
        kb.add_documents([{**doc, "content": "XR-902.B"}])
        return validate(*args)
    monkeypatch.setattr(kb, "_current_candidates", update_during_recall)
    assert await kb.search_async("XR-401.A") == []
    monkeypatch.setattr(kb, "_current_candidates", validate)
    after = await kb.search_async("XR-902.B")
    assert len(after) == 1 and after[0]["version"] != before[0]["version"]
    assert after[0]["content"] == "XR-902.B"


@pytest.mark.asyncio
async def test_hybrid_keeps_lexical_results_when_vector_fails(monkeypatch):
    kb = make_kb()
    kb.add_documents([{"title": "登录指南", "content": "HTTP 401 表示认证失败。"}])
    def fail(*args):
        raise RuntimeError("embedding unavailable")
    monkeypatch.setattr(kb, "_vector_recall", fail)
    results = await kb.search_async("HTTP 401")
    assert results[0]["retrieval_ranks"] == {"bm25": 1}


@pytest.mark.asyncio
async def test_http_upload_and_search_accept_scope(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    import httpx
    import api.main as api

    kb = make_kb()
    async def search(tool, query, top_k, *, context):
        rows = await kb.search_handler({"query": query, "top_k": top_k}, context)
        return SimpleNamespace(data=rows, reranked=False)

    monkeypatch.setenv("ECHOMIND_ENV", "development")
    monkeypatch.delenv("ECHOMIND_API_TOKENS", raising=False)
    monkeypatch.setattr(api, "_tool_manager", SimpleNamespace(
        _tools={"knowledge_search": SimpleNamespace(handler=kb.search_handler)},
        search_with_rewrite=search, invalidate_cache=Mock(),
    ))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as http:
        uploaded = await http.post("/knowledge/upload", files={"file": ("政策.md", "# 时限\n 退款需审核。")},
                                   data={"product": "订阅", "channel": "官网", "effective_from": "2026-11-01"})
        assert uploaded.status_code == 200 and uploaded.json()["added_chunks"] == 1
        params = {"query": "退款", "product": "年付", "channel": "官方网站", "as_of": "2026-11-20"}
        found = await http.post("/search", params=params)
        assert found.json()["results"][0]["section_path"] == "时限"
        assert (await http.post("/search", params={**params, "channel": "App Store"})).json()["results"] == []

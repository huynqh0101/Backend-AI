import pytest
from langgraph.checkpoint.memory import MemorySaver

from GraphRAG.langgraph_agent import (
    build_graph,
    classify_and_route,
    clean_cypher,
    is_read_only_cypher,
    serialize_results,
)


def test_is_read_only_cypher_blocks_write_ops():
    assert is_read_only_cypher("MATCH (c:CÂY_THUỐC) RETURN c.tên_chính LIMIT 5") is True
    assert is_read_only_cypher("MATCH (n) DETACH DELETE n") is False
    assert is_read_only_cypher("CREATE (n:BỆNH {tên_bệnh: 'X'})") is False
    assert is_read_only_cypher("MERGE (n:BỆNH {tên_bệnh: 'X'})") is False
    assert is_read_only_cypher("MATCH (n) SET n.x = 1 RETURN n") is False
    assert is_read_only_cypher("MATCH (n) REMOVE n.x RETURN n") is False
    assert is_read_only_cypher("DROP INDEX my_index") is False
    assert is_read_only_cypher("CALL dbms.shutdown()") is False
    assert is_read_only_cypher("") is False


def test_clean_cypher_extracts_code_block_and_strips_think():
    raw = "<think>reasoning</think>\n```cypher\nMATCH (c:CÂY_THUỐC) RETURN c.tên_chính;\n```"
    assert clean_cypher(raw) == "MATCH (c:CÂY_THUỐC) RETURN c.tên_chính"


def test_classify_and_route_general_vs_dongyi():
    assert classify_and_route("Xin chào bạn")[0] == "general"
    assert classify_and_route("Cảm ơn nhiều nhé")[0] == "general"

    route, qtype, _ = classify_and_route("[Gừng] chữa bệnh gì?")
    assert route == "dongyi"
    assert qtype == "1hop"

    route, qtype, _ = classify_and_route("Cây [Gừng] thuộc họ gì, còn cây nào cùng họ?")
    assert route == "dongyi"
    assert qtype == "2hop"

    route, qtype, _ = classify_and_route("[Đại] có tên khoa học gì và chữa bệnh nào?")
    assert route == "dongyi"
    assert qtype == "mixed"


def test_general_route_skips_neo4j():
    query_calls = []

    def fake_llm(system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
        return "Xin chào! Tôi là trợ lý Đông y, bạn cần tra cứu gì?"

    def fake_query(cypher: str) -> list[dict]:
        query_calls.append(cypher)
        return []

    graph = build_graph(llm_fn=fake_llm, query_fn=fake_query, checkpointer=MemorySaver())
    result = graph.invoke(
        {"question": "Xin chào bạn"},
        config={"configurable": {"thread_id": "t-general"}},
    )

    assert query_calls == []
    assert result["route"] == "general"
    assert result["used_fallback"] is True
    assert "trợ lý Đông y" in result["answer"]


def test_happy_path_dongyi_1hop():
    def fake_llm(system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
        if "Cypher" in system_prompt:
            return "```cypher\nMATCH (c:CÂY_THUỐC)-[:ĐIỀU_TRỊ]->(b:BỆNH) WHERE toLower(c.tên_chính) = toLower('gừng') RETURN collect(DISTINCT b.tên_bệnh) AS bệnh\n```"
        return "Gừng dùng để điều trị cảm lạnh và đầy bụng."

    def fake_query(cypher: str) -> list[dict]:
        return [{"bệnh": ["Cảm lạnh", "Đầy bụng"]}]

    graph = build_graph(llm_fn=fake_llm, query_fn=fake_query, checkpointer=MemorySaver())
    result = graph.invoke(
        {"question": "[Gừng] chữa bệnh gì?"},
        config={"configurable": {"thread_id": "t-happy"}},
    )

    assert result["route"] == "dongyi"
    assert result["used_fallback"] is False
    assert result["retry_count"] == 0
    assert result["db_results"] == [{"bệnh": ["Cảm lạnh", "Đầy bụng"]}]
    assert "cảm lạnh" in result["answer"].lower()


def test_self_correction_repairs_failed_cypher():
    llm_prompts = []
    query_attempts = 0

    def fake_llm(system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
        llm_prompts.append((system_prompt, user_prompt))
        if "SỬA CÂU TRUY VẤN CYPHER" in system_prompt:
            return "```cypher\nMATCH (c:CÂY_THUỐC) WHERE toLower(c.tên_chính) CONTAINS toLower('gừng') RETURN c.tên_khoa_học AS tên_khoa_học\n```"
        if "Cypher" in system_prompt:
            return "```cypher\nMATCH (c:CÂY_THUỐC)-[:INVALID_SYNTAX RETURN c\n```"
        return "Tên khoa học của gừng là Zingiber officinale."

    def fake_query(cypher: str) -> list[dict]:
        nonlocal query_attempts
        query_attempts += 1
        if query_attempts == 1:
            raise RuntimeError("Invalid Cypher syntax near RETURN")
        return [{"tên_khoa_học": "Zingiber officinale"}]

    graph = build_graph(llm_fn=fake_llm, query_fn=fake_query, max_retries=2, checkpointer=MemorySaver())
    result = graph.invoke(
        {"question": "[Gừng] có tên khoa học gì?"},
        config={"configurable": {"thread_id": "t-repair"}},
    )

    assert query_attempts == 2
    assert result["retry_count"] == 1
    assert result["used_fallback"] is False
    assert any("Invalid Cypher syntax" in up for _, up in llm_prompts)
    assert "Zingiber officinale" in result["answer"]


def test_write_cypher_rejected_and_repaired():
    query_calls = []

    def fake_llm(system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
        if "SỬA CÂU TRUY VẤN CYPHER" in system_prompt:
            return "```cypher\nMATCH (c:CÂY_THUỐC) WHERE toLower(c.tên_chính) = toLower('gừng') RETURN c.công_dụng\n```"
        if "Cypher" in system_prompt:
            return "```cypher\nMATCH (n) DETACH DELETE n\n```"
        return "Gừng giúp làm ấm bụng."

    def fake_query(cypher: str) -> list[dict]:
        query_calls.append(cypher)
        return [{"c.công_dụng": "Làm ấm bụng"}]

    graph = build_graph(llm_fn=fake_llm, query_fn=fake_query, max_retries=2, checkpointer=MemorySaver())
    result = graph.invoke(
        {"question": "Công dụng của cây [Gừng] là gì?"},
        config={"configurable": {"thread_id": "t-readonly"}},
    )

    assert len(query_calls) == 1
    assert "DELETE" not in query_calls[0].upper()
    assert result["retry_count"] == 1
    assert result["used_fallback"] is False


def test_exhausted_retries_falls_back_to_llm():
    query_attempts = 0

    def fake_llm(system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
        if "SỬA CÂU TRUY VẤN CYPHER" in system_prompt or "Cypher" in system_prompt:
            return "```cypher\nMATCH (c:CÂY_THUỐC) WHERE toLower(c.tên_chính) = toLower('không tồn tại') RETURN c\n```"
        return "Kiến thức Đông y chung: không có thông tin cụ thể trong cơ sở dữ liệu."

    def fake_query(cypher: str) -> list[dict]:
        nonlocal query_attempts
        query_attempts += 1
        return []

    graph = build_graph(llm_fn=fake_llm, query_fn=fake_query, max_retries=2, checkpointer=MemorySaver())
    result = graph.invoke(
        {"question": "Cây [Không Tồn Tại] chữa bệnh gì?"},
        config={"configurable": {"thread_id": "t-fallback"}},
    )

    assert query_attempts == 3  # 1 lần đầu + 2 lần retry
    assert result["retry_count"] == 2
    assert result["used_fallback"] is True
    assert "Kiến thức Đông y chung" in result["answer"]


def test_multiturn_memory_keeps_history_per_thread():
    seen_user_prompts = []

    def fake_llm(system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
        seen_user_prompts.append(user_prompt)
        if "Cypher" in system_prompt:
            return "```cypher\nMATCH (c:CÂY_THUỐC) WHERE toLower(c.tên_chính) = toLower('gừng') RETURN c.tên_chính\n```"
        return "Gừng là vị thuốc tính ấm."

    def fake_query(cypher: str) -> list[dict]:
        return [{"c.tên_chính": "Gừng"}]

    graph = build_graph(llm_fn=fake_llm, query_fn=fake_query, checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": "t-mem"}}

    graph.invoke({"question": "Cây [Gừng] có tính vị gì?"}, config=cfg)
    graph.invoke({"question": "Cây đó còn chữa bệnh gì nữa?"}, config=cfg)

    # Lượt 2 phải nhận được ngữ cảnh của lượt 1 trong prompt
    assert any("Cây [Gừng] có tính vị gì?" in p for p in seen_user_prompts[2:])


def test_llm_exception_handled_gracefully():
    def failing_llm(system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
        raise TimeoutError("LLM timeout")

    def fake_query(cypher: str) -> list[dict]:
        return []

    graph = build_graph(llm_fn=failing_llm, query_fn=fake_query, max_retries=1, checkpointer=MemorySaver())
    result = graph.invoke(
        {"question": "[Gừng] chữa bệnh gì?"},
        config={"configurable": {"thread_id": "t-timeout"}},
    )

    assert result["used_fallback"] is True
    assert isinstance(result["answer"], str) and len(result["answer"]) > 0


def test_serialize_results_handles_non_json_objects():
    class FakeNeo4jNode:
        def __str__(self):
            return "<Node CÂY_THUỐC tên_chính='Gừng'>"

    serialized = serialize_results([{"node": FakeNeo4jNode(), "items": ["a", "b"]}])
    assert serialized == [{"node": "<Node CÂY_THUỐC tên_chính='Gừng'>", "items": ["a", "b"]}]

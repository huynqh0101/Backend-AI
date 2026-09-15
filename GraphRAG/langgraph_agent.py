"""LangGraph Self-Correcting GraphRAG workflow cho hệ thống hỏi đáp Đông y."""

from __future__ import annotations

import logging
import re
from typing import Any, Callable, Literal, Optional, TypedDict
from uuid import uuid4

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from GraphRAG.config import get_llm_client, get_neo4j_driver, get_settings
from GraphRAG.schema import KG_SCHEMA

logger = logging.getLogger(__name__)

LLMCallable = Callable[[str, str, float], str]
QueryCallable = Callable[[str], list[dict[str, Any]]]

_WRITE_CYPHER_PATTERN = re.compile(
    r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|FOREACH|LOAD\s+CSV)\b|\bCALL\s+(?:dbms|apoc\.)",
    re.IGNORECASE,
)

_GREETING_PATTERNS = (
    r"^(xin\s+)?chào(\s+bạn|\s+em|\s+anh|\s+chị|\s+bot|\s+ai)?[!?. ]*$",
    r"^(hello|hi|hey|good\s+morning|good\s+evening)[!?. ]*$",
    r"^(cảm\s+ơn|thanks|thank\s+you)(\s+(?:bạn|nhiều|nhé|nha|lắm))*[!?. ]*$",
    r"^(tạm\s+biệt|bye|goodbye)[!?. ]*$",
    r"^bạn\s+là\s+ai\??$",
)

_HOP2_PATTERNS = (
    (r"(là triệu chứng của bệnh|triệu chứng của bệnh nào).+(cây|bài thuốc|chữa)", "2hop_symptom_disease_treatment"),
    (r"(bệnh\s+\[.*?\]|^[^\[]*bệnh).+(có triệu chứng|biểu hiện).+(cây|bài thuốc)", "2hop_disease_symptom_treatment"),
    (r"(chữa|điều trị).+(bài thuốc).+(nguyên liệu|thành phần|gồm)", "2hop_disease_remedy_ingredients"),
    (r"(cây|thuốc).+(thuộc họ).+(cây.*khác|còn.*cùng họ)", "2hop_herb_family_herb"),
    (r"(bài thuốc).+(nguyên liệu).+(lấy từ|từ cây)", "2hop_remedy_ingredient_herb"),
    (r"(bệnh\s+\[.*?\]).+(triệu chứng).+(bài thuốc)", "2hop_disease_symptom_remedy"),
    (r"(bài thuốc).+(công hiệu).+(bài.*khác|bài nào)", "2hop_remedy_effect_remedy"),
)

_MIXED_PATTERNS = (
    (r"(tên khoa học).+(chữa|điều trị)", "mixed_herb_scientific_disease"),
    (r"(công dụng).+(liều|cách dùng)", "mixed_herb_usage_dosage"),
    (r"(tính vị).+(chữa|điều trị)", "mixed_herb_properties_disease"),
    (r"(thành phần|hóa học).+(công dụng)", "mixed_herb_chemical_usage"),
    (r"(tên khoa học).+(tính vị)", "mixed_herb_scientific_properties"),
    (r"(bài thuốc\s+\[.*?\]).+(nguyên liệu|gồm).+(chữa)", "mixed_remedy_ingredients_disease"),
    (r"(bài thuốc\s+\[.*?\]).+(nguyên liệu|gồm).+(cách dùng|liều)", "mixed_remedy_ingredients_usage"),
    (r"bệnh\s+\[.*?\].+(triệu chứng).+(cây thuốc)", "mixed_disease_symptoms_herbs"),
)

_MAX_HISTORY_TURNS = 6


class GraphRAGState(TypedDict, total=False):
    question: str
    custom_prompt: Optional[str]
    history: list[dict[str, str]]
    route: Literal["general", "dongyi"]
    question_type: Literal["1hop", "2hop", "mixed"]
    sub_type: str
    cypher: str
    db_results: list[dict[str, Any]]
    db_error: Optional[str]
    retry_count: int
    answer: str
    used_fallback: bool


def is_read_only_cypher(cypher: str) -> bool:
    """Chỉ cho phép truy vấn đọc Neo4j, chặn mọi thao tác ghi hoặc quản trị."""
    if not cypher or not cypher.strip():
        return False
    return _WRITE_CYPHER_PATTERN.search(cypher) is None


def clean_cypher(raw: str) -> str:
    """Trích xuất mã Cypher sạch từ phản hồi của LLM."""
    if not raw:
        return ""
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    match = re.search(r"```(?:cypher)?(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if match:
        cypher = match.group(1).strip()
    else:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        cypher = "\n".join(line for line in lines if not line.startswith("//")).strip()
    if ";" in cypher:
        cypher = cypher.split(";", 1)[0].strip()
    return cypher


def _extract_entity_from_brackets(question: str) -> Optional[str]:
    match = re.search(r"\[(.*?)\]", question)
    return match.group(1) if match else None


def classify_and_route(question: str) -> tuple[Literal["general", "dongyi"], Literal["1hop", "2hop", "mixed"], str]:
    """Phân loại câu hỏi thành general (xã giao) hoặc dongyi (1hop / 2hop / mixed)."""
    q_lower = question.strip().lower()
    for pattern in _GREETING_PATTERNS:
        if re.match(pattern, q_lower):
            return "general", "1hop", "greeting"

    for pattern, sub_type in _HOP2_PATTERNS:
        if re.search(pattern, q_lower):
            return "dongyi", "2hop", sub_type

    for pattern, sub_type in _MIXED_PATTERNS:
        if re.search(pattern, q_lower):
            return "dongyi", "mixed", sub_type

    return "dongyi", "1hop", "simple"


def _serialize_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _serialize_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_serialize_value(v) for v in value]
    try:
        return {str(k): _serialize_value(v) for k, v in dict(value).items()}
    except Exception:
        return str(value)


def serialize_results(results: list[Any]) -> list[Any]:
    """Chuyển kết quả Neo4j sang kiểu JSON-serializable an toàn."""
    return [_serialize_value(item) for item in (results or [])]


def _format_history(history: list[dict[str, str]], limit: int = 3) -> str:
    if not history:
        return ""
    recent = history[-limit:]
    lines = []
    for turn in recent:
        lines.append(f"- Người dùng: {turn.get('question', '')}")
        lines.append(f"  Trợ lý: {turn.get('answer', '')}")
    return "\n".join(lines)


def _default_llm_fn(system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
    settings = get_settings()
    client = get_llm_client(settings)
    response = client.chat.completions.create(
        model=settings.llm_model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        max_tokens=1024,
    )
    return (response.choices[0].message.content or "").strip()


_neo4j_driver = None


def _default_query_fn(cypher: str) -> list[dict[str, Any]]:
    global _neo4j_driver
    settings = get_settings()
    if _neo4j_driver is None:
        _neo4j_driver = get_neo4j_driver(settings)
    with _neo4j_driver.session(database=settings.neo4j_database) as session:
        result = session.run(cypher)
        return [dict(record) for record in result]


def _append_history(history: list[dict[str, str]], question: str, answer: str) -> list[dict[str, str]]:
    updated = list(history or [])
    updated.append({"question": question, "answer": answer})
    return updated[-_MAX_HISTORY_TURNS:]


def build_graph(
    llm_fn: Optional[LLMCallable] = None,
    query_fn: Optional[QueryCallable] = None,
    max_retries: Optional[int] = None,
    checkpointer: Any = None,
):
    """Xây dựng và compile LangGraph StateGraph cho Dongyi GraphRAG."""
    llm = llm_fn or _default_llm_fn
    run_db = query_fn or _default_query_fn
    retry_limit = get_settings().max_cypher_retries if max_retries is None else max_retries

    def route_node(state: GraphRAGState) -> GraphRAGState:
        route, qtype, sub_type = classify_and_route(state["question"])
        # Reset các trường của lượt hiện tại nhưng giữ lại history của thread
        return {
            "route": route,
            "question_type": qtype,
            "sub_type": sub_type,
            "cypher": "",
            "db_results": [],
            "db_error": None,
            "retry_count": 0,
            "answer": "",
            "used_fallback": False,
        }

    def generate_cypher_node(state: GraphRAGState) -> GraphRAGState:
        question = state["question"]
        qtype = state.get("question_type", "1hop")
        entity = _extract_entity_from_brackets(question)
        history_text = _format_history(state.get("history", []))

        system_prompt = (
            "Bạn là chuyên gia Neo4j Cypher cho hệ thống Đông y.\n"
            "Chỉ trả về MỘT câu truy vấn Cypher đọc dữ liệu trong block ```cypher ... ```.\n"
            "Không giải thích, không comment. Dùng toLower() khi so sánh chuỗi và giới hạn kết quả bằng collect(DISTINCT ...)[0..10] hoặc LIMIT 10.\n"
            f"Loại câu hỏi: {qtype}.\n\n{KG_SCHEMA}"
        )
        parts = [f"Câu hỏi: {question}"]
        if entity:
            parts.append(f"Entity chính: {entity}")
        if history_text:
            parts.append(f"Ngữ cảnh hội thoại gần nhất (dùng để giải quyết đại từ nếu có):\n{history_text}")
        user_prompt = "\n\n".join(parts)

        try:
            raw = llm(system_prompt, user_prompt, 0.1)
            return {"cypher": clean_cypher(raw), "db_error": None}
        except Exception as exc:
            logger.warning("Lỗi gọi LLM sinh Cypher: %s", exc)
            return {"cypher": "", "db_error": f"LLM error: {exc}"}

    def execute_cypher_node(state: GraphRAGState) -> GraphRAGState:
        cypher = state.get("cypher", "")
        if not cypher:
            return {"db_results": [], "db_error": state.get("db_error") or "Cypher query rỗng."}
        if not is_read_only_cypher(cypher):
            return {
                "db_results": [],
                "db_error": "Câu lệnh Cypher bị từ chối vì chứa thao tác ghi/quản trị (chỉ cho phép truy vấn đọc).",
            }
        try:
            rows = run_db(cypher)
            serialized = serialize_results(rows)
            if not serialized:
                return {"db_results": [], "db_error": "Truy vấn không trả về kết quả nào."}
            return {"db_results": serialized, "db_error": None}
        except Exception as exc:
            logger.warning("Lỗi thực thi Cypher: %s", exc)
            return {"db_results": [], "db_error": str(exc)}

    def repair_cypher_node(state: GraphRAGState) -> GraphRAGState:
        next_retry = state.get("retry_count", 0) + 1
        system_prompt = (
            "Bạn là chuyên gia Neo4j Cypher. Nhiệm vụ: SỬA CÂU TRUY VẤN CYPHER bị lỗi hoặc không có kết quả.\n"
            "Chỉ trả về MỘT câu truy vấn Cypher đọc dữ liệu hợp lệ trong block ```cypher ... ```.\n"
            "Gợi ý khi kết quả rỗng: thử dùng CONTAINS thay cho =, kiểm tra node TÊN_KHÁC ([:CÒN_GỌI_LÀ]), "
            "hoặc kiểm tra đúng tên property/relationship trong schema.\n\n"
            f"{KG_SCHEMA}"
        )
        user_prompt = (
            f"Câu hỏi gốc: {state['question']}\n"
            f"Cypher cũ:\n{state.get('cypher', '')}\n"
            f"Lỗi / Lý do cần sửa: {state.get('db_error', 'Không có kết quả')}\n"
            "Hãy viết lại câu Cypher chính xác hơn."
        )
        try:
            raw = llm(system_prompt, user_prompt, 0.1)
            return {"cypher": clean_cypher(raw), "retry_count": next_retry, "db_error": None}
        except Exception as exc:
            logger.warning("Lỗi gọi LLM sửa Cypher: %s", exc)
            return {"cypher": "", "retry_count": next_retry, "db_error": f"LLM repair error: {exc}"}

    def generate_answer_node(state: GraphRAGState) -> GraphRAGState:
        question = state["question"]
        results = state.get("db_results", [])
        custom_prompt = state.get("custom_prompt")
        context = "\n".join(str(r) for r in results)

        system_prompt = custom_prompt or (
            "Bạn là trợ lý Đông y Việt Nam. Dựa trên thông tin truy xuất từ cơ sở dữ liệu Neo4j, "
            "hãy trả lời ngắn gọn, chính xác, dễ hiểu bằng tiếng Việt (định dạng Markdown nếu cần). "
            "Chỉ sử dụng thông tin được cung cấp, không giải thích cách truy vấn."
        )
        user_prompt = f"Thông tin từ Neo4j:\n{context}\n\nCâu hỏi: {question}"

        try:
            answer = llm(system_prompt, user_prompt, 0.4)
            if not answer:
                answer = "Không thể tổng hợp câu trả lời từ dữ liệu truy xuất."
        except Exception as exc:
            logger.warning("Lỗi gọi LLM tổng hợp câu trả lời: %s", exc)
            answer = "Xin lỗi, hệ thống tạm thời gặp sự cố khi tổng hợp câu trả lời."

        return {
            "answer": answer,
            "used_fallback": False,
            "history": _append_history(state.get("history", []), question, answer),
        }

    def fallback_llm_node(state: GraphRAGState) -> GraphRAGState:
        question = state["question"]
        route = state.get("route", "dongyi")
        history_text = _format_history(state.get("history", []))

        if route == "general":
            system_prompt = (
                "Bạn là trợ lý Đông y Việt Nam thân thiện. Trả lời ngắn gọn, lịch sự bằng tiếng Việt."
            )
        else:
            system_prompt = (
                "Bạn là chuyên gia Đông y Việt Nam. Cơ sở dữ liệu hiện không có bản ghi khớp trực tiếp; "
                "hãy trả lời ngắn gọn dựa trên kiến thức y học cổ truyền phổ thông và nêu rõ nếu cần tham khảo thầy thuốc."
            )

        user_prompt = f"Câu hỏi: {question}"
        if history_text:
            user_prompt = f"Ngữ cảnh gần nhất:\n{history_text}\n\n{user_prompt}"

        try:
            answer = llm(system_prompt, user_prompt, 0.5)
            if not answer:
                answer = "Xin lỗi, tôi chưa có đủ thông tin để trả lời câu hỏi này."
        except Exception as exc:
            logger.warning("Lỗi gọi LLM fallback: %s", exc)
            answer = "Xin lỗi, hệ thống AI hiện đang gặp sự cố kết nối. Vui lòng thử lại sau."

        return {
            "answer": answer,
            "used_fallback": True,
            "history": _append_history(state.get("history", []), question, answer),
        }

    def after_route(state: GraphRAGState) -> str:
        return "fallback_llm" if state.get("route") == "general" else "generate_cypher"

    def after_execute(state: GraphRAGState) -> str:
        if state.get("db_results"):
            return "generate_answer"
        if state.get("retry_count", 0) < retry_limit:
            return "repair_cypher"
        return "fallback_llm"

    builder = StateGraph(GraphRAGState)
    builder.add_node("route", route_node)
    builder.add_node("generate_cypher", generate_cypher_node)
    builder.add_node("execute_cypher", execute_cypher_node)
    builder.add_node("repair_cypher", repair_cypher_node)
    builder.add_node("generate_answer", generate_answer_node)
    builder.add_node("fallback_llm", fallback_llm_node)

    builder.add_edge(START, "route")
    builder.add_conditional_edges(
        "route",
        after_route,
        {"fallback_llm": "fallback_llm", "generate_cypher": "generate_cypher"},
    )
    builder.add_edge("generate_cypher", "execute_cypher")
    builder.add_conditional_edges(
        "execute_cypher",
        after_execute,
        {
            "generate_answer": "generate_answer",
            "repair_cypher": "repair_cypher",
            "fallback_llm": "fallback_llm",
        },
    )
    builder.add_edge("repair_cypher", "execute_cypher")
    builder.add_edge("generate_answer", END)
    builder.add_edge("fallback_llm", END)

    return builder.compile(checkpointer=checkpointer)


_default_graph = None


def _get_default_graph():
    global _default_graph
    if _default_graph is None:
        # shortcut: MemorySaver lưu lịch sử trong RAM; nâng cấp sang SqliteSaver/PostgresSaver khi chạy multi-worker
        _default_graph = build_graph(checkpointer=MemorySaver())
    return _default_graph


def ask_dongyi(
    question: str,
    thread_id: Optional[str] = None,
    custom_prompt: Optional[str] = None,
) -> dict[str, Any]:
    """Hàm entry-point cho API/CLI gọi LangGraph Dongyi GraphRAG."""
    resolved_thread = thread_id or str(uuid4())
    graph = _get_default_graph()
    state = graph.invoke(
        {"question": question, "custom_prompt": custom_prompt},
        config={"configurable": {"thread_id": resolved_thread}},
    )
    return {
        "answer": state.get("answer", ""),
        "sources": state.get("db_results", []),
        "cypher": state.get("cypher", ""),
        "used_fallback": bool(state.get("used_fallback", False)),
        "retries": int(state.get("retry_count", 0)),
        "route": state.get("route", "dongyi"),
        "thread_id": resolved_thread,
    }

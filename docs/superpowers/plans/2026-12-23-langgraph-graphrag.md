# LangGraph Self-Correcting GraphRAG & Backend Refactor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Tích hợp workflow LangGraph (`StateGraph` có self-correction Cypher và multi-turn memory) vào backend chính, đồng thời sửa các lỗi bảo mật/schema/đường dẫn ở các file luồng chính.

**Architecture:** Tách cấu hình (`GraphRAG/config.py`) và schema dùng chung (`GraphRAG/schema.py` thống nhất quan hệ `CẢI_THIỆN_TRIỆU_CHỨNG`), xây dựng đồ thị LangGraph có dependency injection (`GraphRAG/langgraph_agent.py`) để dễ test không cần Neo4j/LLM thật, rồi nối vào Flask API (`app.py`) và dọn secret/path ở các file luồng chính cũ.

**Tech Stack:** Python 3.12, LangGraph (`langgraph`), Flask + Flask-CORS, OpenAI SDK, Neo4j Python Driver, `python-dotenv`, `pytest`.

**Spec:** `docs/superpowers/specs/2026-12-23-langgraph-graphrag-design.md`

## Global Constraints

- Python 3.12+, dùng `.venv/` trong repo (đã nằm trong `.gitignore`).
- Tuyệt đối không hardcode API key (`sk-...`) hay mật khẩu Neo4j (`huy1552004`) trong các file luồng chính.
- Thống nhất tên quan hệ giữa `BÀI_THUỐC` và `TRIỆU_CHỨNG` là `CẢI_THIỆN_TRIỆU_CHỨNG` (không dùng `TRỊ_TRIỆU_CHỨNG`).
- Giữ nguyên contract response `POST /generate` có 2 key bắt buộc `answer` (str) và `sources` (list) cho NestJS.
- Không chỉnh sửa hay xóa các script thực nghiệm cũ trong `GraphRAG/experiments/`, `GraphRAG/ablation/`, `GraphRAG/benchmark/`, `LightRAG/`.

## Review Focus

1. **Prompt injection / Cypher ghi dữ liệu**: LLM sinh nhầm câu lệnh `DELETE`/`MERGE`/`SET`/`CREATE`/`DROP`/`REMOVE` → `is_read_only_cypher()` phải chặn trước khi gửi sang Neo4j và chuyển sang nhánh sửa lỗi/fallback.
2. **Câu hỏi rỗng hoặc toàn khoảng trắng trên `POST /generate`**: phải trả HTTP 400 thay vì gọi LLM tốn token.
3. **LLM API lỗi mạng / timeout ở bất kỳ node nào**: không được crash uncaught exception; trả về thông báo lỗi thân thiện hoặc fallback sạch, và API trả HTTP 500 JSON nếu lỗi không thể phục hồi.
4. **Dữ liệu trả về từ Neo4j chứa object không JSON-serializable** (ví dụ `Node`, `Relationship`, `DateTime`): `serialize_results()` phải chuyển đổi an toàn sang `dict`/`str` để `jsonify` không bao giờ lỗi.
5. **Import module khi chưa cấu hình `.env` / Neo4j chưa bật**: import `GraphRAG.config`, `GraphRAG.langgraph_agent`, `app` phải thành công (lazy client init) để unit test và healthcheck hoạt động bình thường.

---

### Task 1: Environment Setup, Config & Shared Schema

**Files:**
- Create: `requirements.txt`
- Create: `.env.example`
- Create: `GraphRAG/config.py`
- Create: `GraphRAG/schema.py`
- Test: `tests/test_config_and_schema.py`

**Interfaces:**
- Produces:
  - `GraphRAG.config.Settings` (dataclass: `llm_base_url: str`, `llm_api_key: str`, `llm_model: str`, `llm_timeout: float`, `neo4j_uri: str`, `neo4j_user: str`, `neo4j_pass: str`, `neo4j_database: str`, `max_cypher_retries: int`)
  - `GraphRAG.config.get_settings() -> Settings`
  - `GraphRAG.config.get_llm_client(settings: Settings | None = None) -> OpenAI`
  - `GraphRAG.config.get_neo4j_driver(settings: Settings | None = None) -> Driver`
  - `GraphRAG.schema.KG_SCHEMA: str`

- [ ] **Step 1: Tạo `requirements.txt`, `.env.example` và cài đặt `.venv`**

Tạo `requirements.txt` gồm: `flask`, `flask-cors`, `python-dotenv`, `openai`, `neo4j`, `langgraph`, `pytest`.
Tạo `.env.example` khai báo: `FPT_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`, `LLM_TIMEOUT`, `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASS`, `NEO4J_DATABASE`, `MAX_CYPHER_RETRIES`.
Chạy:
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```
Expected: Exit code 0, `.venv/bin/pytest --version` chạy được.

- [ ] **Step 2: Viết failing test `tests/test_config_and_schema.py`**

```python
from GraphRAG.config import get_settings
from GraphRAG.schema import KG_SCHEMA


def test_get_settings_reads_env(monkeypatch):
    monkeypatch.setenv("FPT_API_KEY", "test-key")
    monkeypatch.setenv("NEO4J_URI", "neo4j://example:7687")
    monkeypatch.setenv("NEO4J_USER", "neo4j")
    monkeypatch.setenv("NEO4J_PASS", "secret")
    monkeypatch.setenv("NEO4J_DATABASE", "dongyi")
    monkeypatch.setenv("MAX_CYPHER_RETRIES", "2")

    s = get_settings()
    assert s.llm_api_key == "test-key"
    assert s.neo4j_uri == "neo4j://example:7687"
    assert s.neo4j_database == "dongyi"
    assert s.max_cypher_retries == 2


def test_get_settings_has_no_hardcoded_secrets(monkeypatch):
    monkeypatch.delenv("FPT_API_KEY", raising=False)
    monkeypatch.delenv("NEO4J_PASS", raising=False)
    s = get_settings()
    assert s.llm_api_key == ""
    assert s.neo4j_pass == ""


def test_schema_uses_cai_thien_trieu_chung():
    assert "CẢI_THIỆN_TRIỆU_CHỨNG" in KG_SCHEMA
    assert "TRỊ_TRIỆU_CHỨNG" not in KG_SCHEMA
```

- [ ] **Step 3: Chạy test xác nhận fail**

Run: `.venv/bin/pytest tests/test_config_and_schema.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'GraphRAG.config'`).

- [ ] **Step 4: Cài đặt `GraphRAG/config.py` và `GraphRAG/schema.py`**

- `GraphRAG/config.py`: gọi `load_dotenv()`, định nghĩa `Settings`, `get_settings()`, `get_llm_client()`, `get_neo4j_driver()` (lazy, không tạo driver/client ở mức top-level module). Default `llm_base_url="https://mkp-api.fptcloud.jp"`, `llm_model="Llama-3.3-70B-Instruct"`, `neo4j_uri="neo4j://localhost:7687"`, `neo4j_user="neo4j"`, `neo4j_database="dongyi"`, `max_cypher_retries=2`, `llm_timeout=20.0`.
- `GraphRAG/schema.py`: chứa `KG_SCHEMA` chuẩn từ `query_Llama_v3.py`, đổi `TRỊ_TRIỆU_CHỨNG` thành `CẢI_THIỆN_TRIỆU_CHỨNG`.

- [ ] **Step 5: Chạy test xác nhận pass**

Run: `.venv/bin/pytest tests/test_config_and_schema.py -v`
Expected: 3 passed.

- [ ] **Step 6: Commit**

```bash
git add requirements.txt .env.example GraphRAG/config.py GraphRAG/schema.py tests/test_config_and_schema.py
git commit -m "feat: add config, unified KG schema, and requirements"
```

---

### Task 2: LangGraph Self-Correcting GraphRAG Agent

**Files:**
- Create: `GraphRAG/langgraph_agent.py`
- Test: `tests/test_langgraph_agent.py`

**Interfaces:**
- Consumes: `GraphRAG.config.get_settings`, `get_llm_client`, `get_neo4j_driver`; `GraphRAG.schema.KG_SCHEMA`
- Produces:
  - `GraphRAG.langgraph_agent.is_read_only_cypher(cypher: str) -> bool`
  - `GraphRAG.langgraph_agent.clean_cypher(raw: str) -> str`
  - `GraphRAG.langgraph_agent.classify_and_route(question: str) -> tuple[str, str, str]` (`route`, `question_type`, `sub_type`)
  - `GraphRAG.langgraph_agent.serialize_results(results: list) -> list`
  - `GraphRAG.langgraph_agent.build_graph(llm_fn=None, query_fn=None, max_retries: int | None = None, checkpointer=None)`
  - `GraphRAG.langgraph_agent.ask_dongyi(question: str, thread_id: str | None = None, custom_prompt: str | None = None) -> dict`
    Trả về dict: `{"answer": str, "sources": list, "cypher": str, "used_fallback": bool, "retries": int, "route": str, "thread_id": str}`

- [ ] **Step 1: Viết failing test `tests/test_langgraph_agent.py`**

Viết các test case dùng fake `llm_fn(system_prompt, user_prompt, temperature)` và fake `query_fn(cypher)`:
- `test_is_read_only_cypher_blocks_write_ops`: chặn `CREATE`, `MERGE`, `DELETE`, `DETACH DELETE`, `SET`, `REMOVE`, `DROP`, `CALL dbms.shutdown()`, cho qua `MATCH ... RETURN ...`.
- `test_general_route_skips_neo4j`: câu hỏi `"Xin chào bạn"` đi thẳng `fallback_llm`, `query_fn` không được gọi, `route == "general"`, `used_fallback is True`.
- `test_happy_path_dongyi_1hop`: câu hỏi `"[Gừng] chữa bệnh gì?"` → sinh Cypher → chạy `query_fn` có kết quả → sinh answer từ KG (`used_fallback is False`, `retries == 0`, `sources` có dữ liệu).
- `test_self_correction_repairs_failed_cypher`: lần 1 `query_fn` raise `RuntimeError("Invalid syntax")`, graph gọi `repair_cypher` (prompt có chứa thông báo lỗi), lần 2 `query_fn` thành công → `used_fallback is False`, `retries == 1`.
- `test_write_cypher_rejected_and_repaired`: lần 1 LLM sinh `MATCH (n) DETACH DELETE n`, `execute_cypher` từ chối không gọi `query_fn`, sang `repair_cypher` sinh query đọc hợp lệ → thành công.
- `test_exhausted_retries_falls_back_to_llm`: `query_fn` luôn trả `[]`, sau `max_retries=2` graph gọi `fallback_llm` (`used_fallback is True`, `retries == 2`).
- `test_multiturn_memory_keeps_history_per_thread`: gọi 2 lượt cùng `thread_id="t1"` với `MemorySaver`; kiểm tra prompt lượt 2 nhận được ngữ cảnh lượt 1.
- `test_llm_exception_handled_gracefully`: `llm_fn` raise `TimeoutError` → trả về câu trả lời lỗi thân thiện, không văng uncaught exception.
- `test_serialize_results_handles_non_json_objects`: object custom / non-dict được serialize an toàn sang `str` hoặc `dict`.

- [ ] **Step 2: Chạy test xác nhận fail**

Run: `.venv/bin/pytest tests/test_langgraph_agent.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'GraphRAG.langgraph_agent'`).

- [ ] **Step 3: Cài đặt `GraphRAG/langgraph_agent.py`**

- Dùng `langgraph.graph.StateGraph`, `START`, `END` và `langgraph.checkpoint.memory.MemorySaver`.
- Các node:
  - `route_node`: phân loại `general` (chào hỏi/cảm ơn/câu xã giao ngắn không chứa từ khóa Đông y hoặc ngoặc `[...]`) vs `dongyi` (`1hop` / `2hop` / `mixed`, kế thừa regex từ `query_Llama_v3.py`).
  - `generate_cypher_node`: gọi LLM sinh Cypher theo `KG_SCHEMA` (có kèm 2 lượt lịch sử gần nhất nếu multi-turn).
  - `execute_cypher_node`: kiểm tra `is_read_only_cypher`, chạy `query_fn`, bắt exception lưu vào `db_error`.
  - `repair_cypher_node`: tăng `retry_count`, gọi LLM sửa Cypher dựa trên `cypher` cũ + `db_error` (hoặc gợi ý nới điều kiện `CONTAINS` / kiểm tra `TÊN_KHÁC` nếu kết quả rỗng).
  - `generate_answer_node`: tổng hợp câu trả lời tiếng Việt từ `db_results` (tôn trọng `custom_prompt` nếu có), cập nhật `history`.
  - `fallback_llm_node`: trả lời bằng kiến thức Đông y chung của LLM (hoặc trả lời xã giao nếu `route == "general"`), cập nhật `history`.
- Conditional edges:
  - Sau `route_node`: `general` → `fallback_llm_node`; `dongyi` → `generate_cypher_node`.
  - Sau `execute_cypher_node`: có `db_results` → `generate_answer_node`; không có và `retry_count < max_retries` → `repair_cypher_node`; hết retry → `fallback_llm_node`.
- Giữ một default compiled graph (singleton lazy với `MemorySaver`) cho `ask_dongyi(...)`.

- [ ] **Step 4: Chạy test xác nhận pass**

Run: `.venv/bin/pytest tests/test_langgraph_agent.py -v`
Expected: All tests in `tests/test_langgraph_agent.py` PASS.

- [ ] **Step 5: Commit**

```bash
git add GraphRAG/langgraph_agent.py tests/test_langgraph_agent.py
git commit -m "feat: implement LangGraph self-correcting GraphRAG workflow"
```

---

### Task 3: Refactor Flask API (`app.py`)

**Files:**
- Modify: `app.py`
- Test: `tests/test_app.py`

**Interfaces:**
- Consumes: `GraphRAG.langgraph_agent.ask_dongyi`
- Produces:
  - `GET /health` → HTTP 200 `{"status": "ok"}`
  - `POST /generate` (body: `{"question": str, "prompt"?: str, "thread_id"?: str}`) → HTTP 200 `{"answer": str, "sources": list, "thread_id": str, "used_fallback": bool, "cypher": str}`

- [ ] **Step 1: Viết failing test `tests/test_app.py`**

Dùng `app.test_client()` và `monkeypatch` hàm `ask_dongyi`:
- `test_health_endpoint`: `GET /health` trả 200 `{"status": "ok"}`.
- `test_generate_success`: `POST /generate` với `{"question": "Gừng chữa bệnh gì?", "thread_id": "abc"}` trả 200 có `answer`, `sources`, `thread_id == "abc"`.
- `test_generate_missing_or_blank_question_returns_400`: body rỗng, thiếu `question`, hoặc `question: "   "` đều trả 400 `{"error": ...}`.
- `test_generate_internal_error_returns_500_json`: `ask_dongyi` raise `RuntimeError("boom")` → trả 500 JSON có key `error`, không lộ traceback.

- [ ] **Step 2: Chạy test xác nhận fail**

Run: `.venv/bin/pytest tests/test_app.py -v`
Expected: FAIL.

- [ ] **Step 3: Refactor `app.py`**

- Thay import `GraphRAG.query_Llama_v1` bằng `GraphRAG.langgraph_agent.ask_dongyi`.
- Validate `question` là `str` và `question.strip()` khác rỗng → 400 nếu sai.
- Hỗ trợ `prompt` và `thread_id` tùy chọn.
- Thêm `GET /health`, bọc `try/except` trả 500 JSON khi có lỗi không mong muốn.
- Cấu hình `PORT` / `FLASK_DEBUG` đọc từ env (mặc định `5001`, `debug=False`).

- [ ] **Step 4: Chạy test xác nhận pass**

Run: `.venv/bin/pytest tests/test_app.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add app.py tests/test_app.py
git commit -m "refactor: wire Flask API to LangGraph workflow with validation and healthcheck"
```

---

### Task 4: Fix Legacy Main-Flow Scripts (Secrets, Schema, Paths)

**Files:**
- Modify: `GraphRAG/create_KG_combined_v5.py`
- Modify: `GraphRAG/query_Llama_v1.py`
- Modify: `GraphRAG/query_Llama_v2.py`
- Modify: `GraphRAG/query_Llama_v3.py`
- Test: `tests/test_hygiene.py`

**Interfaces:**
- Consumes: `GraphRAG.config.get_settings`

- [ ] **Step 1: Viết failing test `tests/test_hygiene.py`**

Kiểm tra trên danh sách file luồng chính (`app.py`, `GraphRAG/config.py`, `GraphRAG/schema.py`, `GraphRAG/langgraph_agent.py`, `GraphRAG/create_KG_combined_v5.py`, `GraphRAG/query_Llama_v1.py`, `GraphRAG/query_Llama_v2.py`, `GraphRAG/query_Llama_v3.py`):
- Không file nào chứa chuỗi hardcode `sk-` hoặc `huy1552004`.
- Không file nào chứa `TRỊ_TRIỆU_CHỨNG`.
- `GraphRAG/create_KG_combined_v5.py` không chứa `..\data\`.

- [ ] **Step 2: Chạy test xác nhận fail**

Run: `.venv/bin/pytest tests/test_hygiene.py -v`
Expected: FAIL (phát hiện `sk-`, `huy1552004`, `TRỊ_TRIỆU_CHỨNG`, `..\data\`).

- [ ] **Step 3: Cập nhật 4 file luồng chính**

- `GraphRAG/create_KG_combined_v5.py`: dùng `get_settings()` cho `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASS`, `NEO4J_DATABASE`; dùng `Path(__file__).resolve().parent.parent / "data" / "cay_thuoc.csv"` và `"bai_thuoc.csv"`.
- `GraphRAG/query_Llama_v1.py`, `v2.py`, `v3.py`: đổi `API_KEY = os.getenv("FPT_API_KEY", "")`, thay `TRỊ_TRIỆU_CHỨNG` thành `CẢI_THIỆN_TRIỆU_CHỨNG`, gỡ các đường dẫn `D:\Code\...` còn sót lại ở comment/main thành đường dẫn tương đối qua `Path`.

- [ ] **Step 4: Chạy toàn bộ test suite & kiểm tra cú pháp**

Run:
```bash
.venv/bin/pytest -v && .venv/bin/python -m py_compile app.py GraphRAG/config.py GraphRAG/schema.py GraphRAG/langgraph_agent.py GraphRAG/create_KG_combined_v5.py GraphRAG/query_Llama_v1.py GraphRAG/query_Llama_v2.py GraphRAG/query_Llama_v3.py
```
Expected: Tất cả tests PASS và `py_compile` exit code 0.

- [ ] **Step 5: Commit**

```bash
git add GraphRAG/create_KG_combined_v5.py GraphRAG/query_Llama_v1.py GraphRAG/query_Llama_v2.py GraphRAG/query_Llama_v3.py tests/test_hygiene.py
git commit -m "fix: remove hardcoded secrets, unify symptom relation, and fix cross-platform paths"
```

# Thiết kế: Tích hợp LangGraph Self-Correcting GraphRAG & Refactor Backend Chính

## 1. Mục tiêu & Lý do
Repo hiện có backend Flask (`app.py`) gọi trực tiếp `GraphRAG/query_Llama_v1.py` (không phân loại câu hỏi, không tự sửa lỗi Cypher, không nhớ ngữ cảnh hội thoại), trong khi `query_Llama_v3.py` viết luồng xử lý thủ công bằng `if/else`. Ngoài ra, codebase tồn tại một số lỗi cấu hình và đồng bộ schema (hardcode API key/password, lệch tên quan hệ giữa script tạo KG và schema truy vấn, đường dẫn Windows).

Mục tiêu đợt này là **nâng cấp luồng backend chính sang LangGraph** và **sửa các lỗi nền tảng** để hệ thống chạy ổn định, an toàn và dễ bảo trì.

## 2. Phạm vi (Goals / Non-goals / Anti-goals)
- **Goals**:
  - Xây dựng workflow LangGraph (`StateGraph`) cho bài toán hỏi đáp Đông y trên Neo4j với: định tuyến (`general` vs `dongyi`), phân loại `1hop`/`2hop`/`mixed`, vòng lặp tự sửa Cypher (tối đa 2 lần retry khi lỗi cú pháp hoặc kết quả rỗng), fallback LLM khi KG không có dữ liệu, và lưu lịch sử hội thoại theo `thread_id` (`MemorySaver`).
  - Refactor `app.py` để gọi workflow LangGraph mới, giữ nguyên tương thích API `POST /generate` (`answer`, `sources`) cho NestJS, đồng thời hỗ trợ thêm `thread_id` tùy chọn và thêm endpoint `GET /health`.
  - Sửa lỗi lệch quan hệ `CẢI_THIỆN_TRIỆU_CHỨNG` vs `TRỊ_TRIỆU_CHỨNG` giữa `create_KG_combined_v5.py` và `KG_SCHEMA` (thống nhất dùng `CẢI_THIỆN_TRIỆU_CHỨNG` theo đúng dữ liệu Neo4j do `create_KG_combined_v5.py` tạo ra).
  - Gỡ hardcode API key / mật khẩu Neo4j ở các file luồng chính (`app.py`, `GraphRAG/config.py`, `GraphRAG/create_KG_combined_v5.py`, `GraphRAG/query_Llama_v1..v3.py`), chuẩn hóa đường dẫn bằng `pathlib`, bổ sung `.env.example` và `requirements.txt`.
  - Có unit test (mock Neo4j & LLM) kiểm chứng đầy đủ các nhánh của LangGraph và API Flask.
- **Non-goals**:
  - Không đụng vào hay xóa các script thực nghiệm/khóa luận trong `GraphRAG/experiments/`, `GraphRAG/ablation/`, `GraphRAG/benchmark/`, `LightRAG/` (tránh làm hỏng lịch sử thực nghiệm).
  - Không tích hợp FAISS hay LightRAG ở đợt này.
- **Anti-goals**:
  - Không phá vỡ contract response `{answer, sources}` hiện tại của `POST /generate`.
  - Không tạo thêm lớp abstraction thừa ngoài các node LangGraph và module config/neo4j tối thiểu.

## 3. Ràng buộc
- Python 3.12+, cài dependencies trong `.venv/` (đã có trong `.gitignore`).
- LLM provider giữ nguyên OpenAI-compatible client (FPT Cloud `Llama-3.3-70B-Instruct` mặc định, cấu hình qua biến môi trường `LLM_BASE_URL`, `FPT_API_KEY`, `LLM_MODEL`).
- Neo4j cấu hình qua `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASS`, `NEO4J_DATABASE` (mặc định `dongyi`).
- Khởi tạo client Neo4j/LLM theo kiểu lazy hoặc kiểm tra rõ ràng để import module / chạy unit test không bị crash khi chưa cấu hình Neo4j local.

## 4. Các phương án đã cân nhắc (Approaches)
1. **Phương án 1 (Đã chọn): LangGraph Self-Correcting GraphRAG trên Neo4j + Refactor luồng chính**
   - *Đánh đổi*: Không tận dụng `faiss_index` ở runtime, nhưng nhẹ, độ trễ thấp, dễ debug từng node, và giải quyết trực tiếp bài toán sửa lỗi Cypher + multi-turn.
2. **Phương án 2: LangGraph Hybrid (Neo4j + FAISS Fallback)**
   - *Đánh đổi*: Phủ tốt hơn câu hỏi mô tả dài, nhưng nặng RAM/khởi động do load model embedding + FAISS và cần đồng bộ lại `faiss_index/index.pkl`. Có thể cắm thêm 1 node sau nếu cần.
3. **Phương án 3: LangGraph ReAct Tool-Calling Agent**
   - *Đánh đổi*: Linh hoạt nhất nhưng dễ gọi thừa tool, độ trễ cao và khó kiểm soát chất lượng Cypher với schema chặt.

## 5. Kiến trúc chi tiết (Phương án 1)

### 5.1. Cấu trúc file thay đổi / thêm mới
- `GraphRAG/config.py`: Đọc cấu hình từ `.env` (LLM, Neo4j, retry limit), không hardcode secret.
- `GraphRAG/schema.py`: Chứa `KG_SCHEMA` dùng chung (đã đồng bộ quan hệ `CẢI_THIỆN_TRIỆU_CHỨNG`).
- `GraphRAG/langgraph_agent.py`: Định nghĩa `GraphRAGState`, các node LangGraph, hàm build graph với `MemorySaver`, và hàm facade `ask_dongyi(question, thread_id=None, custom_prompt=None)`.
- `app.py`: Refactor gọi `ask_dongyi(...)`, trả về `{answer, sources, metadata}` (giữ nguyên 2 key bắt buộc `answer`, `sources`), thêm `GET /health` và xử lý lỗi sạch sẽ.
- `GraphRAG/create_KG_combined_v5.py`: Giữ nguyên `CẢI_THIỆN_TRIỆU_CHỨNG`, dùng `config.py` thay vì hardcode mật khẩu Neo4j, và dùng `pathlib.Path` thay cho đường dẫn `..\data\...`.
- `GraphRAG/query_Llama_v1.py`, `v2.py`, `v3.py`: Đồng bộ `TRỊ_TRIỆU_CHỨNG` → `CẢI_THIỆN_TRIỆU_CHỨNG` và gỡ API key hardcode, đọc từ `os.getenv("FPT_API_KEY")` để tránh lộ secret nếu vẫn chạy CLI cũ.
- `.env.example`, `requirements.txt`: Tài liệu hóa biến môi trường và dependencies tối thiểu (`flask`, `flask-cors`, `python-dotenv`, `openai`, `neo4j`, `langgraph`, `pytest`).
- `tests/test_langgraph_agent.py`: Unit test cho các nhánh routing, happy path Neo4j, retry/repair Cypher, fallback LLM, multi-turn `thread_id`, và Flask `/generate`.

### 5.2. Luồng LangGraph (`StateGraph`)
```text
START
  └─► classify_and_route
        ├─► [general] ──────────────────────────► fallback_llm ─► END
        └─► [dongyi]  ─► generate_cypher ─► execute_cypher
                               ▲                  │
                               │     (error/empty & retry_count < max_retries)
                               └──── repair_cypher ◄┘
                                                  │ (has results)
                                                  ├─► generate_answer ─► END
                                                  │ (still empty after retries)
                                                  └─► fallback_llm ────► END
```

- **State (`GraphRAGState`)**:
  - `question: str`
  - `messages: Annotated[list[dict], add_messages]` (hoặc danh sách lượt hỏi-đáp gọn để nhớ ngữ cảnh multi-turn)
  - `custom_prompt: Optional[str]`
  - `route: Literal["general", "dongyi"]`
  - `question_type: Literal["1hop", "2hop", "mixed"]`
  - `sub_type: str`
  - `cypher: str`
  - `db_results: list[dict]`
  - `db_error: Optional[str]`
  - `retry_count: int`
  - `answer: str`
  - `used_fallback: bool`
- **Các điểm lưu ý khi cài đặt**:
  - `classify_and_route`: dùng heuristic/regex nhẹ (kế thừa từ `v3`) kết hợp nhận diện câu chào hỏi/ngoài phạm vi để không tốn thêm 1 lần gọi LLM khi không cần thiết; nếu có lịch sử `messages` trước đó, truyền tóm tắt ngữ cảnh gần nhất vào `generate_cypher` để giải quyết đại từ (*"cây đó"*, *"bài thuốc trên"*).
  - `execute_cypher`: chỉ cho phép truy vấn đọc (chặn các từ khóa ghi như `CREATE`, `MERGE`, `DELETE`, `SET`, `DROP`, `REMOVE` phòng prompt injection từ LLM), bắt exception Neo4j và lưu vào `db_error` thay vì nuốt lỗi im lặng như `v3`.
  - `repair_cypher`: gửi lại câu hỏi, Cypher bị lỗi, `db_error` (hoặc thông báo kết quả rỗng gợi ý dùng `CONTAINS` / kiểm tra `TÊN_KHÁC`) cho LLM để sinh lại query; tối đa `max_retries = 2`.

## 6. Phần để lại cho bước triển khai
- Chi tiết prompt từng node và cách serialize Neo4j Node/Relationship sang JSON.
- Tạo `.venv` và cài đặt gói từ `requirements.txt` để chạy `pytest` xác minh.

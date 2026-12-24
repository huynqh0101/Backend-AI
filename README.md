# Backend-AI — Hệ thống Hỏi đáp Đông y Việt Nam (Knowledge Graph & GraphRAG)

Backend AI phục vụ bài toán **Question Answering (QA) chuyên ngành Y học cổ truyền Việt Nam**, kết hợp **Knowledge Graph (Neo4j)**, **GraphRAG (Text-to-Cypher + LLM)** và **LightRAG**, kèm theo bộ **Benchmark** và các kịch bản thực nghiệm đánh giá hiệu quả truy xuất và sinh câu trả lời.

## 1. Tổng quan & Quy mô Knowledge Graph

Dữ liệu cây thuốc và bài thuốc Đông y được làm sạch, trích xuất thực thể/quan hệ và lưu trữ trên **Neo4j** (`database: dongyi`):

| Thành phần | Số lượng (theo `export_data/summary_statistics.csv`) |
| --- | ---: |
| Cây thuốc (`CÂY_THUỐC`) | 3,160 |
| Bài thuốc (`BÀI_THUỐC`) | 1,709 |
| Nguyên liệu (`NGUYÊN_LIỆU`) | 1,318 |
| Bệnh (`BỆNH`) | 222 |
| Tổng số quan hệ (`Relationships`) | 32,680 |

### Schema đồ thị tri thức
- **10 loại Node**: `CÂY_THUỐC`, `TÊN_KHÁC`, `HỌ_THỰC_VẬT`, `BỘ_PHẬN_DÙNG`, `BỆNH`, `TRIỆU_CHỨNG`, `BÀI_THUỐC`, `NGUYÊN_LIỆU`, `CÔNG_HIỆU`, `CÔNG_DỤNG`.
- **Quan hệ chính**:
  - `(CÂY_THUỐC)-[:CÒN_GỌI_LÀ]->(TÊN_KHÁC)`
  - `(CÂY_THUỐC)-[:THUỘC_HỌ]->(HỌ_THỰC_VẬT)`
  - `(CÂY_THUỐC)-[:SỬ_DỤNG_BỘ_PHẬN]->(BỘ_PHẬN_DÙNG)`
  - `(CÂY_THUỐC)-[:ĐIỀU_TRỊ]->(BỆNH)`
  - `(CÂY_THUỐC)-[:CÓ_CÔNG_DỤNG]->(CÔNG_DỤNG)`
  - `(BÀI_THUỐC)-[:ĐIỀU_TRỊ]->(BỆNH)`
  - `(BÀI_THUỐC)-[:CẢI_THIỆN_TRIỆU_CHỨNG]->(TRIỆU_CHỨNG)`
  - `(BÀI_THUỐC)-[:CÓ_CÔNG_HIỆU]->(CÔNG_HIỆU)`
  - `(BÀI_THUỐC)-[:CHỨA_NGUYÊN_LIỆU {liều_lượng}]->(NGUYÊN_LIỆU)`
  - `(NGUYÊN_LIỆU)-[:LÀ_DƯỢC_LIỆU_TỪ]->(CÂY_THUỐC)`
  - `(BỆNH)-[:CÓ_TRIỆU_CHỨNG]->(TRIỆU_CHỨNG)`

## 2. Cấu trúc thư mục

```text
Backend-AI/
├── app.py                        # Flask API server (POST /generate, CORS cho NestJS/FE)
├── data/                         # Dữ liệu cây thuốc, bài thuốc (TXT/CSV) & bộ benchmark JSON
├── faiss_index/                  # Chỉ mục vector FAISS phục vụ baseline RAG
├── GraphRAG/
│   ├── create_KG_combined_v5.py  # Script xây dựng Knowledge Graph đầy đủ trên Neo4j
│   ├── create_KG_no_*.py         # Các biến thể KG phục vụ ablation (bỏ họ/cây/bài thuốc)
│   ├── query_Llama_v1..v3.py     # Pipeline Text-to-Cypher & QA (1-hop, 2-hop, mixed + fallback)
│   ├── kgraph/                   # Tiền xử lý, làm sạch text, export & kiểm tra KG
│   ├── preprocessing/            # Template Cypher & thử nghiệm với DeepSeek / Gemini
│   ├── benchmark/                # Sinh bộ câu hỏi 1-hop, 2-hop, mixed & thống kê phân bố
│   ├── ablation/                 # Script truy vấn cho các cấu hình ablation
│   └── experiments/              # Thực nghiệm đánh giá (exp1, exp2, exp4, metrics)
└── LightRAG/
    └── dongyi_lightrag.py        # Thử nghiệm LightRAG + Ollama + embedding tiếng Việt -> Neo4j
```

## 3. Các thực nghiệm chính

- **Exp 1 (`GraphRAG/experiments/exp1/`)**: So sánh hiệu quả truy xuất (**Hit Rate**, **MRR**) giữa GraphRAG và Baseline RAG / Hybrid RAG (FAISS) trên câu hỏi 1-hop và 2-hop.
- **Exp 2 (`GraphRAG/experiments/exp2/`)**: Đánh giá chất lượng sinh câu trả lời giữa GraphRAG và Zero-shot LLM (**Llama-3.3-70B**, **DeepSeek**) bằng **LLM-as-a-Judge**.
- **Exp 4 (`GraphRAG/experiments/exp4/` & `GraphRAG/ablation/`)**: **Ablation Study** đánh giá mức độ đóng góp của từng nhóm thực thể (`no_family`, `no_herb`, `no_remedy`) trên câu hỏi 1-hop và 2-hop.

## 4. Hướng dẫn cài đặt & chạy nhanh

### Yêu cầu
- Python 3.11+
- Neo4j 5.x (tạo database `dongyi`)
- API key LLM tương thích chuẩn OpenAI (FPT Cloud / OpenAI / DeepSeek)

### Cài đặt môi trường
```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install flask flask-cors python-dotenv openai neo4j py2neo pandas
```

Tạo file `.env` ở thư mục gốc:
```env
FPT_API_KEY=your_api_key
NEO4J_URI=neo4j://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASS=your_neo4j_password
```

### Xây dựng Knowledge Graph
```bash
python GraphRAG/create_KG_combined_v5.py
```

### Chạy API Server
```bash
python app.py
```
Server mặc định chạy tại `http://localhost:5001`:

```bash
curl -X POST http://localhost:5001/generate \
  -H "Content-Type: application/json" \
  -d '{"question": "Cây gừng chữa bệnh gì?"}'
```

## 5. Nhánh phát triển mở rộng

- **`feat/langgraph-graphrag`**: Tái cấu trúc luồng truy vấn sang **LangGraph (`StateGraph`)** với cơ chế **self-correction Cypher** (tự sửa lỗi truy vấn khi sai cú pháp hoặc kết quả rỗng), chặn lệnh Cypher ghi dữ liệu, hỗ trợ hội thoại nhiều lượt (**multi-turn memory** qua `thread_id`) và bộ unit test tự động (`pytest`).

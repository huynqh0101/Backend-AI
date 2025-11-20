from flask import Flask, request, jsonify
from flask_cors import CORS
import time

# Import các hàm xử lý từ file GraphRAG/query_Llama_v1.py
from GraphRAG.query_Llama_v1 import fpt_generate_cypher, run_query, llm_generate_answer, KG_SCHEMA

# Khởi tạo Flask app
app = Flask(__name__)
# Cho phép Cross-Origin Resource Sharing (CORS) để NestJS có thể gọi qua
CORS(app)

DEFAULT_PROMPT = """
Bạn là trợ lý Đông y. Dựa trên thông tin sau từ cơ sở dữ liệu Neo4j, hãy trả lời ngắn gọn, dễ hiểu cho câu hỏi của người dùng bằng định dạng Markdown.

Chỉ trả lời, không giải thích cách truy vấn.
"""

def get_lightrag_response(question: str, custom_prompt=None):
    """
    TODO: ĐÂY LÀ NƠI BẠN SẼ TÍCH HỢP LOGIC LightRAG THỰC TẾ
    - Nhận `question` làm đầu vào.
    - Thực hiện các bước: vector hóa, tìm kiếm ngữ cảnh, gọi LLM...
    - Trả về một dictionary có cấu trúc giống như dưới đây.
    """
    print(f"Received question: {question}")
    cypher = fpt_generate_cypher(question, KG_SCHEMA)
    results = run_query(cypher)
    prompt = custom_prompt or DEFAULT_PROMPT
    answer = llm_generate_answer(question, results, prompt) if results else "Không tìm thấy dữ liệu phù hợp."
    
    # Chuyển đổi kết quả sang kiểu JSON serializable
    def serialize_result(item):
        # Nếu là Node hoặc Relationship, chuyển sang dict
        try:
            return dict(item)
        except Exception:
            return str(item)
    
    json_results = [serialize_result(r) for r in results] if results else []

    # Cấu trúc trả về phải nhất quán để NestJS có thể xử lý
    return {
        "answer": answer,
        "sources": json_results  # Có thể tùy chỉnh lại format nguồn nếu muốn
    }

@app.route("/generate", methods=["POST"])
def generate_response():
    # Lấy dữ liệu JSON từ request của NestJS
    data = request.get_json()
    if not data or 'question' not in data:
        return jsonify({"error": "Missing 'question' in request body"}), 400

    user_question = data['question']
    custom_prompt = data.get('prompt')  # Nếu FE gửi kèm prompt

    # Gọi hàm xử lý RAG của bạn
    rag_result = get_lightrag_response(user_question, custom_prompt)

    # Trả về kết quả dưới dạng JSON
    return jsonify(rag_result)

if __name__ == "__main__":
    # Chạy server ở port 5001 để không bị trùng với NestJS
    app.run(host="0.0.0.0", port=5001, debug=True)
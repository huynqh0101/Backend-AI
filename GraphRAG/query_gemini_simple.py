import google.generativeai as genai
from neo4j import GraphDatabase

# --- Config ---
GOOGLE_API_KEY = "AIzaSyA5rb5Gjo3v_oQuL9_euY5fWlbzLncB3oI"
NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "huy1552004"
KG_SCHEMA = """
NODES:
- CÂY_THUỐC {tên_chính, tên_khoa_học, mô_tả, tính_vị_tác_dụng, công_dụng, liều_dùng}
- BÀI_THUỐC {tên_bài_thuốc, liều_lượng_cách_dùng, chú_ý}
- NGUYÊN_LIỆU {tên_nguyên_liệu}
- BỆNH {tên_bệnh, mô_tả}
- TRIỆU_CHỨNG {mô_tả}
- CÔNG_HIỆU {tên_công_hiệu}
RELATIONSHIPS:
- (CÂY_THUỐC)-[:ĐIỀU_TRỊ]->(BỆNH)
- (CÂY_THUỐC)-[:CÒN_GỌI_LÀ]->(TÊN_KHÁC {tên})
- (NGUYÊN_LIỆU)-[:LÀ_DƯỢC_LIỆU_TỪ]->(CÂY_THUỐC)
- (BÀI_THUỐC)-[:CHỨA_NGUYÊN_LIỆU {liều_lượng}]->(NGUYÊN_LIỆU)
- (BÀI_THUỐC)-[:ĐIỀU_TRỊ]->(BỆNH)
- (BÀI_THUỐC)-[:TRỊ_TRIỆU_CHỨNG]->(TRIỆU_CHỨNG)
- (BÀI_THUỐC)-[:CÓ_CÔNG_HIỆU]->(CÔNG_HIỆU)
"""

genai.configure(api_key=GOOGLE_API_KEY)
driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

def gemini_generate_cypher(question, schema):
    prompt = f"""
Bạn là chuyên gia Neo4j Cypher. Dựa trên schema sau, hãy sinh một Cypher query để trả lời câu hỏi.
Schema:
{schema}

YÊU CẦU:
- Luôn dùng toLower() khi so sánh chuỗi để tránh lỗi phân biệt hoa thường.

Câu hỏi: {question}

Chỉ trả về Cypher query, không giải thích.
"""
    model = genai.GenerativeModel(model_name="gemini-2.5-flash")
    response = model.generate_content([prompt])
    cypher = response.text.strip()
    if "```" in cypher:
        cypher = cypher.split("```")[1].replace("cypher", "").strip()
    return cypher

def run_query(cypher, database="dongyi"):
    with driver.session(database=database) as session:
        result = session.run(cypher)
        return [dict(record) for record in result]

def main():
    while True:
        question = input("Nhập câu hỏi (hoặc 'exit' để thoát): ").strip()
        if not question or question.lower() == "exit":
            break
        cypher = gemini_generate_cypher(question, KG_SCHEMA)
        print(f"\nCypher sinh ra:\n{cypher}\n")
        try:
            result = run_query(cypher, database="dongyi")
            print("Kết quả truy vấn Neo4j:")
            print(result)
        except Exception as e:
            print(f"Lỗi truy vấn: {e}")

if __name__ == "__main__":
    main()
from openai import OpenAI
from neo4j import GraphDatabase

BASE_URL = "https://mkp-api.fptcloud.com"
API_KEY = "sk-5u1C3WGNkg54bnDnnFfmmg"
MODEL_NAME = "DeepSeek-R1"

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
driver = GraphDatabase.driver("bolt://localhost:7687", auth=("neo4j", "huy1552004"))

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

def fpt_generate_cypher(question, schema):
    system_prompt = f"""
Bạn là chuyên gia Neo4j Cypher cho cơ sở dữ liệu Y học cổ truyền.
Dựa trên schema dưới đây, hãy sinh một Cypher query CHUẨN để trả lời câu hỏi.

YÊU CẦU BẮT BUỘC:
- LUÔN dùng toLower() khi so sánh chuỗi (cả bên trái và phải).
- LUÔN dùng CONTAINS hoặc = với toLower() để tìm kiếm linh hoạt.
- KHÔNG sinh các hàm hoặc thuộc tính không có trong schema.
- LUÔN có RETURN, LIMIT nếu cần.
- KHÔNG giải thích, chỉ trả về Cypher query.

VÍ DỤ:
Câu hỏi: "Cây actisô chữa bệnh gì?"
Cypher:
MATCH (c:CÂY_THUỐC)-[:ĐIỀU_TRỊ]->(b:BỆNH)
WHERE toLower(c.tên_chính) = toLower('actisô')
RETURN b.tên_bệnh

Câu hỏi: "Thông tin về cây actisô"
Cypher:
MATCH (c:CÂY_THUỐC)
WHERE toLower(c.tên_chính) = toLower('actisô')
RETURN c.tên_chính, c.tên_khoa_học, c.mô_tả, c.tính_vị_tác_dụng, c.công_dụng, c.liều_dùng

Câu hỏi: "Bài thuốc nào chữa đau gan?"
Cypher:
MATCH (bt:BÀI_THUỐC)-[:ĐIỀU_TRỊ]->(b:BỆNH)
WHERE toLower(b.tên_bệnh) CONTAINS toLower('đau gan')
RETURN bt.tên_bài_thuốc

Câu hỏi: "Nguyên liệu của bài thuốc Thanh nhiệt giải độc"
Cypher:
MATCH (bt:BÀI_THUỐC)-[:CHỨA_NGUYÊN_LIỆU]->(nl:NGUYÊN_LIỆU)
WHERE toLower(bt.tên_bài_thuốc) = toLower('Thanh nhiệt giải độc')
RETURN nl.tên_nguyên_liệu

Câu hỏi: "Triệu chứng của bệnh đái tháo đường"
Cypher:
MATCH (b:BỆNH)-[:CÓ_TRIỆU_CHỨNG]->(tc:TRIỆU_CHỨNG)
WHERE toLower(b.tên_bệnh) = toLower('đái tháo đường')
RETURN tc.mô_tả

Câu hỏi: "Công hiệu của bài thuốc Thanh nhiệt giải độc"
Cypher:
MATCH (bt:BÀI_THUỐC)-[:CÓ_CÔNG_HIỆU]->(ch:CÔNG_HIỆU)
WHERE toLower(bt.tên_bài_thuốc) = toLower('Thanh nhiệt giải độc')
RETURN ch.tên_công_hiệu

Câu hỏi: "Danh sách cây thuốc thuộc họ Cúc"
Cypher:
MATCH (c:CÂY_THUỐC)
WHERE toLower(c.họ) = toLower('Cúc - Asteraceae')
RETURN c.tên_chính

Câu hỏi: "Bài thuốc có nguyên liệu là actisô"
Cypher:
MATCH (bt:BÀI_THUỐC)-[:CHỨA_NGUYÊN_LIỆU]->(nl:NGUYÊN_LIỆU)
WHERE toLower(nl.tên_nguyên_liệu) = toLower('actisô')
RETURN bt.tên_bài_thuốc

Câu hỏi: "Bài thuốc chữa sốt cao, sợ gió"
Cypher:
MATCH (bt:BÀI_THUỐC)-[:TRỊ_TRIỆU_CHỨNG]->(tc:TRIỆU_CHỨNG)
WHERE toLower(tc.mô_tả) CONTAINS toLower('sốt cao')
  OR toLower(tc.mô_tả) CONTAINS toLower('sợ gió')
RETURN bt.tên_bài_thuốc

SCHEMA:
{schema}
"""
    user_prompt = f"Câu hỏi: {question}\nChỉ trả về Cypher query, không giải thích."
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=1,
        max_tokens=512,
        top_p=1,
        presence_penalty=0,
        frequency_penalty=0
    )
    cypher = response.choices[0].message.content.strip()
    # Nếu có markdown, lấy phần Cypher
    if "```" in cypher:
        cypher = cypher.split("```")[1].replace("cypher", "").strip()
    # Lọc truy vấn đầu tiên từ MATCH đến RETURN
    lines = cypher.splitlines()
    cypher_block = []
    started = False
    for line in lines:
        line_strip = line.strip()
        if line_strip.startswith("MATCH"):
            started = True
        if started:
            cypher_block.append(line_strip)
            if line_strip.startswith("RETURN"):
                break  # Dừng ngay khi gặp RETURN đầu tiên
    cypher_clean = "\n".join(cypher_block)
    # Chỉ trả về nếu có cả MATCH và RETURN
    if "MATCH" in cypher_clean and "RETURN" in cypher_clean:
        return cypher_clean.strip()
    else:
        print("⚠️ Cypher chưa hoàn chỉnh, không thực thi.")
        return ""

def clean_cypher_entity_name(cypher):
    import re
    # Tìm tên trong toLower('...')
    pattern = r"toLower\('([^']+)'\)"
    def repl(match):
        name = match.group(1)
        for prefix in ["cây ", "bài thuốc ", "lá ", "rễ "]:
            if name.lower().startswith(prefix):
                name = name[len(prefix):]
        return f"toLower('{name}')"
    return re.sub(pattern, repl, cypher)

def preprocess_entity_name(name):
    for prefix in ["cây ", "bài thuốc ", "lá ", "rễ "]:
        if name.lower().startswith(prefix):
            return name[len(prefix):]
    return name

def run_query(cypher, database="dongyi"):
    with driver.session(database=database) as session:
        result = session.run(cypher)
        return [dict(record) for record in result]

def main():
    while True:
        question = input("Nhập câu hỏi (hoặc 'exit' để thoát): ").strip()
        if not question or question.lower() == "exit":
            break
        cypher = fpt_generate_cypher(question, KG_SCHEMA)
        print(f"\nCypher sinh ra:\n{cypher}\n")
        cypher = clean_cypher_entity_name(cypher)
        try:
            result = run_query(cypher, database="dongyi")
            print("Kết quả truy vấn Neo4j:")
            print(result)
        except Exception as e:
            print(f"Lỗi truy vấn: {e}")

if __name__ == "__main__":
    main()
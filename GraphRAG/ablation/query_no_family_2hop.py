import os
import re
from openai import OpenAI
from neo4j import GraphDatabase
from dotenv import load_dotenv

load_dotenv()

BASE_URL = "https://mkp-api.fptcloud.jp"
API_KEY = os.getenv("FPT_API_KEY") or "sk-83FNXHyBMxzX-_4MgdNoyg"
MODEL_NAME = "Llama-3.3-70B-Instruct"

NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USER = os.getenv("NEO4J_USER")
NEO4J_PASS = os.getenv("NEO4J_PASS")
NEO4J_AUTH = (NEO4J_USER, NEO4J_PASS)

client = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=20.0)
driver = GraphDatabase.driver(NEO4J_URI, auth=NEO4J_AUTH)

KG_SCHEMA = """
=== CẤU TRÚC KNOWLEDGE GRAPH - NO FAMILY REL ===

📌 NODES & PROPERTIES:

- CÂY_THUỐC {tên_chính, tên_khoa_học, mô_tả, tính_vị_tác_dụng, công_dụng, liều_dùng, nơi_sống_thu_hái, thành_phần_hóa_học, đơn_thuốc}
- TÊN_KHÁC {tên}
- HỌ_THỰC_VẬT {tên_họ}
- BỘ_PHẬN_DÙNG {tên_bộ_phận}
- BÀI_THUỐC {tên_bài_thuốc, liều_lượng_cách_dùng, chú_ý, ghi_chú, đối_tượng_phù_hợp, lưu_ý, công_dụng_khác}
- NGUYÊN_LIỆU {tên_nguyên_liệu}
- BỆNH {tên_bệnh, mô_tả, mã_bệnh}
- TRIỆU_CHỨNG {mô_tả}
- CÔNG_HIỆU {tên_công_hiệu}
- CÔNG_DỤNG {mô_tả}

📌 RELATIONSHIPS (KHÔNG CÓ "THUỘC_HỌ"):
- (CÂY_THUỐC)-[:CÒN_GỌI_LÀ]->(TÊN_KHÁC)
- (CÂY_THUỐC)-[:SỬ_DỤNG_BỘ_PHẬN]->(BỘ_PHẬN_DÙNG)
- (CÂY_THUỐC)-[:ĐIỀU_TRỊ]->(BỆNH)
- (CÂY_THUỐC)-[:CÓ_CÔNG_DỤNG]->(CÔNG_DỤNG)
- (BÀI_THUỐC)-[:ĐIỀU_TRỊ]->(BỆNH)
- (BÀI_THUỐC)-[:TRỊ_TRIỆU_CHỨNG]->(TRIỆU_CHỨNG)
- (BÀI_THUỐC)-[:CÓ_CÔNG_HIỆU]->(CÔNG_HIỆU)
- (BÀI_THUỐC)-[:CHỨA_NGUYÊN_LIỆU]->(NGUYÊN_LIỆU)
- (BỆNH)-[:CÓ_TRIỆU_CHỨNG]->(TRIỆU_CHỨNG)
- (NGUYÊN_LIỆU)-[:LÀ_DƯỢC_LIỆU_TỪ]->(CÂY_THUỐC)

⛔ KHÔNG CÓ RELATIONSHIP: (CÂY_THUỐC)-[:THUỘC_HỌ]->(HỌ_THỰC_VẬT)
"""

def extract_entity_from_brackets(question):
    """Trích xuất entity từ ngoặc vuông [...]"""
    match = re.search(r'\[(.*?)\]', question)
    return match.group(1) if match else None

def classify_question_type(question):
    """Luôn trả về 2hop cho thực nghiệm này"""
    return '2hop', '2hop'

def fpt_generate_cypher(question, schema=KG_SCHEMA, question_type='2hop', sub_type='2hop'):
    entity = extract_entity_from_brackets(question)
    base_system = f"""
Bạn là chuyên gia Neo4j Cypher cho hệ thống Đông y.

⛔ LƯU Ý QUAN TRỌNG:
- Database này KHÔNG có relationship "THUỘC_HỌ" giữa CÂY_THUỐC và HỌ_THỰC_VẬT.
- KHÔNG được sinh MATCH, RETURN, WHERE liên quan tới (CÂY_THUỐC)-[:THUỘC_HỌ]->(HỌ_THỰC_VẬT).
- Node HỌ_THỰC_VẬT vẫn tồn tại nhưng KHÔNG có quan hệ với CÂY_THUỐC.
- Chỉ truy vấn các node/relationship còn lại như schema dưới đây.

{schema}

⛔ QUY TẮC:
- Chỉ trả về code Cypher trong block ```cypher ... ```
- KHÔNG giải thích, KHÔNG thêm text ngoài code.
- LUÔN dùng toLower() khi so sánh chuỗi.
- KHÔNG sinh relationship không tồn tại trong schema.

📋 BẢNG SO SÁNH - HỌC THUỘC LÒNG:
┌─────────────────────────────┬──────────────────────────────┬─────────────────────────────┐
│ Thông tin                   │ ✅ CÁCH ĐÚNG                  │ ❌ CÁCH SAI                 │
├─────────────────────────────┼──────────────────────────────┼─────────────────────────────┤
│ Bộ phận dùng                │ c-[:SỬ_DỤNG_BỘ_PHẬN]->bp     │ c-[:THUỘC_HỌ]->h           │
│ Công dụng                    │ c-[:CÓ_CÔNG_DỤNG]->cd        │ c-[:THUỘC_HỌ]->h           │
│ Nguyên liệu bài thuốc        │ bt-[:CHỨA_NGUYÊN_LIỆU]->nl   │ bt-[:THUỘC_HỌ]->h          │
└─────────────────────────────┴──────────────────────────────┴─────────────────────────────┘

VÍ DỤ 2-HOP KHÔNG CÓ "THUỘC_HỌ":

Q: "Cây [Gừng] chữa bệnh gì và dùng bộ phận nào?"
```cypher
MATCH (c:CÂY_THUỐC)-[:SỬ_DỤNG_BỘ_PHẬN]->(bp:BỘ_PHẬN_DÙNG)
MATCH (c)-[:ĐIỀU_TRỊ]->(b:BỆNH)
WHERE toLower(c.tên_chính) = toLower('gừng')
RETURN collect(DISTINCT bp.tên_bộ_phận) as bộ_phận, collect(DISTINCT b.tên_bệnh) as bệnh
```

Q: "Bài thuốc [Thanh nhiệt] gồm những nguyên liệu nào và chữa bệnh gì?"
```cypher
MATCH (bt:BÀI_THUỐC)-[:CHỨA_NGUYÊN_LIỆU]->(nl:NGUYÊN_LIỆU)
MATCH (bt)-[:ĐIỀU_TRỊ]->(b:BỆNH)
WHERE toLower(bt.tên_bài_thuốc) = toLower('thanh nhiệt')
RETURN collect(DISTINCT nl.tên_nguyên_liệu) as nguyên_liệu, collect(DISTINCT b.tên_bệnh) as bệnh
```

Q: "Nguyên liệu [Cam thảo] là dược liệu từ cây nào và cây đó chữa bệnh gì?"
```cypher
MATCH (nl:NGUYÊN_LIỆU)-[:LÀ_DƯỢC_LIỆU_TỪ]->(c:CÂY_THUỐC)
MATCH (c)-[:ĐIỀU_TRỊ]->(b:BỆNH)
WHERE toLower(nl.tên_nguyên_liệu) = toLower('cam thảo')
RETURN c.tên_chính as cây_thuốc, collect(DISTINCT b.tên_bệnh) as bệnh
```

Q: "Bệnh [Cảm lạnh] có triệu chứng gì và dùng cây nào?"
```cypher
MATCH (b:BỆNH)-[:CÓ_TRIỆU_CHỨNG]->(tc:TRIỆU_CHỨNG)
MATCH (b)<-[:ĐIỀU_TRỊ]-(c:CÂY_THUỐC)
WHERE toLower(b.tên_bệnh) = toLower('cảm lạnh')
RETURN collect(DISTINCT tc.mô_tả) as triệu_chứng, collect(DISTINCT c.tên_chính) as cây_thuốc
```
"""
    system_prompt = base_system
    user_prompt = f"Câu hỏi: {question}"
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.1,
            max_tokens=512
        )
        raw_content = response.choices[0].message.content.strip()
        match = re.search(r"```(?:cypher)?(.*?)```", raw_content, re.DOTALL)
        if match:
            cypher_query = match.group(1).strip()
        else:
            cypher_query = raw_content
        if ";" in cypher_query:
            cypher_query = cypher_query.split(";")[0]
        return cypher_query
    except Exception as e:
        print(f"Lỗi gọi API: {e}")
        return ""

from neo4j.graph import Node, Relationship
def serialize_value(val):
    if isinstance(val, Node) or isinstance(val, Relationship):
        return dict(val)
    if isinstance(val, list):
        return [serialize_value(v) for v in val]
    return val

def run_query(cypher, database="dongynofamily"):
    if not cypher: return []
    try:
        with driver.session(database=database) as session:
            result = session.run(cypher)
            records = []
            for record in result:
                record_dict = {}
                for k, v in dict(record).items():
                    record_dict[k] = serialize_value(v)
                records.append(record_dict)
            return records
    except Exception:
        return []

# Cho phép import KG_SCHEMA cho file khác
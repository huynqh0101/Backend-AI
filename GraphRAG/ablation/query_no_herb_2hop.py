import os
import re
from openai import OpenAI
from neo4j import GraphDatabase
from dotenv import load_dotenv

load_dotenv()

BASE_URL = "https://mkp-api.fptcloud.jp"
API_KEY = "sk-wWvOPiZuiG3tH-aLYlh-8g"
MODEL_NAME = "Llama-3.3-70B-Instruct"

NEO4J_URI = os.getenv("NEO4J_URI") or "neo4j://localhost:7687"
NEO4J_USER = os.getenv("NEO4J_USER") or "neo4j"
NEO4J_PASS = os.getenv("NEO4J_PASS") or "huy1552004"
NEO4J_AUTH = (NEO4J_USER, NEO4J_PASS)

client = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=20.0)
driver = GraphDatabase.driver(NEO4J_URI, auth=NEO4J_AUTH)

KG_SCHEMA = """
=== CẤU TRÚC KNOWLEDGE GRAPH - NO HERB NODE ===

📌 NODES & PROPERTIES:

1. TÊN_KHÁC:
   Properties: tên

2. HỌ_THỰC_VẬT:
   Properties: tên_họ

3. BỘ_PHẬN_DÙNG:
   Properties: tên_bộ_phận

4. BỆNH:
   Properties: tên_bệnh, mô_tả, mã_bệnh

5. TRIỆU_CHỨNG:
   Properties: mô_tả

6. BÀI_THUỐC:
   Properties: tên_bài_thuốc, liều_lượng_cách_dùng, chú_ý, ghi_chú,
               đối_tượng_phù_hợp, lưu_ý, công_dụng_khác

7. NGUYÊN_LIỆU:
   Properties: tên_nguyên_liệu

8. CÔNG_HIỆU:
   Properties: tên_công_hiệu

9. CÔNG_DỤNG:
    Properties: mô_tả

📌 RELATIONSHIPS:
(BÀI_THUỐC)-[:ĐIỀU_TRỊ]->(BỆNH)
(BÀI_THUỐC)-[:TRỊ_TRIỆU_CHỨNG]->(TRIỆU_CHỨNG)
(BÀI_THUỐC)-[:CÓ_CÔNG_HIỆU]->(CÔNG_HIỆU)
(BÀI_THUỐC)-[:CHỨA_NGUYÊN_LIỆU]->(NGUYÊN_LIỆU)
(BỆNH)-[:CÓ_TRIỆU_CHỨNG]->(TRIỆU_CHỨNG)
"""

def extract_entity_from_brackets(question):
    match = re.search(r'\[(.*?)\]', question)
    return match.group(1) if match else None

def classify_question_type(question):
    q = question.lower()
    # Chỉ cho phép các 2-hop liên quan tới BÀI_THUỐC, NGUYÊN_LIỆU, BỆNH, TRIỆU_CHỨNG, CÔNG_HIỆU
    hop2_patterns = [
        (r'(bài thuốc).+(nguyên liệu).+(bệnh|chữa)', '2hop_remedy_ingredient_disease'),
        (r'(bệnh).+(triệu chứng).+(bài thuốc)', '2hop_disease_symptom_remedy'),
        (r'(bài thuốc).+(công hiệu).+(bài.*khác|bài nào)', '2hop_remedy_effect_remedy'),
        (r'(bài thuốc).+(nguyên liệu).+(công hiệu)', '2hop_remedy_ingredient_effect'),
        (r'(bệnh).+(bài thuốc).+(nguyên liệu)', '2hop_disease_remedy_ingredient'),
    ]
    for pattern, qtype in hop2_patterns:
        if re.search(pattern, q):
            return '2hop', qtype
    # mixed
    mixed_patterns = [
        (r'(bài thuốc\s+\[.*?\]).+(nguyên liệu|gồm).+(chữa)', 'mixed_remedy_ingredients_disease'),
        (r'(bài thuốc\s+\[.*?\]).+(nguyên liệu|gồm).+(cách dùng|liều)', 'mixed_remedy_ingredients_usage'),
    ]
    for pattern, qtype in mixed_patterns:
        if re.search(pattern, q):
            return 'mixed', qtype
    return '1hop', 'simple'

def fpt_generate_cypher(question, schema=KG_SCHEMA, question_type='1hop', sub_type='simple'):
    entity = extract_entity_from_brackets(question)
    # System prompt KHÔNG cho phép sinh node/relationship liên quan CÂY_THUỐC
    base_system = f"""
Bạn là chuyên gia Neo4j Cypher cho hệ thống Đông y.

⛔ LƯU Ý: Database này KHÔNG có node CÂY_THUỐC và KHÔNG có bất kỳ relationship nào tới node CÂY_THUỐC.
- KHÔNG được sinh MATCH, RETURN, WHERE liên quan tới CÂY_THUỐC.
- Chỉ truy vấn các node: BÀI_THUỐC, NGUYÊN_LIỆU, HỌ_THỰC_VẬT, BỆNH, TRIỆU_CHỨNG, CÔNG_HIỆU, CÔNG_DỤNG, TÊN_KHÁC, BỘ_PHẬN_DÙNG.
- KHÔNG sinh các property: tên_chính, tên_khoa_học, thành_phần_hoá_học, tính_vị_tác_dụng, liều_dùng, đơn_thuốc, nơi_sống_thu_hái.

{schema}

Chỉ trả về code Cypher trong block ```cypher ... ```
KHÔNG giải thích, KHÔNG thêm text ngoài code.
"""
    # Ví dụ 2-hop
    examples = """
VÍ DỤ 2-HOP:

Q: "Bài thuốc [Thanh nhiệt] gồm những nguyên liệu gì và chữa bệnh gì?"
```cypher
MATCH (bt:BÀI_THUỐC)-[:CHỨA_NGUYÊN_LIỆU]->(nl:NGUYÊN_LIỆU)
MATCH (bt)-[:ĐIỀU_TRỊ]->(b:BỆNH)
WHERE toLower(bt.tên_bài_thuốc) = toLower('thanh nhiệt')
RETURN collect(DISTINCT nl.tên_nguyên_liệu) as nguyên_liệu,
       collect(DISTINCT b.tên_bệnh) as bệnh
```

Q: "Bệnh [Cảm lạnh] có triệu chứng gì và bài thuốc nào trị?"
```cypher
MATCH (b:BỆNH)-[:CÓ_TRIỆU_CHỨNG]->(tc:TRIỆU_CHỨNG)
MATCH (bt:BÀI_THUỐC)-[:ĐIỀU_TRỊ]->(b)
WHERE toLower(b.tên_bệnh) = toLower('cảm lạnh')
RETURN collect(DISTINCT tc.mô_tả) as triệu_chứng,
       collect(DISTINCT bt.tên_bài_thuốc) as bài_thuốc
```

Q: "Bài thuốc nào có công hiệu bổ huyết và trị bệnh thiếu máu?"
```cypher
MATCH (bt:BÀI_THUỐC)-[:CÓ_CÔNG_HIỆU]->(ch:CÔNG_HIỆU)
MATCH (bt)-[:ĐIỀU_TRỊ]->(b:BỆNH)
WHERE toLower(ch.tên_công_hiệu) = toLower('bổ huyết')
  AND toLower(b.tên_bệnh) = toLower('thiếu máu')
RETURN collect(DISTINCT bt.tên_bài_thuốc) as bài_thuốc
```

Q: "Bài thuốc nào chứa nguyên liệu [Cam thảo] và có công hiệu giải độc?"
```cypher
MATCH (bt:BÀI_THUỐC)-[:CHỨA_NGUYÊN_LIỆU]->(nl:NGUYÊN_LIỆU)
MATCH (bt)-[:CÓ_CÔNG_HIỆU]->(ch:CÔNG_HIỆU)
WHERE toLower(nl.tên_nguyên_liệu) = toLower('cam thảo')
  AND toLower(ch.tên_công_hiệu) = toLower('giải độc')
RETURN collect(DISTINCT bt.tên_bài_thuốc) as bài_thuốc
```
"""
    system_prompt = base_system + examples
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

# Serialize Neo4j Node/Relationship to dict for JSON
from neo4j.graph import Node, Relationship
def serialize_value(val):
    if isinstance(val, Node) or isinstance(val, Relationship):
        return dict(val)
    if isinstance(val, list):
        return [serialize_value(v) for v in val]
    return val

def run_query(cypher, database="dongynotree"):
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
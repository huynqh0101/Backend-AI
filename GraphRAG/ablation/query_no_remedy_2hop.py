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
=== CẤU TRÚC KNOWLEDGE GRAPH - NO REMEDY NODE ===

📌 NODES & PROPERTIES:

1. CÂY_THUỐC:
   Properties: tên_chính, tên_khoa_học, mô_tả, tính_vị_tác_dụng,
               công_dụng, liều_dùng, nơi_sống_thu_hái,
               thành_phần_hóa_học, đơn_thuốc

2. TÊN_KHÁC:
   Properties: tên

3. HỌ_THỰC_VẬT:
   Properties: tên_họ

4. BỘ_PHẬN_DÙNG:
   Properties: tên_bộ_phận

5. BỆNH:
   Properties: tên_bệnh, mô_tả, mã_bệnh

6. TRIỆU_CHỨNG:
   Properties: mô_tả

7. NGUYÊN_LIỆU:
   Properties: tên_nguyên_liệu

8. CÔNG_HIỆU:
   Properties: tên_công_hiệu

9. CÔNG_DỤNG:
    Properties: mô_tả

📌 RELATIONSHIPS:
(CÂY_THUỐC)-[:CÒN_GỌI_LÀ]->(TÊN_KHÁC)
(CÂY_THUỐC)-[:THUỘC_HỌ]->(HỌ_THỰC_VẬT)
(CÂY_THUỐC)-[:SỬ_DỤNG_BỘ_PHẬN]->(BỘ_PHẬN_DÙNG)
(CÂY_THUỐC)-[:ĐIỀU_TRỊ]->(BỆNH)
(CÂY_THUỐC)-[:CÓ_CÔNG_DỤNG]->(CÔNG_DỤNG)
(BỆNH)-[:CÓ_TRIỆU_CHỨNG]->(TRIỆU_CHỨNG)
(NGUYÊN_LIỆU)-[:LÀ_DƯỢC_LIỆU_TỪ]->(CÂY_THUỐC)
"""

def extract_entity_from_brackets(question):
    match = re.search(r'\[(.*?)\]', question)
    return match.group(1) if match else None

def classify_question_type(question):
    q = question.lower()
    # 2-hop: chỉ cho phép các hop liên quan tới CÂY_THUỐC, NGUYÊN_LIỆU, BỆNH, TRIỆU_CHỨNG, CÔNG_HIỆU
    hop2_patterns = [
        (r'(cây thuốc).+(bệnh).+(triệu chứng)', '2hop_herb_disease_symptom'),
        (r'(bệnh).+(triệu chứng).+(cây thuốc)', '2hop_disease_symptom_herb'),
        (r'(cây thuốc).+(công dụng|công hiệu).+(bệnh)', '2hop_herb_effect_disease'),
        (r'(nguyên liệu).+(là dược liệu từ).+(cây thuốc)', '2hop_ingredient_herb'),
    ]
    for pattern, qtype in hop2_patterns:
        if re.search(pattern, q):
            return '2hop', qtype
    # mixed
    mixed_patterns = [
        (r'(cây thuốc\s+\[.*?\]).+(tên khoa học|công dụng|liều dùng|tính vị|thành phần hóa học).+(bệnh|triệu chứng)', 'mixed_herb_info_disease'),
    ]
    for pattern, qtype in mixed_patterns:
        if re.search(pattern, q):
            return 'mixed', qtype
    return '1hop', 'simple'

def fpt_generate_cypher(question, schema=KG_SCHEMA, question_type='1hop', sub_type='simple'):
    entity = extract_entity_from_brackets(question)
    # System prompt KHÔNG cho phép sinh node/relationship liên quan BÀI_THUỐC
    base_system = f"""
Bạn là chuyên gia Neo4j Cypher cho hệ thống Đông y.

⛔ LƯU Ý: Database này KHÔNG có node BÀI_THUỐC và KHÔNG có bất kỳ relationship nào tới node BÀI_THUỐC.
- KHÔNG được sinh MATCH, RETURN, WHERE liên quan tới BÀI_THUỐC.
- Chỉ truy vấn các node: CÂY_THUỐC, NGUYÊN_LIỆU, HỌ_THỰC_VẬT, BỆNH, TRIỆU_CHỨNG, CÔNG_HIỆU, CÔNG_DỤNG, TÊN_KHÁC, BỘ_PHẬN_DÙNG.
- KHÔNG sinh các property: tên_bài_thuốc, liều_lượng_cách_dùng, chú_ý, ghi_chú, đối_tượng_phù_hợp, lưu_ý, công_dụng_khác.

{schema}

Chỉ trả về code Cypher trong block ```cypher ... ```
KHÔNG giải thích, KHÔNG thêm text ngoài code.
"""
    # Ví dụ
    examples = """
VÍ DỤ:

Q: "Cây [Gừng] có công dụng gì và chữa bệnh gì?"
```cypher
MATCH (c:CÂY_THUỐC)-[:ĐIỀU_TRỊ]->(b:BỆNH)
WHERE toLower(c.tên_chính) = toLower('gừng')
RETURN c.công_dụng as công_dụng,
       collect(DISTINCT b.tên_bệnh) as bệnh
```

Q: "Cây [Gừng] thuộc họ gì?"
```cypher
MATCH (c:CÂY_THUỐC)-[:THUỘC_HỌ]->(h:HỌ_THỰC_VẬT)
WHERE toLower(c.tên_chính) = toLower('gừng')
RETURN h.tên_họ as họ
```

Q: "Nguyên liệu [Cam thảo] là dược liệu từ cây nào?"
```cypher
MATCH (nl:NGUYÊN_LIỆU)-[:LÀ_DƯỢC_LIỆU_TỪ]->(c:CÂY_THUỐC)
WHERE toLower(nl.tên_nguyên_liệu) = toLower('cam thảo')
RETURN c.tên_chính as cây_thuốc
```

Q: "Bệnh [Cảm lạnh] có triệu chứng gì?"
```cypher
MATCH (b:BỆNH)-[:CÓ_TRIỆU_CHỨNG]->(tc:TRIỆU_CHỨNG)
WHERE toLower(b.tên_bệnh) = toLower('cảm lạnh')
RETURN collect(DISTINCT tc.mô_tả) as triệu_chứng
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

def run_query(cypher, database="dongyinoremedy"):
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
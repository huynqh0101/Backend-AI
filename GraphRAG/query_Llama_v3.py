import os
import re
import json
import time
from openai import OpenAI
from neo4j import GraphDatabase
from dotenv import load_dotenv

load_dotenv()

BASE_URL = "https://mkp-api.fptcloud.jp"
API_KEY = "sk-83FNXHyBMxzX-_4MgdNoyg"
MODEL_NAME = "Llama-3.3-70B-Instruct"

NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USER = os.getenv("NEO4J_USER")
NEO4J_PASS = os.getenv("NEO4J_PASS")
NEO4J_AUTH = (NEO4J_USER, NEO4J_PASS)

# Khởi tạo Client
client = OpenAI(
    api_key=API_KEY, 
    base_url=BASE_URL,
    timeout=10.0 
)
driver = GraphDatabase.driver(NEO4J_URI, auth=NEO4J_AUTH)

KG_SCHEMA = """
=== CẤU TRÚC KNOWLEDGE GRAPH - DONGYI ===

📌 NODES & PROPERTIES (ĐẦY ĐỦ):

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

7. BÀI_THUỐC:
   Properties: tên_bài_thuốc, liều_lượng_cách_dùng, chú_ý, ghi_chú,
               đối_tượng_phù_hợp, lưu_ý, công_dụng_khác
   ⚠️ KHÔNG CÓ property "nguyên_liệu" - phải dùng relationship!

8. NGUYÊN_LIỆU:
   Properties: tên_nguyên_liệu

9. CÔNG_HIỆU:
   Properties: tên_công_hiệu

10. CÔNG_DỤNG:
    Properties: mô_tả  ⚠️ KHÔNG PHẢI "tên_công_dụng"!

📌 RELATIONSHIPS (ĐẦY ĐỦ):
(CÂY_THUỐC)-[:CÒN_GỌI_LÀ]->(TÊN_KHÁC)
(CÂY_THUỐC)-[:THUỘC_HỌ]->(HỌ_THỰC_VẬT)
(CÂY_THUỐC)-[:SỬ_DỤNG_BỘ_PHẬN]->(BỘ_PHẬN_DÙNG)
(CÂY_THUỐC)-[:ĐIỀU_TRỊ]->(BỆNH)
(CÂY_THUỐC)-[:CÓ_CÔNG_DỤNG]->(CÔNG_DỤNG)
(BÀI_THUỐC)-[:ĐIỀU_TRỊ]->(BỆNH)
(BÀI_THUỐC)-[:TRỊ_TRIỆU_CHỨNG]->(TRIỆU_CHỨNG)
(BÀI_THUỐC)-[:CÓ_CÔNG_HIỆU]->(CÔNG_HIỆU)
(BÀI_THUỐC)-[:CHỨA_NGUYÊN_LIỆU]->(NGUYÊN_LIỆU)  ⚠️ Dùng nl.tên_nguyên_liệu
(BỆNH)-[:CÓ_TRIỆU_CHỨNG]->(TRIỆU_CHỨNG)
(NGUYÊN_LIỆU)-[:LÀ_DƯỢC_LIỆU_TỪ]->(CÂY_THUỐC)

⛔ PROPERTIES TUYỆT ĐỐI KHÔNG TỒN TẠI:
BÀI_THUỐC.nguyên_liệu        ❌ Dùng -[:CHỨA_NGUYÊN_LIỆU]->(nl)
CÔNG_DỤNG.tên_công_dụng      ❌ Dùng cd.mô_tả
TRIỆU_CHỨNG.tên              ❌ Dùng t.mô_tả
CÔNG_HIỆU.mô_tả              ❌ Dùng ch.tên_công_hiệu

⛔ RELATIONSHIPS TUYỆT ĐỐI KHÔNG TỒN TẠI:
-[:THÀNH_PHẦN_HÓA_HỌC]->     ❌ Dùng c.thành_phần_hóa_học (property)
-[:TÊN_KHOA_HỌC]->           ❌ Dùng c.tên_khoa_học (property)
-[:CÔNG_DỤNG]->              ❌ Dùng c.công_dụng (property) hoặc -[:CÓ_CÔNG_DỤNG]->
-[:LIỀU_DÙNG]->              ❌ Dùng c.liều_dùng (property)
-[:TÍNH_VỊ]->                ❌ Dùng c.tính_vị_tác_dụng (property)
-[:MÔ_TẢ]->                  ❌ Dùng c.mô_tả (property)
-[:NGUYÊN_LIỆU]->            ❌ Dùng -[:CHỨA_NGUYÊN_LIỆU]->

📋 BẢNG SO SÁNH - HỌC THUỘC LÒNG:
┌─────────────────────────────┬──────────────────────────────────┬─────────────────────────┐
│ Thông tin                   │ ✅ CÁCH ĐÚNG                      │ ❌ CÁCH SAI             │
├─────────────────────────────┼──────────────────────────────────┼─────────────────────────┤
│ Thành phần hóa học          │ c.thành_phần_hóa_học             │ -[:THÀNH_PHẦN_HÓA_HỌC]->│
│ Tên khoa học                │ c.tên_khoa_học                   │ -[:TÊN_KHOA_HỌC]->      │
│ Tính vị                     │ c.tính_vị_tác_dụng               │ -[:TÍNH_VỊ]->           │
│ Công dụng (property)        │ c.công_dụng                      │ -[:CÔNG_DỤNG]->         │
│ Công dụng (node)            │ cd.mô_tả                         │ cd.tên_công_dụng ❌     │
│ Liều dùng (cây thuốc)       │ c.liều_dùng                      │ -[:LIỀU_DÙNG]->         │
│ Liều dùng (bài thuốc)       │ bt.liều_lượng_cách_dùng          │ bt.liều_dùng ❌         │
│ Nguyên liệu (bài thuốc)     │ -[:CHỨA_NGUYÊN_LIỆU]->(nl)       │ bt.nguyên_liệu ❌       │
│ Mô tả bệnh                  │ b.mô_tả                          │ -[:MÔ_TẢ]->             │
│ Mô tả triệu chứng           │ t.mô_tả                          │ t.tên ❌                │
│ Công hiệu                   │ ch.tên_công_hiệu                 │ ch.mô_tả ❌             │
└─────────────────────────────┴──────────────────────────────────┴─────────────────────────┘

📌 VÍ DỤ ĐÚNG VÀ SAI:

✅ ĐÚNG:
```cypher
// Lấy nguyên liệu của bài thuốc
MATCH (bt:BÀI_THUỐC)-[:CHỨA_NGUYÊN_LIỆU]->(nl:NGUYÊN_LIỆU)
WHERE toLower(bt.tên_bài_thuốc) = toLower('thanh nhiệt')
RETURN collect(DISTINCT nl.tên_nguyên_liệu) as nguyên_liệu

// Lấy cả liều dùng và nguyên liệu
MATCH (bt:BÀI_THUỐC)-[:CHỨA_NGUYÊN_LIỆU]->(nl:NGUYÊN_LIỆU)
WHERE toLower(bt.tên_bài_thuốc) = toLower('thanh nhiệt')
RETURN bt.liều_lượng_cách_dùng as liều_dùng,
       collect(DISTINCT nl.tên_nguyên_liệu) as nguyên_liệu

// Lấy công dụng từ property
MATCH (c:CÂY_THUỐC)
RETURN c.công_dụng

// Lấy công dụng từ node CÔNG_DỤNG
MATCH (c:CÂY_THUỐC)-[:CÓ_CÔNG_DỤNG]->(cd:CÔNG_DỤNG)
RETURN collect(DISTINCT cd.mô_tả)[0..5]
```

❌ SAI:
```cypher
// SAI - Property không tồn tại
RETURN bt.nguyên_liệu          ← Dùng -[:CHỨA_NGUYÊN_LIỆU]->(nl)
RETURN bt.liều_dùng            ← Dùng bt.liều_lượng_cách_dùng
RETURN cd.tên_công_dụng        ← Dùng cd.mô_tả
RETURN ch.mô_tả                ← Dùng ch.tên_công_hiệu
RETURN t.tên                   ← Dùng t.mô_tả

// SAI - Relationship không tồn tại
MATCH (bt)-[:NGUYÊN_LIỆU]->(nl)        ← Dùng -[:CHỨA_NGUYÊN_LIỆU]->
MATCH (c)-[:THÀNH_PHẦN_HÓA_HỌC]->(tp)  ← Dùng c.thành_phần_hóa_học
```

⚠️ QUY TẮC VÀNG:
1. BÀI_THUỐC KHÔNG CÓ property "nguyên_liệu" → Dùng -[:CHỨA_NGUYÊN_LIỆU]->
2. BÀI_THUỐC.liều_lượng_cách_dùng (KHÔNG PHẢI bt.liều_dùng)
3. TRIỆU_CHỨNG.mô_tả (KHÔNG PHẢI .tên)
4. CÔNG_DỤNG.mô_tả (KHÔNG PHẢI .tên_công_dụng)
5. CÔNG_HIỆU.tên_công_hiệu (KHÔNG PHẢI .mô_tả)
6. NGUYÊN_LIỆU.tên_nguyên_liệu (lấy từ relationship)
7. Hỏi về tên khoa học thì chỉ có thể là hỏi về CÂY_THUỐC
"""

def extract_entity_from_brackets(question):
    """Trích xuất entity từ ngoặc vuông [...]"""
    match = re.search(r'\[(.*?)\]', question)
    return match.group(1) if match else None


def classify_question_type(question):
    """
    Phân loại câu hỏi: 1-hop, 2-hop, hay mixed
    Dựa theo cấu trúc trong create_dongyi_all_questions.py
    """
    question_lower = question.lower()
    
    # ===== 2-HOP PATTERNS (8 LOẠI) =====
    hop2_patterns = [
        # 1. TRIỆU_CHỨNG → BỆNH → CÂY/BÀI (symptom_disease_herb/remedy)
        (r'(là triệu chứng của bệnh|triệu chứng của bệnh nào).+(cây|bài thuốc|chữa)', '2hop_symptom_disease_treatment'),
        
        # 2. BỆNH → TRIỆU_CHỨNG → CÂY/BÀI (disease_symptom_herb/remedy)
        (r'(bệnh\s+\[.*?\]|^[^\[]*bệnh).+(có triệu chứng|biểu hiện).+(cây|bài thuốc)', '2hop_disease_symptom_treatment'),
        
        # 3. BỆNH → BÀI_THUỐC → NGUYÊN_LIỆU (disease_remedy_ingredients)
        (r'(chữa|điều trị).+(bài thuốc).+(nguyên liệu|thành phần|gồm)', '2hop_disease_remedy_ingredients'),
        
        # 4. CÂY → HỌ → CÂY_KHÁC (herb_family_herb)
        (r'(cây|thuốc).+(thuộc họ).+(cây.*khác|còn.*cùng họ)', '2hop_herb_family_herb'),
        
        # 5. BÀI_THUỐC → NGUYÊN_LIỆU → CÂY (remedy_ingredient_herb)
        (r'(bài thuốc).+(nguyên liệu).+(lấy từ|từ cây)', '2hop_remedy_ingredient_herb'),
        
        # 6. BỆNH → TRIỆU_CHỨNG → BÀI_THUỐC (disease_symptom_remedy)
        (r'(bệnh\s+\[.*?\]).+(triệu chứng).+(bài thuốc)', '2hop_disease_symptom_remedy'),
        
        # 7. BÀI_THUỐC → CÔNG_HIỆU → BÀI_KHÁC (remedy_effect_remedy)
        (r'(bài thuốc).+(công hiệu).+(bài.*khác|bài nào)', '2hop_remedy_effect_remedy'),
    ]
    
    for pattern, qtype in hop2_patterns:
        if re.search(pattern, question_lower):
            return '2hop', qtype
    
    # ===== MIXED PATTERNS (8 LOẠI) =====
    mixed_patterns = [
        # CÂY_THUỐC (5 loại)
        (r'(tên khoa học).+(chữa|điều trị)', 'mixed_herb_scientific_disease'),
        (r'(công dụng).+(liều|cách dùng)', 'mixed_herb_usage_dosage'),
        (r'(tính vị).+(chữa|điều trị)', 'mixed_herb_properties_disease'),
        (r'(thành phần|hóa học).+(công dụng)', 'mixed_herb_chemical_usage'),
        (r'(tên khoa học).+(tính vị)', 'mixed_herb_scientific_properties'),
        
        # BÀI_THUỐC (2 loại)
        (r'(bài thuốc\s+\[.*?\]).+(nguyên liệu|gồm).+(chữa)', 'mixed_remedy_ingredients_disease'),
        (r'(bài thuốc\s+\[.*?\]).+(nguyên liệu|gồm).+(cách dùng|liều)', 'mixed_remedy_ingredients_usage'),
        
        # BỆNH (1 loại) - chỉ khi có [BỆNH] cụ thể
        (r'bệnh\s+\[.*?\].+(triệu chứng).+(cây thuốc)', 'mixed_disease_symptoms_herbs'),
    ]
    
    for pattern, qtype in mixed_patterns:
        if re.search(pattern, question_lower):
            return 'mixed', qtype
    
    # ===== DEFAULT: 1-HOP =====
    return '1hop', 'simple'


def fpt_generate_cypher(question, schema, question_type='1hop', sub_type='simple'):
    """
    Sinh câu lệnh Cypher - TỐI ƯU HÓA theo benchmark
    """
    
    entity = extract_entity_from_brackets(question)
    
    base_system = f"""
Bạn là chuyên gia Neo4j Cypher cho hệ thống Đông y.

🚨 CẢNH BÁO: VI PHẠM CÁC QUY TẮC SAU = LỖI NGHIÊM TRỌNG

⛔ QUY TẮC 1: CHỈ TRẢ VỀ CODE CYPHER
- Chỉ trả về code Cypher trong block ```cypher ... ```
- KHÔNG giải thích, KHÔNG comment
- KHÔNG thêm text ngoài code

⛔ QUY TẮC 2: SO SÁNH CHUỖI
- LUÔN LUÔN dùng toLower() cho mọi so sánh chuỗi
- VD: WHERE toLower(c.tên_chính) = toLower('gừng')

⛔ QUY TẮC 3: HƯỚNG MŨI TÊN
- (a)<-[:REL]-(b)  ✅ OK (incoming)
- (a)-[:REL]->(b)  ✅ OK (outgoing)  
- (a)-[:REL]<-(b)  ❌ SAI TUYỆT ĐỐI

⛔ QUY TẮC 4: GIỚI HẠN KẾT QUẢ
- Dùng collect(DISTINCT ...)[0..N] để giới hạn
- VD: collect(DISTINCT b.tên_bệnh)[0..5]

🔥 QUY TẮC 5: RELATIONSHIP KHÔNG TỒN TẠI - TUYỆT ĐỐI CẤM
DANH SÁCH CÁC RELATIONSHIP **KHÔNG TỒN TẠI** TRONG HỆ THỐNG:

❌ -[:THÀNH_PHẦN_HÓA_HỌC]->     CẤM! Dùng c.thành_phần_hóa_học (property)
❌ -[:TÊN_KHOA_HỌC]->           CẤM! Dùng c.tên_khoa_học (property)
❌ -[:CÔNG_DỤNG]->              CẤM! Dùng c.công_dụng (property) hoặc -[:CÓ_CÔNG_DỤNG]->(cd:CÔNG_DỤNG)
❌ -[:LIỀU_DÙNG]->              CẤM! Dùng c.liều_dùng (property)
❌ -[:TÍNH_VỊ]->                CẤM! Dùng c.tính_vị_tác_dụng (property)
❌ -[:MÔ_TẢ]->                  CẤM! Dùng c.mô_tả (property)
❌ -[:NGUYÊN_LIỆU]->            CẤM! Dùng -[:CHỨA_NGUYÊN_LIỆU]->(nl:NGUYÊN_LIỆU)

NẾU CÂU HỎI HỎI VỀ CÁC THÔNG TIN TRÊN → TUYỆT ĐỐI DÙNG PROPERTY, KHÔNG DÙNG RELATIONSHIP!

🔥 QUY TẮC 6: PROPERTY KHÔNG TỒN TẠI - TUYỆT ĐỐI CẤM

❌ bt.nguyên_liệu          CẤM! Dùng -[:CHỨA_NGUYÊN_LIỆU]->(nl:NGUYÊN_LIỆU)
❌ bt.liều_dùng            CẤM! Dùng bt.liều_lượng_cách_dùng
❌ cd.tên_công_dụng       
❌ ch.mô_tả                CẤM! Dùng ch.tên_công_hiệu
❌ t.tên                   CẤM! Dùng t.mô_tả (TRIỆU_CHỨNG)

📋 BẢNG TRA CỨU NHANH - HỌC THUỘC LÒNG:
┌─────────────────────────────┬─────────────────────────┬──────────────────────────┐
│ Câu hỏi về                 
├─────────────────────────────┼─────────────────────────┼──────────────────────────┤
│ Thành phần hóa học          │ c.thành_phần_hóa_học    │ -[:THÀNH_PHẦN_HÓA_HỌC]-> │
│ Tên khoa học                │ c.tên_khoa_học          │ -[:TÊN_KHOA_HỌC]->       │
│ Tính vị                     │ c.tính_vị_tác_dụng      │ -[:TÍNH_VỊ]->            │
│ Công dụng (property)        │ c.công_dụng             │ -[:CÔNG_DỤNG]->          │
│ Công dụng (node)            │ cd.mô_tả                │ cd.tên_công_dụng         │
│ Liều dùng (cây)             │ c.liều_dùng             │ -[:LIỀU_DÙNG]->          │
│ Liều dùng (bài thuốc)       │ bt.liều_lượng_cách_dùng │ bt.liều_dùng             │
│ Nguyên liệu (bài thuốc)     │ -[:CHỨA_NGUYÊN_LIỆU]->  │ bt.nguyên_liệu           │
│ Mô tả bệnh                  │ b.mô_tả                 │ -[:MÔ_TẢ]->              │
│ Triệu chứng                 │ t.mô_tả                 │ t.tên                    │
│ Công hiệu                   │ ch.tên_công_hiệu        │ ch.mô_tả                 │
└─────────────────────────────┴─────────────────────────┴──────────────────────────┘

{schema}
"""

    if question_type == 'mixed':
        examples = """
VÍ DỤ MIXED - HỌC THEO CÁC MẪU NÀY:

1️⃣ Thành phần hóa học + Bệnh:
Q: "[Gà đen] có thành phần hóa học gì và chữa bệnh nào?"
✅ ĐÚNG:
```cypher
MATCH (c:CÂY_THUỐC)-[:ĐIỀU_TRỊ]->(b:BỆNH)
WHERE toLower(c.tên_chính) = toLower('gà đen')
RETURN c.thành_phần_hóa_học as thành_phần_hóa_học,
       collect(DISTINCT b.tên_bệnh)[0..5] as bệnh
```
⚠️ c.thành_phần_hóa_học là PROPERTY, KHÔNG DÙNG relationship!

❌ SAI - CẤM LÀM NHƯ NÀY:
```cypher
MATCH (c:CÂY_THUỐC)-[:THÀNH_PHẦN_HÓA_HỌC]->(tp)  ← RELATIONSHIP KHÔNG TỒN TẠI!
```

2️⃣ Công dụng (property) + Liều dùng:
Q: "[Cam thảo] có công dụng gì và liều dùng thế nào?"
✅ CÁCH 1 - Dùng PROPERTY:
```cypher
MATCH (c:CÂY_THUỐC)
WHERE toLower(c.tên_chính) = toLower('cam thảo')
RETURN c.công_dụng as công_dụng, 
       c.liều_dùng as liều_dùng
```

✅ CÁCH 2 - Dùng NODE CÔNG_DỤNG:
```cypher
MATCH (c:CÂY_THUỐC)-[:CÓ_CÔNG_DỤNG]->(cd:CÔNG_DỤNG)
WHERE toLower(c.tên_chính) = toLower('cam thảo')
RETURN collect(DISTINCT cd.mô_tả)[0..5] as công_dụng,
       c.liều_dùng as liều_dùng
```

❌ SAI - CẤM:
```cypher
MATCH (c)-[:CÔNG_DỤNG]->(cd)        ← Relationship không tồn tại!
MATCH (c)-[:LIỀU_DÙNG]->(ld)        ← Relationship không tồn tại!
RETURN cd.tên_công_dụng             ← Property không tồn tại!
```

3️⃣ Tên khoa học + Bệnh:
Q: "[Đại] có tên khoa học gì và chữa bệnh nào?"
✅ ĐÚNG:
```cypher
MATCH (c:CÂY_THUỐC)-[:ĐIỀU_TRỊ]->(b:BỆNH)
WHERE toLower(c.tên_chính) = toLower('đại')
RETURN c.tên_khoa_học as tên_khoa_học, 
       collect(DISTINCT b.tên_bệnh)[0..4] as bệnh
```

❌ SAI - CẤM:
```cypher
MATCH (c)-[:TÊN_KHOA_HỌC]->(tkh)   ← Relationship không tồn tại!
```

4️⃣ Tính vị + Bệnh:
Q: "[Gừng] có tính vị gì và chữa bệnh nào?"
✅ ĐÚNG:
```cypher
MATCH (c:CÂY_THUỐC)-[:ĐIỀU_TRỊ]->(b:BỆNH)
WHERE toLower(c.tên_chính) = toLower('gừng')
RETURN c.tính_vị_tác_dụng as tính_vị,
       collect(DISTINCT b.tên_bệnh)[0..5] as bệnh
```

❌ SAI - CẤM:
```cypher
MATCH (c)-[:TÍNH_VỊ]->(tv)         ← Relationship không tồn tại!
```

5️⃣ Nguyên liệu + Liều dùng (BÀI_THUỐC):
Q: "Bài thuốc [Thanh nhiệt] gồm gì và dùng thế nào?"
✅ ĐÚNG:
```cypher
MATCH (bt:BÀI_THUỐC)-[:CHỨA_NGUYÊN_LIỆU]->(nl:NGUYÊN_LIỆU)
WHERE toLower(bt.tên_bài_thuốc) = toLower('thanh nhiệt')
RETURN collect(DISTINCT nl.tên_nguyên_liệu)[0..6] as nguyên_liệu,
       bt.liều_lượng_cách_dùng as liều_dùng
```

❌ SAI - CẤM:
```cypher
RETURN bt.nguyên_liệu              ← Property không tồn tại!
RETURN bt.liều_dùng                ← Phải dùng bt.liều_lượng_cách_dùng
MATCH (bt)-[:NGUYÊN_LIỆU]->(nl)    ← Relationship không tồn tại!
```

6️⃣ Nguyên liệu + Bệnh (BÀI_THUỐC):
Q: "Bài thuốc [Thanh nhiệt] gồm gì và chữa bệnh nào?"
✅ ĐÚNG - 2 MATCH RIÊNG:
```cypher
MATCH (bt:BÀI_THUỐC)-[:CHỨA_NGUYÊN_LIỆU]->(nl:NGUYÊN_LIỆU)
MATCH (bt)-[:ĐIỀU_TRỊ]->(b:BỆNH)
WHERE toLower(bt.tên_bài_thuốc) = toLower('thanh nhiệt')
RETURN collect(DISTINCT nl.tên_nguyên_liệu)[0..6] as nguyên_liệu,
       collect(DISTINCT b.tên_bệnh)[0..5] as bệnh
```

7️⃣ Tên khoa học + Liều dùng (CÂY_THUỐC):
Q: "[Gừng] có tên khoa học gì và liều dùng thế nào?"
✅ ĐÚNG:
```cypher
MATCH (c:CÂY_THUỐC)
WHERE toLower(c.tên_chính) = toLower('gừng')
RETURN c.tên_khoa_học as tên_khoa_học,
       c.liều_dùng as liều_dùng
```

8️⃣ QUAN TRỌNG - Khi có TÊN_KHÁC:
Q: "[Tiết rùa] hoặc [Rượu ngọt] có thành phần hóa học gì và chữa bệnh gì?"
✅ ĐÚNG:
```cypher
MATCH (c:CÂY_THUỐC)-[:CÒN_GỌI_LÀ]->(t:TÊN_KHÁC)
WHERE toLower(t.tên) = toLower('tiết rùa') OR toLower(t.tên) = toLower('rượu ngọt')
WITH c
MATCH (c)-[:ĐIỀU_TRỊ]->(b:BỆNH)
RETURN c.tên_chính as tên_thực_vật,
       c.thành_phần_hóa_học as thành_phần_hóa_học,
       collect(DISTINCT b.tên_bệnh)[0..5] as bệnh
```
9️⃣ QUAN TRỌNG - Khi hỏi về tên khoa học, dù entity giống tên bài thuốc, LUÔN truy vấn CÂY_THUỐC:
Q: "[Bài cành] có tên khoa học gì và chữa bệnh nào?"
✅ ĐÚNG:
```cypher
MATCH (c:CÂY_THUỐC)-[:ĐIỀU_TRỊ]->(b:BỆNH)
WHERE toLower(c.tên_chính) = toLower('bài cành')
RETURN c.tên_khoa_học as tên_khoa_học, collect(DISTINCT b.tên_bệnh)[0..5] as bệnh
```
❌ SAI - CẤM:
```cypher
OPTIONAL MATCH (c)-[:THÀNH_PHẦN_HÓA_HỌC]->()  ← Relationship không tồn tại!
```
"""

    elif question_type == '2hop':
        examples = """
VÍ DỤ 2-HOP - CHAIN QUA 2 RELATIONSHIPS:

1️⃣ TRIỆU_CHỨNG → BỆNH → CÂY_THUỐC:
Q: "Sốt cao là triệu chứng của bệnh gì và dùng cây nào?"
✅ ĐÚNG:
```cypher
MATCH (t:TRIỆU_CHỨNG)<-[:CÓ_TRIỆU_CHỨNG]-(b:BỆNH)<-[:ĐIỀU_TRỊ]-(c:CÂY_THUỐC)
WHERE toLower(t.mô_tả) = toLower('sốt cao')
RETURN b.tên_bệnh as bệnh,
       collect(DISTINCT c.tên_chính)[0..5] as cây_thuốc
```

❌ SAI - CẤM:
```cypher
WHERE toLower(t.tên) = ...         ← Property không tồn tại! Dùng t.mô_tả
```

2️⃣ BỆNH → BÀI_THUỐC → NGUYÊN_LIỆU:
Q: "Chữa [Cảm lạnh], bài [Thanh Nhiệt] cần nguyên liệu gì?"
✅ ĐÚNG:
```cypher
MATCH (b:BỆNH)<-[:ĐIỀU_TRỊ]-(bt:BÀI_THUỐC)-[:CHỨA_NGUYÊN_LIỆU]->(nl:NGUYÊN_LIỆU)
WHERE toLower(b.tên_bệnh) = toLower('cảm lạnh')
  AND toLower(bt.tên_bài_thuốc) = toLower('thanh nhiệt')
RETURN collect(DISTINCT nl.tên_nguyên_liệu)[0..8] as nguyên_liệu
```

❌ SAI - CẤM:
```cypher
MATCH (bt)-[:NGUYÊN_LIỆU]->(nl)    ← Relationship không tồn tại!
RETURN bt.nguyên_liệu              ← Property không tồn tại!
```

3️⃣ CÂY → HỌ → CÂY_KHÁC:
Q: "Cây [Gừng] thuộc họ gì, còn cây nào cùng họ?"
✅ ĐÚNG:
```cypher
MATCH (c1:CÂY_THUỐC)-[:THUỘC_HỌ]->(h:HỌ_THỰC_VẬT)<-[:THUỘC_HỌ]-(c2:CÂY_THUỐC)
WHERE toLower(c1.tên_chính) = toLower('gừng')
  AND c1.tên_chính <> c2.tên_chính
RETURN h.tên_họ as họ,
       collect(DISTINCT c2.tên_chính)[0..5] as cây_khác
```

4️⃣ BÀI_THUỐC → NGUYÊN_LIỆU → CÂY:
Q: "Bài [Thanh Nhiệt] có nguyên liệu [Cam thảo] từ cây gì?"
✅ ĐÚNG:
```cypher
MATCH (bt:BÀI_THUỐC)-[:CHỨA_NGUYÊN_LIỆU]->(nl:NGUYÊN_LIỆU)-[:LÀ_DƯỢC_LIỆU_TỪ]->(c:CÂY_THUỐC)
WHERE toLower(bt.tên_bài_thuốc) = toLower('thanh nhiệt')
  AND toLower(nl.tên_nguyên_liệu) = toLower('cam thảo')
RETURN collect(DISTINCT c.tên_chính) as cây_thuốc
```
"""
    
    else:  # 1-hop
        examples = """
VÍ DỤ 1-HOP - CÂU HỎI ĐƠN GIẢN:

Q: "[Tre] còn gọi là gì?"
```cypher
MATCH (c:CÂY_THUỐC)-[:CÒN_GỌI_LÀ]->(t:TÊN_KHÁC)
WHERE toLower(c.tên_chính) = toLower('tre')
RETURN collect(DISTINCT t.tên) as tên_khác
```

Q: "[Đại] có tên khoa học gì?"
```cypher
MATCH (c:CÂY_THUỐC)
WHERE toLower(c.tên_chính) = toLower('đại')
RETURN c.tên_khoa_học as tên_khoa_học
```

❌ SAI - CẤM:
```cypher
MATCH (c)-[:TÊN_KHOA_HỌC]->(tkh)   ← Relationship không tồn tại!
```

Q: "[Đại] chữa bệnh gì?"
```cypher
MATCH (c:CÂY_THUỐC)-[:ĐIỀU_TRỊ]->(b:BỆNH)
WHERE toLower(c.tên_chính) = toLower('đại')
RETURN collect(DISTINCT b.tên_bệnh) as bệnh
```

Q: "Bài thuốc [Thanh nhiệt] gồm gì?"
```cypher
MATCH (bt:BÀI_THUỐC)-[:CHỨA_NGUYÊN_LIỆU]->(nl:NGUYÊN_LIỆU)
WHERE toLower(bt.tên_bài_thuốc) = toLower('thanh nhiệt')
RETURN collect(DISTINCT nl.tên_nguyên_liệu) as nguyên_liệu
```

❌ SAI - CẤM:
```cypher
RETURN bt.nguyên_liệu              ← Property không tồn tại!
MATCH (bt)-[:NGUYÊN_LIỆU]->(nl)    ← Relationship không tồn tại!
```
"""

    system_prompt = base_system + examples
    
    if entity:
        user_prompt = f"Câu hỏi: {question}\n\nEntity chính: {entity}"
    else:
        user_prompt = f"Câu hỏi: {question}"
    
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.1,  # Giảm temperature để chính xác hơn
            max_tokens=1024
        )
        
        raw_content = response.choices[0].message.content.strip()
        clean_content = re.sub(r'<think>.*?</think>', '', raw_content, flags=re.DOTALL).strip()
        
        match = re.search(r"```(?:cypher)?(.*?)```", clean_content, re.DOTALL)
        if match:
            cypher_query = match.group(1).strip()
        else:
            lines = [line.strip() for line in clean_content.split('\n') if line.strip()]
            cypher_lines = [l for l in lines if not l.startswith('//')]
            cypher_query = '\n'.join(cypher_lines).strip()

        if ";" in cypher_query:
            cypher_query = cypher_query.split(";")[0]
            
        return cypher_query

    except Exception as e:
        print(f"Lỗi gọi API: {e}")
        return ""


def fallback_llm_answer(question):
    """
    Fallback: Gọi trực tiếp LLM khi Cypher query thất bại
    """
    prompt = f"""
Bạn là chuyên gia Đông y Việt Nam.

Hãy trả lời câu hỏi sau dựa trên kiến thức chung về y học cổ truyền:

CÂU HỎI: {question}

YÊU CẦU:
- Trả lời ngắn gọn, chính xác
- Nếu không chắc chắn, hãy nói rõ
- KHÔNG dùng ký hiệu đặc biệt như **, #
- KHÔNG xuống dòng
- Trả lời văn xuôi tự nhiên

TRẢ LỜI:
"""
    
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "system", "content": prompt}],
            temperature=0.7,
            max_tokens=500
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return "Xin lỗi, tôi không thể trả lời câu hỏi này lúc này."


def run_query(cypher, database="dongyi"):
    """Thực thi Cypher query với xử lý lỗi im lặng"""
    if not cypher: 
        return None  # Trả về None thay vì []
    try:
        with driver.session(database=database) as session:
            result = session.run(cypher)
            data = [dict(record) for record in result]
            return data if data else None  # Trả về None nếu rỗng
    except Exception:
        # Im lặng, không log lỗi
        return None


def llm_generate_answer(question, results, question_type='1hop'):
    """Sinh câu trả lời tự nhiên"""
    if not results:
        return None  # Trả về None để kích hoạt fallback
    
    context = "\n".join([str(r) for r in results])
    
    if question_type == 'mixed':
        instruction = """
Câu hỏi KẾT HỢP (property + relationship).
YÊU CẦU:
- Trả lời RÕ RÀNG cả 2 phần thông tin
- Trả lời cả 2 phần trong CÙNG MỘT CÂU, ngăn cách bằng dấu chấm.
- Ví dụ: "Tên khoa học là X. Dùng chữa các bệnh: Y, Z."
- Liệt kê đầy đủ, ngắn gọn
"""
    elif question_type == '2hop':
        instruction = """
Câu hỏi 2-HOP (qua 2 mối quan hệ).
YÊU CẦU:
- Giải thích MỐI LIÊN HỆ giữa các thực thể
- Format: "X thuộc/là/có Y, và Y được chữa/liên quan với Z: ..."
- Liệt kê đầy đủ các kết quả
"""
    else:
        instruction = """
Câu hỏi đơn giản (1-hop).
YÊU CẦU:
- Trả lời ngắn gọn, trực tiếp
- Liệt kê đầy đủ kết quả
"""
    
    prompt = f"""
Bạn là chuyên gia Đông y.

{instruction}

THÔNG TIN:
{context}

CÂU HỎI: {question}

CHUNG:
- Chỉ dùng thông tin từ database
- Trả lời bằng tiếng Việt
- Không giải thích kỹ thuật
- KHÔNG dùng ký hiệu đặc biệt như **, #
- KHÔNG xuống dòng (\n)
- Trả lời văn xuôi tự nhiên
- Liệt kê bằng dấu phẩy

TRẢ LỜI:
"""
    
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "system", "content": prompt}],
            temperature=0.5,
            max_tokens=800
        )
        return response.choices[0].message.content.strip()
    except Exception:
        return None


def run_benchmark(json_path, num_questions=50):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    questions = [item["question"] for item in data[:num_questions]]

    cypher_times = []
    answer_times = []

    for idx, question in enumerate(questions):
        print(f"\n[{idx+1}/{num_questions}] 💬 Câu hỏi: {question}")
        qtype, sub_type = classify_question_type(question)
        start_cypher = time.time()
        cypher = fpt_generate_cypher(question, KG_SCHEMA, qtype, sub_type)
        end_cypher = time.time()
        cypher_time = end_cypher - start_cypher
        print(f"⏱️ Thời gian sinh Cypher: {cypher_time:.2f} giây")
        cypher_times.append(cypher_time)

        if cypher:
            results = run_query(cypher)
            start_answer = time.time()
            answer = llm_generate_answer(question, results, qtype)
            end_answer = time.time()
            answer_time = end_answer - start_answer
            print(f"⏱️ Thời gian sinh câu trả lời: {answer_time:.2f} giây")
            answer_times.append(answer_time)
            print("📝 Trả lời:", answer)
        else:
            answer_times.append(0)
            print("⚠️ Không thể sinh câu lệnh truy vấn.")

    avg_cypher = sum(cypher_times) / len(cypher_times) if cypher_times else 0
    avg_answer = sum(answer_times) / len(answer_times) if answer_times else 0

    print("\n====== THỐNG KÊ THỜI GIAN ======")
    print(f"Trung bình thời gian sinh Cypher: {avg_cypher:.2f} giây")
    print(f"Trung bình thời gian sinh câu trả lời: {avg_answer:.2f} giây")
    print(f"Trung bình tổng thời gian (Cypher + Answer): {(avg_cypher + avg_answer):.2f} giây")

def main():
    """Main loop"""
    print(f"\nHỆ THỐNG TRA CỨU ĐÔNG Y (Model: {MODEL_NAME})")
    print("Hỗ trợ: 1-hop, 2-hop, Mixed questions")
    print("Gõ 'exit' để thoát.")
    print("-" * 60)
    
    try:
        while True:
            question = input("\nCâu hỏi của bạn: ").strip()
            if not question: 
                continue
            if question.lower() in ["exit", "quit", "thoát"]:
                print("Tạm biệt!")
                break
            
            # 1. Phân loại
            qtype, sub_type = classify_question_type(question)
            print(f"Loại: {qtype} ({sub_type})")
            
            # 2. Sinh Cypher
            print("Đang sinh query...")
            cypher = fpt_generate_cypher(question, KG_SCHEMA, qtype, sub_type)
            
            if cypher:
                print(f"\nCypher:\n{cypher}\n{'-'*60}")
                
                # 3. Thực thi
                results = run_query(cypher)
                
                if results:
                    print(f"Có {len(results)} kết quả:")
                    for idx, res in enumerate(results, 1):
                        print(f"  {idx}. {res}")
                    
                    # 4. Trả lời từ KG
                    answer = llm_generate_answer(question, results, qtype)
                    
                    if answer:
                        print(f"\nTrả lời (từ KG):\n{answer}")
                    else:
                        # Fallback
                        print("\nFallback to LLM...")
                        answer = fallback_llm_answer(question)
                        print(f"\nTrả lời (LLM):\n{answer}")
                else:
                    # Không có kết quả → Fallback
                    print("Không có kết quả từ KG. Fallback to LLM...")
                    answer = fallback_llm_answer(question)
                    print(f"\nTrả lời (LLM):\n{answer}")
            else:
                # Không sinh được query → Fallback
                print("Không thể sinh query. Fallback to LLM...")
                answer = fallback_llm_answer(question)
                print(f"\nTrả lời (LLM):\n{answer}")
                
    except KeyboardInterrupt:
        print("\nĐã dừng.")
    finally:
        driver.close()


if __name__ == "__main__":
    main()
    # run_benchmark(r"D:\Code\Khoaluan\Backend-AI\data\benchmark\dongyi_all_questions.json", num_questions=50)
    # driver.close()
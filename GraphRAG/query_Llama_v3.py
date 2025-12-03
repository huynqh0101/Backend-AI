import os
import re
from openai import OpenAI
from neo4j import GraphDatabase
from dotenv import load_dotenv

load_dotenv()

BASE_URL = "https://mkp-api.fptcloud.jp"
API_KEY = os.getenv("FPT_API_KEY")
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
NODES:
- CÂY_THUỐC {tên_chính, tên_khoa_học, mô_tả, tính_vị_tác_dụng, công_dụng, liều_dùng, nơi_sống_thu_hái, thành_phần_hóa_học, đơn_thuốc}
- TÊN_KHÁC {tên}
- HỌ_THỰC_VẬT {tên_họ}
- BỘ_PHẬN_DÙNG {tên_bộ_phận}
- BÀI_THUỐC {tên_bài_thuốc, liều_lượng_cách_dùng, chú_ý, ghi_chú, đối_tượng_phù_hợp, lưu_ý, công_dụng_khác}
- NGUYÊN_LIỆU {tên_nguyên_liệu}
- BỆNH {tên_bệnh, mô_tả, mã_bệnh}
- TRIỆU_CHỨNG {mô_tả}
- CÔNG_HIỆU {tên_công_hiệu}
- CÔNG_DỤNG {tên_công_dụng}

RELATIONSHIPS:
- (CÂY_THUỐC)-[:CÒN_GỌI_LÀ]->(TÊN_KHÁC)
- (CÂY_THUỐC)-[:THUỘC_HỌ]->(HỌ_THỰC_VẬT)
- (CÂY_THUỐC)-[:SỬ_DỤNG_BỘ_PHẬN]->(BỘ_PHẬN_DÙNG)
- (CÂY_THUỐC)-[:ĐIỀU_TRỊ]->(BỆNH)
- (CÂY_THUỐC)-[:CÓ_CÔNG_DỤNG]->(CÔNG_DỤNG)
- (BÀI_THUỐC)-[:ĐIỀU_TRỊ]->(BỆNH)
- (BÀI_THUỐC)-[:TRỊ_TRIỆU_CHỨNG]->(TRIỆU_CHỨNG)
- (BÀI_THUỐC)-[:CÓ_CÔNG_HIỆU]->(CÔNG_HIỆU)
- (BÀI_THUỐC)-[:CHỨA_NGUYÊN_LIỆU]->(NGUYÊN_LIỆU)
- (BỆNH)-[:CÓ_TRIỆU_CHỨNG]->(TRIỆU_CHỨNG)
- (NGUYÊN_LIỆU)-[:LÀ_DƯỢC_LIỆU_TỪ]->(CÂY_THUỐC)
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
    
    # Trích xuất entity nếu có
    entity = extract_entity_from_brackets(question)
    
    base_system = f"""
Bạn là chuyên gia Neo4j Cypher cho hệ thống Đông y.

QUY TẮC TUYỆT ĐỐI:
1. CHỈ trả về code Cypher trong block ```cypher ... ```
2. LUÔN dùng toLower() cho so sánh chuỗi
3. Dùng toán tử = (bằng) khi có tên entity cụ thể
4. Trả về collect(DISTINCT ...) cho list kết quả
5. KHÔNG giải thích, KHÔNG thêm comment

SCHEMA:
{schema}
"""

    if question_type == 'mixed':
        examples = """
VÍ DỤ MIXED (PROPERTY + RELATIONSHIP):

Q: "Cây [Đại] có tên khoa học là gì và dùng chữa bệnh nào?"
A: ```cypher
MATCH (c:CÂY_THUỐC)-[:ĐIỀU_TRỊ]->(b:BỆNH)
WHERE toLower(c.tên_chính) = toLower('đại')
RETURN c.tên_khoa_học as tên_khoa_học, 
       collect(DISTINCT b.tên_bệnh) as bệnh
```

Q: "Cây [Cam thảo] có công dụng gì và dùng với liều lượng như thế nào?"
A: ```cypher
MATCH (c:CÂY_THUỐC)
WHERE toLower(c.tên_chính) = toLower('cam thảo')
RETURN c.công_dụng as công_dụng, 
       c.liều_dùng as liều_dùng
```

Q: "Bài thuốc [Thanh nhiệt giải độc] gồm nguyên liệu gì và chữa bệnh nào?"
A: ```cypher
MATCH (bt:BÀI_THUỐC)-[:CHỨA_NGUYÊN_LIỆU]->(nl:NGUYÊN_LIỆU)
MATCH (bt)-[:ĐIỀU_TRỊ]->(b:BỆNH)
WHERE toLower(bt.tên_bài_thuốc) = toLower('thanh nhiệt giải độc')
RETURN collect(DISTINCT nl.tên_nguyên_liệu) as nguyên_liệu,
       collect(DISTINCT b.tên_bệnh) as bệnh
```

Q: "Bệnh [Cảm lạnh] có triệu chứng gì và dùng cây thuốc nào chữa?"
A: ```cypher
MATCH (b:BỆNH)-[:CÓ_TRIỆU_CHỨNG]->(t:TRIỆU_CHỨNG)
MATCH (b)<-[:ĐIỀU_TRỊ]-(c:CÂY_THUỐC)
WHERE toLower(b.tên_bệnh) = toLower('cảm lạnh')
RETURN collect(DISTINCT t.mô_tả) as triệu_chứng,
       collect(DISTINCT c.tên_chính) as cây_thuốc
```
"""
    
    elif question_type == '2hop':
        examples = """
VÍ DỤ 2-HOP (RELATIONSHIP CHAIN):

Q: "Sốt cao là triệu chứng của bệnh gì và dùng cây thuốc nào chữa?"
A: ```cypher
MATCH (t:TRIỆU_CHỨNG)<-[:CÓ_TRIỆU_CHỨNG]-(b:BỆNH)<-[:ĐIỀU_TRỊ]-(c:CÂY_THUỐC)
WHERE toLower(t.mô_tả) = toLower('sốt cao')
RETURN b.tên_bệnh as bệnh,
       collect(DISTINCT c.tên_chính)[0..5] as cây_thuốc
```

Q: "Đi lại loạng choạng là triệu chứng của bệnh gì và dùng cây thuốc nào chữa?"
A: ```cypher
MATCH (t:TRIỆU_CHỨNG)<-[:CÓ_TRIỆU_CHỨNG]-(b:BỆNH)<-[:ĐIỀU_TRỊ]-(c:CÂY_THUỐC)
WHERE toLower(t.mô_tả) CONTAINS toLower('loạng choạng')
RETURN b.tên_bệnh as bệnh,
       collect(DISTINCT c.tên_chính)[0..5] as cây_thuốc
```

Q: "Bệnh [Cao huyết áp] có triệu chứng gì và dùng bài thuốc nào?"
A: ```cypher
MATCH (b:BỆNH)-[:CÓ_TRIỆU_CHỨNG]->(t:TRIỆU_CHỨNG)
MATCH (b)<-[:ĐIỀU_TRỊ]-(bt:BÀI_THUỐC)
WHERE toLower(b.tên_bệnh) = toLower('cao huyết áp')
RETURN collect(DISTINCT t.mô_tả)[0..5] as triệu_chứng,
       collect(DISTINCT bt.tên_bài_thuốc)[0..5] as bài_thuốc
```

Q: "Để chữa bệnh [Cảm lạnh], bài thuốc [Mạch Môn Đông Thang] cần nguyên liệu gì?"
A: ```cypher
MATCH (b:BỆNH)<-[:ĐIỀU_TRỊ]-(bt:BÀI_THUỐC)-[:CHỨA_NGUYÊN_LIỆU]->(nl:NGUYÊN_LIỆU)
WHERE toLower(b.tên_bệnh) = toLower('cảm lạnh')
  AND toLower(bt.tên_bài_thuốc) = toLower('mạch môn đông thang')
RETURN collect(DISTINCT nl.tên_nguyên_liệu)[0..8] as nguyên_liệu
```

Q: "Cây [Gừng] thuộc họ gì, còn cây nào khác cùng họ?"
A: ```cypher
MATCH (c1:CÂY_THUỐC)-[:THUỘC_HỌ]->(h:HỌ_THỰC_VẬT)<-[:THUỘC_HỌ]-(c2:CÂY_THUỐC)
WHERE toLower(c1.tên_chính) = toLower('gừng')
  AND c1.tên_chính <> c2.tên_chính
RETURN h.tên_họ as họ,
       collect(DISTINCT c2.tên_chính)[0..5] as cây_khác
```

Q: "Bài thuốc [Thanh Nhiệt] có công hiệu gì, bài nào khác cũng có?"
A: ```cypher
MATCH (bt1:BÀI_THUỐC)-[:CÓ_CÔNG_HIỆU]->(ch:CÔNG_HIỆU)<-[:CÓ_CÔNG_HIỆU]-(bt2:BÀI_THUỐC)
WHERE toLower(bt1.tên_bài_thuốc) = toLower('thanh nhiệt')
  AND bt1.tên_bài_thuốc <> bt2.tên_bài_thuốc
RETURN collect(DISTINCT ch.tên_công_hiệu) as công_hiệu,
       collect(DISTINCT bt2.tên_bài_thuốc)[0..5] as bài_khác
```
"""
    
    else:  # 1-hop
        examples = """
VÍ DỤ 1-HOP (SIMPLE):

Q: "Cây [Tre] còn gọi là gì?"
A: ```cypher
MATCH (c:CÂY_THUỐC)-[:CÒN_GỌI_LÀ]->(t:TÊN_KHÁC)
WHERE toLower(c.tên_chính) = toLower('tre')
RETURN collect(DISTINCT t.tên) as tên_khác
```

Q: "Cây [Cam thảo] thuộc họ nào?"
A: ```cypher
MATCH (c:CÂY_THUỐC)-[:THUỘC_HỌ]->(h:HỌ_THỰC_VẬT)
WHERE toLower(c.tên_chính) = toLower('cam thảo')
RETURN h.tên_họ as họ
```

Q: "Bài thuốc [Thanh nhiệt giải độc] gồm những nguyên liệu nào?"
A: ```cypher
MATCH (bt:BÀI_THUỐC)-[:CHỨA_NGUYÊN_LIỆU]->(nl:NGUYÊN_LIỆU)
WHERE toLower(bt.tên_bài_thuốc) = toLower('thanh nhiệt giải độc')
RETURN collect(DISTINCT nl.tên_nguyên_liệu) as nguyên_liệu
```

Q: "Cây [Đại] dùng để điều trị bệnh gì?"
A: ```cypher
MATCH (c:CÂY_THUỐC)-[:ĐIỀU_TRỊ]->(b:BỆNH)
WHERE toLower(c.tên_chính) = toLower('đại')
RETURN collect(DISTINCT b.tên_bệnh) as bệnh
```
"""

    system_prompt = base_system + examples
    
    # Gợi ý entity nếu có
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
            temperature=0.1,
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
        print(f"❌ Lỗi gọi API FPT: {e}")
        return ""


def run_query(cypher, database="dongyi"):
    """Thực thi Cypher query"""
    if not cypher: 
        return []
    try:
        with driver.session(database=database) as session:
            result = session.run(cypher)
            return [dict(record) for record in result]
    except Exception as e:
        print(f"❌ Lỗi thực thi Cypher: {e}")
        print(f"   Query: {cypher}")
        return []


def llm_generate_answer(question, results, question_type='1hop'):
    """Sinh câu trả lời tự nhiên"""
    if not results:
        return "Không tìm thấy thông tin phù hợp trong cơ sở dữ liệu."
    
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
    except Exception as e:
        print(f"❌ Lỗi sinh câu trả lời: {e}")
        return f"Dữ liệu: {context}"


def main():
    """Main loop"""
    print(f"\n🚀 HỆ THỐNG TRA CỨU ĐÔNG Y (Model: {MODEL_NAME})")
    print("   Hỗ trợ: 1-hop, 2-hop, Mixed questions")
    print("   Gõ 'exit' để thoát.")
    print("-" * 60)
    
    try:
        while True:
            question = input("\n💬 Câu hỏi của bạn: ").strip()
            if not question: 
                continue
            if question.lower() in ["exit", "quit", "thoát"]:
                print("👋 Tạm biệt!")
                break
            
            # 1. Phân loại
            qtype, sub_type = classify_question_type(question)
            print(f"🔍 Loại: {qtype} ({sub_type})")
            
            # 2. Sinh Cypher
            print("⏳ Đang sinh query...")
            cypher = fpt_generate_cypher(question, KG_SCHEMA, qtype, sub_type)
            
            if cypher:
                print(f"\n🔹 Cypher:\n{cypher}\n{'-'*60}")
                
                # 3. Thực thi
                results = run_query(cypher)
                
                if results:
                    print(f"✅ {len(results)} kết quả:")
                    for idx, res in enumerate(results, 1):
                        print(f"  {idx}. {res}")
                    
                    # 4. Trả lời
                    answer = llm_generate_answer(question, results, qtype)
                    print(f"\n📝 Trả lời:\n{answer}")
                else:
                    print("⚠️  Không tìm thấy dữ liệu.")
            else:
                print("⚠️  Không thể sinh query.")
                
    except KeyboardInterrupt:
        print("\n👋 Đã dừng.")
    finally:
        driver.close()


if __name__ == "__main__":
    main()
from py2neo import Graph
from utils import save_json, read_json
from dotenv import load_dotenv
import os
import random
from collections import Counter

load_dotenv()

# ============= NEO4J CONNECTION =============
NEO4J_URI = "neo4j://localhost:7687"
NEO4J_USERNAME = "neo4j"
NEO4J_PASSWORD = "huy1552004"
graph = Graph(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD), name="dongyi")


# ============================================================
# PHẦN 1: MIXED QUESTIONS (PROPERTY + RELATIONSHIP)
# ============================================================

MIXED_TEMPLATES = {
    # ===== CÂY_THUỐC =====
    "herb_scientific_disease": [
        "Cây {entity} có tên khoa học là gì và dùng để chữa bệnh gì?",
        "{entity} có tên khoa học gì và chữa bệnh nào?",
        "Tên khoa học của cây {entity} là gì và cây này điều trị bệnh gì?",
    ],
    
    "herb_usage_dosage": [
        "Cây {entity} có công dụng gì và dùng với liều lượng như thế nào?",
        "{entity} dùng để chữa gì và liều dùng ra sao?",
        "Công dụng và liều dùng của cây {entity}?",
    ],
    
    "herb_properties_disease": [
        "Cây {entity} có tính vị gì và dùng chữa bệnh nào?",
        "{entity} có tính vị tác dụng gì và điều trị bệnh gì?",
        "Tính vị và công dụng điều trị của cây {entity}?",
    ],
    
    "herb_chemical_usage": [
        "Cây {entity} chứa chất gì và có công dụng gì?",
        "{entity} có thành phần hóa học gì và dùng để làm gì?",
        "Thành phần và công dụng của cây {entity}?",
    ],
    
    "herb_scientific_properties": [
        "Cây {entity} có tên khoa học là gì và tính vị như thế nào?",
        "Tên khoa học và tính vị của cây {entity}?",
        "{entity} có tên khoa học gì và có tính vị tác dụng gì?",
    ],
    
    # ===== BÀI_THUỐC =====
    "remedy_ingredients_disease": [
        "Bài thuốc {entity} gồm nguyên liệu gì và chữa bệnh nào?",
        "{entity} có thành phần gì và dùng để chữa bệnh gì?",
        "Nguyên liệu và công dụng của bài {entity}?",
    ],
    
    # ✅ BỎ remedy_usage_warning
    
    "remedy_ingredients_usage": [
        "Bài thuốc {entity} gồm nguyên liệu gì và cách dùng như thế nào?",
        "{entity} có thành phần gì và dùng với liều lượng ra sao?",
        "Nguyên liệu và liều dùng của bài thuốc {entity}?",
    ],
    
    # ===== BỆNH ===== 
    "disease_symptoms_herbs": [
        "Bệnh {entity} có triệu chứng gì và dùng cây thuốc nào chữa?",
        "{entity} biểu hiện như thế nào và điều trị bằng cây gì?",
        "Triệu chứng và cây thuốc chữa bệnh {entity}?",
    ],
}


def safe_extract(value, min_length=5):
    """Trích xuất giá trị từ LIST hoặc STRING"""
    if value is None:
        return None
    
    if isinstance(value, list):
        if len(value) == 0:
            return None
        value = value[0]
    
    value_str = str(value).strip()
    return value_str if len(value_str) >= min_length else None


def extract_mixed_questions():
    """Tạo ~3,700 MIXED QUESTIONS (bỏ remedy_usage_warning)"""
    questions = []
    
    print("\n" + "=" * 60)
    print("TẠO MIXED QUESTIONS (MỤC TIÊU: ~3,700 CÂU)")
    print("=" * 60)
    
    # ============= 1. CÂY_THUỐC → Tên khoa học + Bệnh =============
    print("\n1️⃣  CÂY_THUỐC → Tên khoa học + Bệnh")
    query1 = """
        MATCH (c:CÂY_THUỐC)-[:ĐIỀU_TRỊ]->(b:BỆNH)
        WHERE c.tên_chính IS NOT NULL 
          AND c.tên_khoa_học IS NOT NULL 
          AND b.tên_bệnh IS NOT NULL
        WITH c.tên_chính as entity, 
             c.tên_khoa_học as scientific, 
             collect(DISTINCT b.tên_bệnh)[0..4] as diseases
        WHERE size(diseases) >= 1
        RETURN entity, scientific, diseases
        LIMIT 1000
    """
    result = graph.run(query1).data()
    for r in result:
        if r['scientific'] and len(str(r['scientific']).strip()) > 0:
            template = random.choice(MIXED_TEMPLATES["herb_scientific_disease"])
            question = template.format(entity=f"[{r['entity']}]")
            
            diseases_str = ", ".join(r['diseases'])
            answer = f"Tên khoa học: {r['scientific']}. Chữa bệnh: {diseases_str}"
            
            questions.append({
                "question": question,
                "answer": answer,
                "question_type": "mixed_herb_scientific_disease",
                "entity": r['entity']
            })
            if len([q for q in questions if q['question_type']=='mixed_herb_scientific_disease']) >= 550:
                break
    print(f"   ✓ {len([q for q in questions if q['question_type']=='mixed_herb_scientific_disease'])} câu")
    
    # ============= 2. CÂY_THUỐC → Công dụng + Liều dùng =============
    print("\n2️⃣  CÂY_THUỐC → Công dụng + Liều dùng")
    query2 = """
        MATCH (c:CÂY_THUỐC)
        WHERE c.tên_chính IS NOT NULL 
          AND c.công_dụng IS NOT NULL 
          AND c.liều_dùng IS NOT NULL
        RETURN c.tên_chính as entity,
               c.công_dụng as usage_raw,
               c.liều_dùng as dosage_raw
        LIMIT 700
    """
    result = graph.run(query2).data()
    count = 0
    for r in result:
        usage = safe_extract(r['usage_raw'], min_length=15)
        dosage = safe_extract(r['dosage_raw'], min_length=5)
        
        if usage and dosage:
            template = random.choice(MIXED_TEMPLATES["herb_usage_dosage"])
            question = template.format(entity=f"[{r['entity']}]")
            answer = f"Công dụng: {usage}. Liều dùng: {dosage}"
            
            questions.append({
                "question": question,
                "answer": answer,
                "question_type": "mixed_herb_usage_dosage",
                "entity": r['entity']
            })
            count += 1
            if count >= 500:
                break
    print(f"   ✓ {count} câu")
    
    # ============= 3. CÂY_THUỐC → Tính vị + Bệnh =============
    print("\n3️⃣  CÂY_THUỐC → Tính vị + Bệnh")
    query3 = """
        MATCH (c:CÂY_THUỐC)-[:ĐIỀU_TRỊ]->(b:BỆNH)
        WHERE c.tên_chính IS NOT NULL 
          AND c.tính_vị_tác_dụng IS NOT NULL
          AND b.tên_bệnh IS NOT NULL
        WITH c.tên_chính as entity, 
             c.tính_vị_tác_dụng as properties_raw,
             collect(DISTINCT b.tên_bệnh)[0..4] as diseases
        WHERE size(diseases) >= 1
        RETURN entity, properties_raw, diseases
        LIMIT 1000
    """
    result = graph.run(query3).data()
    count = 0
    for r in result:
        properties = safe_extract(r['properties_raw'], min_length=5)
        
        if properties:
            template = random.choice(MIXED_TEMPLATES["herb_properties_disease"])
            question = template.format(entity=f"[{r['entity']}]")
            
            diseases_str = ", ".join(r['diseases'])
            answer = f"Tính vị: {properties}. Chữa bệnh: {diseases_str}"
            
            questions.append({
                "question": question,
                "answer": answer,
                "question_type": "mixed_herb_properties_disease",
                "entity": r['entity']
            })
            count += 1
            if count >= 500:
                break
    print(f"   ✓ {count} câu")
    
    # ============= 4. CÂY_THUỐC → Thành phần hóa học + Công dụng =============
    print("\n4️⃣  CÂY_THUỐC → Thành phần hóa học + Công dụng")
    query4 = """
        MATCH (c:CÂY_THUỐC)
        WHERE c.tên_chính IS NOT NULL 
          AND c.thành_phần_hóa_học IS NOT NULL
          AND c.công_dụng IS NOT NULL
        RETURN c.tên_chính as entity,
               c.thành_phần_hóa_học as chemical_raw,
               c.công_dụng as usage_raw
        LIMIT 500
    """
    result = graph.run(query4).data()
    count = 0
    for r in result:
        chemical = safe_extract(r['chemical_raw'], min_length=10)
        usage = safe_extract(r['usage_raw'], min_length=10)
        
        if chemical and usage:
            template = random.choice(MIXED_TEMPLATES["herb_chemical_usage"])
            question = template.format(entity=f"[{r['entity']}]")
            answer = f"Thành phần: {chemical}. Công dụng: {usage}"
            
            questions.append({
                "question": question,
                "answer": answer,
                "question_type": "mixed_herb_chemical_usage",
                "entity": r['entity']
            })
            count += 1
            if count >= 400:
                break
    print(f"   ✓ {count} câu")
    
    # ============= 5. CÂY_THUỐC → Tên khoa học + Tính vị =============
    print("\n5️⃣  CÂY_THUỐC → Tên khoa học + Tính vị")
    query5 = """
        MATCH (c:CÂY_THUỐC)
        WHERE c.tên_chính IS NOT NULL 
          AND c.tên_khoa_học IS NOT NULL
          AND c.tính_vị_tác_dụng IS NOT NULL
        RETURN c.tên_chính as entity,
               c.tên_khoa_học as scientific,
               c.tính_vị_tác_dụng as properties_raw
        LIMIT 500
    """
    result = graph.run(query5).data()
    count = 0
    for r in result:
        properties = safe_extract(r['properties_raw'], min_length=5)
        
        if r['scientific'] and len(str(r['scientific']).strip()) > 0 and properties:
            template = random.choice(MIXED_TEMPLATES["herb_scientific_properties"])
            question = template.format(entity=f"[{r['entity']}]")
            answer = f"Tên khoa học: {r['scientific']}. Tính vị: {properties}"
            
            questions.append({
                "question": question,
                "answer": answer,
                "question_type": "mixed_herb_scientific_properties",
                "entity": r['entity']
            })
            count += 1
            if count >= 400:
                break
    print(f"   ✓ {count} câu")
    
    # ============= 6. BÀI_THUỐC → Nguyên liệu + Bệnh =============
    print("\n6️⃣  BÀI_THUỐC → Nguyên liệu + Bệnh")
    query6 = """
        MATCH (r:BÀI_THUỐC)-[:CHỨA_NGUYÊN_LIỆU]->(n:NGUYÊN_LIỆU)
        MATCH (r)-[:ĐIỀU_TRỊ]->(b:BỆNH)
        WHERE r.tên_bài_thuốc IS NOT NULL
          AND n.tên_nguyên_liệu IS NOT NULL
          AND b.tên_bệnh IS NOT NULL
        WITH r.tên_bài_thuốc as entity,
             collect(DISTINCT n.tên_nguyên_liệu)[0..6] as ingredients,
             collect(DISTINCT b.tên_bệnh)[0..5] as diseases
        WHERE size(ingredients) >= 2 AND size(diseases) >= 1
        RETURN entity, ingredients, diseases
        LIMIT 400 
    """
    result = graph.run(query6).data()
    for r in result:
        template = random.choice(MIXED_TEMPLATES["remedy_ingredients_disease"])
        question = template.format(entity=f"[{r['entity']}]")
        
        ingredients_str = ", ".join(r['ingredients'])
        diseases_str = ", ".join(r['diseases'])
        answer = f"Nguyên liệu: {ingredients_str}. Chữa bệnh: {diseases_str}"
        
        questions.append({
            "question": question,
            "answer": answer,
            "question_type": "mixed_remedy_ingredients_disease",
            "entity": r['entity']
        })
    print(f"   ✓ {len([q for q in questions if q['question_type']=='mixed_remedy_ingredients_disease'])} câu")
    
    # ✅ BỎ query7 (BÀI_THUỐC → Cách dùng + Chú ý)
    
    # ============= 7. BÀI_THUỐC → Nguyên liệu + Cách dùng =============
    print("\n7️⃣  BÀI_THUỐC → Nguyên liệu + Cách dùng")
    query8 = """
        MATCH (r:BÀI_THUỐC)-[:CHỨA_NGUYÊN_LIỆU]->(n:NGUYÊN_LIỆU)
        WHERE r.tên_bài_thuốc IS NOT NULL
          AND r.liều_lượng_cách_dùng IS NOT NULL
          AND n.tên_nguyên_liệu IS NOT NULL
        WITH r.tên_bài_thuốc as entity,
             r.liều_lượng_cách_dùng as usage_raw,
             collect(DISTINCT n.tên_nguyên_liệu)[0..6] as ingredients
        WHERE size(ingredients) >= 2
        RETURN entity, usage_raw, ingredients
        LIMIT 400
    """
    result = graph.run(query8).data()
    count = 0
    for r in result:
        usage = safe_extract(r['usage_raw'], min_length=10)
        
        if usage:
            template = random.choice(MIXED_TEMPLATES["remedy_ingredients_usage"])
            question = template.format(entity=f"[{r['entity']}]")
            
            ingredients_str = ", ".join(r['ingredients'])
            answer = f"Nguyên liệu: {ingredients_str}. Cách dùng: {usage}"
            
            questions.append({
                "question": question,
                "answer": answer,
                "question_type": "mixed_remedy_ingredients_usage",
                "entity": r['entity']
            })
            count += 1
            if count >= 300:
                break
    print(f"   ✓ {count} câu")
    
    # ============= 8. BỆNH → Triệu chứng + Cây thuốc =============
    print("\n8️⃣  BỆNH → Triệu chứng + Cây thuốc")
    query10 = """
        MATCH (b:BỆNH)-[:CÓ_TRIỆU_CHỨNG]->(t:TRIỆU_CHỨNG)
        MATCH (b)<-[:ĐIỀU_TRỊ]-(c:CÂY_THUỐC)
        WHERE b.tên_bệnh IS NOT NULL
          AND t.mô_tả IS NOT NULL
          AND c.tên_chính IS NOT NULL
        WITH b.tên_bệnh as entity,
             collect(DISTINCT t.mô_tả)[0..5] as symptoms,
             collect(DISTINCT c.tên_chính)[0..5] as herbs
        WHERE size(symptoms) >= 1 AND size(herbs) >= 1
        RETURN entity, symptoms, herbs
        LIMIT 400
    """
    result = graph.run(query10).data()
    for r in result:
        template = random.choice(MIXED_TEMPLATES["disease_symptoms_herbs"])
        question = template.format(entity=f"[{r['entity']}]")
        
        symptoms_str = ", ".join(r['symptoms'])
        herbs_str = ", ".join(r['herbs'])
        answer = f"Triệu chứng: {symptoms_str}. Cây thuốc: {herbs_str}"
        
        questions.append({
            "question": question,
            "answer": answer,
            "question_type": "mixed_disease_symptoms_herbs",
            "entity": r['entity']
        })
    print(f"   ✓ {len([q for q in questions if q['question_type']=='mixed_disease_symptoms_herbs'])} câu")
    
    print(f"\n✅ TỔNG: {len(questions)} mixed questions")
    return questions


# ============================================================
# PHẦN 2: LOAD 2-HOP QUESTIONS
# ============================================================

def load_2hop_questions():
    """Load câu hỏi 2-hop đã tạo"""
    print("\n" + "=" * 60)
    print("LOAD 2-HOP QUESTIONS")
    print("=" * 60)
    
    questions = read_json('../../data/benchmark/dongyi_2hop_simple.json')
    print(f"✓ Đọc được {len(questions)} câu hỏi 2-hop")
    
    return questions


# ============================================================
# MAIN - KẾT HỢP 2 LOẠI
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("TẠO CÂU HỎI BENCHMARK (2-HOP + MIXED)")
    print("=" * 60)
    
    # 1. Tạo mixed questions
    mixed_questions = extract_mixed_questions()
    
    # 2. Load 2-hop questions
    hop2_questions = load_2hop_questions()
    
    # 3. Kết hợp
    all_questions = mixed_questions + hop2_questions
    
    # 4. Lưu file
    save_json(all_questions, '../../data/benchmark/dongyi_all_questions.json')
    print(f"\n✅ Đã lưu {len(all_questions)} câu hỏi vào: dongyi_all_questions.json")
    
    # 5. Thống kê chi tiết
    print("\n" + "=" * 60)
    print("📊 THỐNG KÊ CHI TIẾT")
    print("=" * 60)
    
    type_dist = Counter([q['question_type'] for q in all_questions])
    
    print(f"\n🎯 TỔNG QUAN:")
    print(f"  • Tổng số câu hỏi: {len(all_questions)}")
    print(f"  • Mixed Questions: {len(mixed_questions)} ({len(mixed_questions)/len(all_questions)*100:.1f}%)")
    print(f"  • 2-hop Questions: {len(hop2_questions)} ({len(hop2_questions)/len(all_questions)*100:.1f}%)")
    
    print("\n📋 CHI TIẾT MIXED QUESTIONS:")
    mixed_types = {k: v for k, v in type_dist.items() if k.startswith('mixed_')}
    for qtype, count in sorted(mixed_types.items(), key=lambda x: -x[1]):
        percentage = (count / len(all_questions)) * 100
        print(f"  • {qtype}: {count} ({percentage:.1f}%)")
    
    print("\n📋 CHI TIẾT 2-HOP QUESTIONS:")
    hop2_types = {k: v for k, v in type_dist.items() if k.startswith('2hop_')}
    for qtype, count in sorted(hop2_types.items(), key=lambda x: -x[1]):
        percentage = (count / len(all_questions)) * 100
        print(f"  • {qtype}: {count} ({percentage:.1f}%)")
    
    # 6. Ví dụ
    print("\n" + "=" * 60)
    print("📝 VÍ DỤ CÂU HỎI")
    print("=" * 60)
    
    print("\n🔹 MIXED QUESTIONS (Property + Relationship):")
    for i, q in enumerate(mixed_questions[:3], 1):
        print(f"\n  {i}. Type: {q['question_type']}")
        print(f"     Q: {q['question']}")
        print(f"     A: {q['answer'][:100]}{'...' if len(q['answer']) > 100 else ''}")
    
    print("\n🔹 2-HOP QUESTIONS (Relationship only):")
    for i, q in enumerate(hop2_questions[:3], 1):
        print(f"\n  {i}. Type: {q['question_type']}")
        print(f"     Q: {q['question']}")
        print(f"     A: {q['answer'][:100]}{'...' if len(q['answer']) > 100 else ''}")
    
    print("\n" + "=" * 60)
    print("✅ HOÀN TẤT!")
    print("=" * 60)
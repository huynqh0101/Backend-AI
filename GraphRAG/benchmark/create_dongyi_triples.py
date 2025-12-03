from py2neo import Graph
from utils import save_json
from tqdm import tqdm
import os
from dotenv import load_dotenv

load_dotenv()

# ============= NEO4J CONNECTION =============
NEO4J_URI = "neo4j://localhost:7687"
NEO4J_USERNAME = "neo4j"
NEO4J_PASSWORD = "huy1552004"

graph = Graph(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD), name="dongyi")

# ============= EXTRACT TRIPLES =============
def extract_2hop_triples():
    """
    Tạo 8 loại triples - MỤC TIÊU: 12,000+ TRIPLES
    """
    triples = []
    
    print("=" * 60)
    print("TRÍCH XUẤT 8 LOẠI 2-HOP TRIPLES (MỤC TIÊU: 12,000+)")
    print("=" * 60)
    
    # ============= 1. TRIỆU CHỨNG → BỆNH → CÂY THUỐC =============
    # Tiềm năng: 627 TRIỆU_CHỨNG × 5,190 BỆNH × 3,018 CÂY_THUỐC
    # Mục tiêu: 3,000 triples (25%)
    print("\n1️⃣  TRIỆU CHỨNG → BỆNH → CÂY THUỐC")
    query1 = """
        MATCH (t:TRIỆU_CHỨNG)<-[:CÓ_TRIỆU_CHỨNG]-(b:BỆNH)<-[:ĐIỀU_TRỊ]-(c:CÂY_THUỐC)
        WHERE t.mô_tả IS NOT NULL AND b.tên_bệnh IS NOT NULL AND c.tên_chính IS NOT NULL
        WITH t, b, collect(DISTINCT c.tên_chính) as herbs
        WHERE size(herbs) >= 2
        RETURN 
            t.mô_tả as head,
            'TRIỆU_CHỨNG' as head_type,
            b.tên_bệnh as intermediate,
            'BỆNH' as intermediate_type,
            herbs[0..5] as tail,
            'CÂY_THUỐC' as tail_type,
            'symptom_disease_herb' as pattern
        LIMIT 3500
    """
    result1 = graph.run(query1).data()
    
    for r in result1:
        if r['intermediate'] and r['head'] and r['tail'] and len(r['tail']) >= 2:
            triples.append({
                "head": r['head'],
                "head_type": r['head_type'],
                "relation_1": "CÓ_TRIỆU_CHỨNG",
                "intermediate": r['intermediate'],
                "intermediate_type": r['intermediate_type'],
                "relation_2": "ĐIỀU_TRỊ",
                "tail": r['tail'],
                "tail_type": r['tail_type'],
                "pattern": r['pattern']
            })
    
    print(f"   ✓ {len([t for t in triples if t['pattern']=='symptom_disease_herb'])} triples")
    
    # ============= 2. TRIỆU CHỨNG → BỆNH → BÀI THUỐC =============
    # Tiềm năng: 627 TC × 5,190 BỆNH × 1,692 BÀI THUỐC
    # Mục tiêu: 2,000 triples (17%)
    print("\n2️⃣  TRIỆU CHỨNG → BỆNH → BÀI THUỐC")
    query2 = """
        MATCH (t:TRIỆU_CHỨNG)<-[:CÓ_TRIỆU_CHỨNG]-(b:BỆNH)<-[:ĐIỀU_TRỊ]-(r:BÀI_THUỐC)
        WHERE t.mô_tả IS NOT NULL AND b.tên_bệnh IS NOT NULL AND r.tên_bài_thuốc IS NOT NULL
        WITH t, b, collect(DISTINCT r.tên_bài_thuốc) as remedies
        WHERE size(remedies) >= 2
        RETURN 
            t.mô_tả as head,
            'TRIỆU_CHỨNG' as head_type,
            b.tên_bệnh as intermediate,
            'BỆNH' as intermediate_type,
            remedies[0..5] as tail,
            'BÀI_THUỐC' as tail_type,
            'symptom_disease_remedy' as pattern
        LIMIT 2500
    """
    result2 = graph.run(query2).data()
    
    for r in result2:
        if r['intermediate'] and r['head'] and r['tail'] and len(r['tail']) >= 2:
            triples.append({
                "head": r['head'],
                "head_type": r['head_type'],
                "relation_1": "CÓ_TRIỆU_CHỨNG",
                "intermediate": r['intermediate'],
                "intermediate_type": r['intermediate_type'],
                "relation_2": "ĐIỀU_TRỊ",
                "tail": r['tail'],
                "tail_type": r['tail_type'],
                "pattern": r['pattern']
            })
    
    print(f"   ✓ {len([t for t in triples if t['pattern']=='symptom_disease_remedy'])} triples")
    
    # ============= 3. BỆNH → BÀI THUỐC → NGUYÊN LIỆU =============
    # Tiềm năng: 5,190 BỆNH × 1,692 BÀI THUỐC × 1,318 NGUYÊN LIỆU
    # Mục tiêu: 2,000 triples (17%)
    print("\n3️⃣  BỆNH → BÀI THUỐC → NGUYÊN LIỆU")
    query3 = """
        MATCH (b:BỆNH)<-[:ĐIỀU_TRỊ]-(r:BÀI_THUỐC)-[:CHỨA_NGUYÊN_LIỆU]->(n:NGUYÊN_LIỆU)
        WHERE b.tên_bệnh IS NOT NULL AND r.tên_bài_thuốc IS NOT NULL AND n.tên_nguyên_liệu IS NOT NULL
        WITH b, r, collect(DISTINCT n.tên_nguyên_liệu) as ingredients
        WHERE size(ingredients) >= 2
        RETURN 
            b.tên_bệnh as head,
            'BỆNH' as head_type,
            r.tên_bài_thuốc as intermediate,
            'BÀI_THUỐC' as intermediate_type,
            ingredients[0..8] as tail,
            'NGUYÊN_LIỆU' as tail_type,
            'disease_remedy_ingredients' as pattern
        LIMIT 2500
    """
    result3 = graph.run(query3).data()
    
    for r in result3:
        if r['intermediate'] and r['head'] and r['tail'] and len(r['tail']) >= 2:
            triples.append({
                "head": r['head'],
                "head_type": r['head_type'],
                "relation_1": "ĐIỀU_TRỊ",
                "intermediate": r['intermediate'],
                "intermediate_type": r['intermediate_type'],
                "relation_2": "CHỨA_NGUYÊN_LIỆU",
                "tail": r['tail'],
                "tail_type": r['tail_type'],
                "pattern": r['pattern']
            })
    
    print(f"   ✓ {len([t for t in triples if t['pattern']=='disease_remedy_ingredients'])} triples")
    
    # ============= 4. CÂY → HỌ → CÂY KHÁC =============
    # Tiềm năng: 3,018 CÂY × 628 HỌ × 3,018 CÂY (cùng họ)
    # Mục tiêu: 1,500 triples (12%)
    print("\n4️⃣  CÂY → HỌ → CÂY KHÁC")
    query4 = """
        MATCH (c1:CÂY_THUỐC)-[:THUỘC_HỌ]-(h:HỌ_THỰC_VẬT)-[:THUỘC_HỌ]-(c2:CÂY_THUỐC)
        WHERE c1.tên_chính <> c2.tên_chính 
          AND c1.tên_chính IS NOT NULL 
          AND h.tên_họ IS NOT NULL
        WITH c1, h, collect(DISTINCT c2.tên_chính) as other_herbs
        WHERE size(other_herbs) >= 2
        RETURN 
            c1.tên_chính as head,
            'CÂY_THUỐC' as head_type,
            h.tên_họ as intermediate,
            'HỌ_THỰC_VẬT' as intermediate_type,
            other_herbs[0..5] as tail,
            'CÂY_THUỐC' as tail_type,
            'herb_family_herb' as pattern
        LIMIT 2000
    """
    result4 = graph.run(query4).data()
    
    for r in result4:
        if r['intermediate'] and r['head'] and r['tail'] and len(r['tail']) >= 2:
            triples.append({
                "head": r['head'],
                "head_type": r['head_type'],
                "relation_1": "THUỘC_HỌ",
                "intermediate": r['intermediate'],
                "intermediate_type": r['intermediate_type'],
                "relation_2": "THUỘC_HỌ",
                "tail": r['tail'],
                "tail_type": r['tail_type'],
                "pattern": r['pattern']
            })
    
    print(f"   ✓ {len([t for t in triples if t['pattern']=='herb_family_herb'])} triples")
    
    # ============= 5. BÀI_THUỐC → NGUYÊN_LIỆU → CÂY_THUỐC =============
    # Tiềm năng: 1,692 BÀI × 1,318 NGUYÊN LIỆU × 127 LÀ_DƯỢC_LIỆU_TỪ
    # CHÚ Ý: LÀ_DƯỢC_LIỆU_TỪ chỉ có 127 relationships → GIỚ HẠN THẤP
    # Mục tiêu: 200 triples (2%)
    print("\n5️⃣  BÀI_THUỐC → NGUYÊN_LIỆU → CÂY_THUỐC")
    query5 = """
        MATCH (r:BÀI_THUỐC)-[:CHỨA_NGUYÊN_LIỆU]->(n:NGUYÊN_LIỆU)-[:LÀ_DƯỢC_LIỆU_TỪ]->(c:CÂY_THUỐC)
        WHERE r.tên_bài_thuốc IS NOT NULL 
          AND n.tên_nguyên_liệu IS NOT NULL
          AND c.tên_chính IS NOT NULL
        WITH r, n, collect(DISTINCT c.tên_chính) as herbs
        WHERE size(herbs) >= 1
        RETURN 
            r.tên_bài_thuốc as head,
            'BÀI_THUỐC' as head_type,
            n.tên_nguyên_liệu as intermediate,
            'NGUYÊN_LIỆU' as intermediate_type,
            herbs[0..5] as tail,
            'CÂY_THUỐC' as tail_type,
            'remedy_ingredient_herb' as pattern
        LIMIT 300
    """
    result5 = graph.run(query5).data()
    
    for r in result5:
        if r['intermediate'] and r['head'] and r['tail'] and len(r['tail']) >= 1:
            triples.append({
                "head": r['head'],
                "head_type": r['head_type'],
                "relation_1": "CHỨA_NGUYÊN_LIỆU",
                "intermediate": r['intermediate'],
                "intermediate_type": r['intermediate_type'],
                "relation_2": "LÀ_DƯỢC_LIỆU_TỪ",
                "tail": r['tail'],
                "tail_type": r['tail_type'],
                "pattern": r['pattern']
            })
    
    print(f"   ✓ {len([t for t in triples if t['pattern']=='remedy_ingredient_herb'])} triples")
    
    # ============= 6. BỆNH → TRIỆU_CHỨNG → BÀI_THUỐC =============
    # Tiềm năng: 5,190 BỆNH × 1,224 CÓ_TRIỆU_CHỨNG × 7,755 TRỊ_TRIỆU_CHỨNG
    # Mục tiêu: 1,800 triples (15%)
    print("\n6️⃣  BỆNH → TRIỆU_CHỨNG → BÀI_THUỐC")
    query6 = """
        MATCH (b:BỆNH)-[:CÓ_TRIỆU_CHỨNG]->(t:TRIỆU_CHỨNG)<-[:TRỊ_TRIỆU_CHỨNG]-(r:BÀI_THUỐC)
        WHERE b.tên_bệnh IS NOT NULL 
          AND t.mô_tả IS NOT NULL
          AND r.tên_bài_thuốc IS NOT NULL
        WITH b, t, collect(DISTINCT r.tên_bài_thuốc) as remedies
        WHERE size(remedies) >= 2
        RETURN 
            b.tên_bệnh as head,
            'BỆNH' as head_type,
            t.mô_tả as intermediate,
            'TRIỆU_CHỨNG' as intermediate_type,
            remedies[0..5] as tail,
            'BÀI_THUỐC' as tail_type,
            'disease_symptom_remedy' as pattern
        LIMIT 2200
    """
    result6 = graph.run(query6).data()
    
    for r in result6:
        if r['intermediate'] and r['head'] and r['tail'] and len(r['tail']) >= 2:
            triples.append({
                "head": r['head'],
                "head_type": r['head_type'],
                "relation_1": "CÓ_TRIỆU_CHỨNG",
                "intermediate": r['intermediate'],
                "intermediate_type": r['intermediate_type'],
                "relation_2": "TRỊ_TRIỆU_CHỨNG",
                "tail": r['tail'],
                "tail_type": r['tail_type'],
                "pattern": r['pattern']
            })
    
    print(f"   ✓ {len([t for t in triples if t['pattern']=='disease_symptom_remedy'])} triples")
    
    # ============= 7. BÀI_THUỐC → CÔNG_HIỆU → BÀI_KHÁC =============
    # Tiềm năng: 1,692 BÀI × 4,109 CÓ_CÔNG_HIỆU × 1,692 BÀI (cùng công hiệu)
    # Mục tiêu: 1,500 triples (12%)
    print("\n7️⃣  BÀI_THUỐC → CÔNG_HIỆU → BÀI_KHÁC")
    query7 = """
        MATCH (r1:BÀI_THUỐC)-[:CÓ_CÔNG_HIỆU]->(ch:CÔNG_HIỆU)<-[:CÓ_CÔNG_HIỆU]-(r2:BÀI_THUỐC)
        WHERE r1.tên_bài_thuốc <> r2.tên_bài_thuốc
          AND r1.tên_bài_thuốc IS NOT NULL 
          AND ch.tên_công_hiệu IS NOT NULL
        WITH r1, ch, collect(DISTINCT r2.tên_bài_thuốc) as other_remedies
        WHERE size(other_remedies) >= 2
        RETURN 
            r1.tên_bài_thuốc as head,
            'BÀI_THUỐC' as head_type,
            ch.tên_công_hiệu as intermediate,
            'CÔNG_HIỆU' as intermediate_type,
            other_remedies[0..5] as tail,
            'BÀI_THUỐC' as tail_type,
            'remedy_effect_remedy' as pattern
        LIMIT 1800
    """
    result7 = graph.run(query7).data()
    
    for r in result7:
        if r['intermediate'] and r['head'] and r['tail'] and len(r['tail']) >= 2:
            triples.append({
                "head": r['head'],
                "head_type": r['head_type'],
                "relation_1": "CÓ_CÔNG_HIỆU",
                "intermediate": r['intermediate'],
                "intermediate_type": r['intermediate_type'],
                "relation_2": "CÓ_CÔNG_HIỆU",
                "tail": r['tail'],
                "tail_type": r['tail_type'],
                "pattern": r['pattern']
            })
    
    print(f"   ✓ {len([t for t in triples if t['pattern']=='remedy_effect_remedy'])} triples")
    
    # ============= 8. BỆNH → TRIỆU_CHỨNG → CÂY_THUỐC =============
    # Tiềm năng: 5,190 BỆNH × 1,224 CÓ_TRIỆU_CHỨNG × 21,625 ĐIỀU_TRỊ
    # Mục tiêu: 2,700 triples (22%)
    print("\n8️⃣  BỆNH → TRIỆU_CHỨNG → CÂY_THUỐC")
    query8 = """
        MATCH (b:BỆNH)-[:CÓ_TRIỆU_CHỨNG]->(t:TRIỆU_CHỨNG)
        MATCH (b)<-[:ĐIỀU_TRỊ]-(c:CÂY_THUỐC)
        WHERE b.tên_bệnh IS NOT NULL 
          AND t.mô_tả IS NOT NULL
          AND c.tên_chính IS NOT NULL
        WITH b, t, collect(DISTINCT c.tên_chính) as herbs
        WHERE size(herbs) >= 2
        RETURN 
            b.tên_bệnh as head,
            'BỆNH' as head_type,
            t.mô_tả as intermediate,
            'TRIỆU_CHỨNG' as intermediate_type,
            herbs[0..6] as tail,
            'CÂY_THUỐC' as tail_type,
            'disease_symptom_herb' as pattern
        LIMIT 3000
    """
    result8 = graph.run(query8).data()
    
    for r in result8:
        if r['intermediate'] and r['head'] and r['tail'] and len(r['tail']) >= 2:
            triples.append({
                "head": r['head'],
                "head_type": r['head_type'],
                "relation_1": "CÓ_TRIỆU_CHỨNG",
                "intermediate": r['intermediate'],
                "intermediate_type": r['intermediate_type'],
                "relation_2": "ĐIỀU_TRỊ",
                "tail": r['tail'],
                "tail_type": r['tail_type'],
                "pattern": r['pattern']
            })
    
    print(f"   ✓ {len([t for t in triples if t['pattern']=='disease_symptom_herb'])} triples")
    
    print("\n" + "=" * 60)
    print(f"✅ TỔNG: {len(triples)} triples (MỤC TIÊU: 12,000+)")
    print("=" * 60)
    
    return triples


if __name__ == "__main__":
    triples = extract_2hop_triples()
    
    # Lưu file
    save_json(triples, '../../data/benchmark/dongyi_2hop_triples.json')
    print("\n✅ Đã lưu: dongyi_2hop_triples.json")
    
    # In thống kê
    from collections import Counter
    pattern_dist = Counter([t['pattern'] for t in triples])
    
    print("\n📊 Phân bố theo pattern:")
    for pattern, count in sorted(pattern_dist.items(), key=lambda x: -x[1]):
        percentage = (count / len(triples)) * 100
        print(f"   - {pattern}: {count} ({percentage:.1f}%)")
    
    # In ví dụ
    print("\n📋 VÍ DỤ TRIPLES:")
    for i, triple in enumerate(triples[:3], 1):
        print(f"\nTriple {i}:")
        print(f"   Head: {triple['head']} ({triple['head_type']})")
        print(f"   → {triple['relation_1']} →")
        print(f"   Intermediate: {triple['intermediate']} ({triple['intermediate_type']})")
        print(f"   → {triple['relation_2']} →")
        print(f"   Tail: {triple['tail']}")
        print(f"   Pattern: {triple['pattern']}")
from py2neo import Graph
import json
import random
from utils import save_json

# ============= NEO4J CONNECTION =============
NEO4J_URI = "neo4j://localhost:7687"
NEO4J_USERNAME = "neo4j"
NEO4J_PASSWORD = "huy1552004"

graph = Graph(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD), name="dongyi")

# ============= QUERY TEMPLATES - FOCUS ON CÂY THUỐC =============
QUERY_TEMPLATES = {
    # ========== CÂY THUỐC (Nhiều câu hỏi) ==========
    
    # 1. CÂY THUỐC → HỌ THỰC VẬT
    "herb_to_family": {
        "query": """
            MATCH (c:CÂY_THUỐC {tên_chính: $entity})-[:THUỘC_HỌ]->(h:HỌ_THỰC_VẬT)
            RETURN h.tên_họ as answer
        """,
        "question_templates": [
            "Cây {entity} thuộc họ thực vật nào?",
            "{entity} là cây thuộc họ gì?",
            "Họ thực vật của {entity} là gì?"
        ],
        "relation": "THUỘC_HỌ"
    },
    
    # 2. CÂY THUỐC → BỘ PHẬN DÙNG
    "herb_to_parts": {
        "query": """
            MATCH (c:CÂY_THUỐC {tên_chính: $entity})-[:SỬ_DỤNG_BỘ_PHẬN]->(b:BỘ_PHẬN_DÙNG)
            RETURN b.tên_bộ_phận as answer
        """,
        "question_templates": [
            "Cây {entity} sử dụng bộ phận nào?",
            "{entity} dùng phần nào của cây?",
            "Bộ phận dùng của {entity} là gì?",
            "Phần nào của cây {entity} được dùng làm thuốc?"
        ],
        "relation": "SỬ_DỤNG_BỘ_PHẬN"
    },
    
    # 3. CÂY THUỐC → TÊN KHÁC
    "herb_to_aliases": {
        "query": """
            MATCH (c:CÂY_THUỐC {tên_chính: $entity})-[:CÒN_GỌI_LÀ]->(t:TÊN_KHÁC)
            RETURN t.tên as answer
        """,
        "question_templates": [
            "Cây {entity} còn gọi là gì?",
            "{entity} có tên gọi khác là gì?",
            "Tên khác của {entity} là gì?",
            "Người ta còn gọi {entity} là gì?"
        ],
        "relation": "CÒN_GỌI_LÀ"
    },
    
    # 4. CÂY THUỐC → TÍNH VỊ TÁC DỤNG (từ properties)
    "herb_properties": {
        "query": """
            MATCH (c:CÂY_THUỐC {tên_chính: $entity})
            WHERE c.tính_vị_tác_dụng IS NOT NULL AND c.tính_vị_tác_dụng <> ''
            RETURN c.tính_vị_tác_dụng as answer
        """,
        "question_templates": [
            "Cây {entity} có tính vị tác dụng như thế nào?",
            "{entity} có tính vị gì?",
            "Tính vị của {entity} là gì?",
            "Cây {entity} có tác dụng gì?"
        ],
        "relation": "TÍNH_VỊ_TÁC_DỤNG"
    },
    
    # 5. CÂY THUỐC → CÔNG DỤNG (từ properties)
    "herb_uses": {
        "query": """
            MATCH (c:CÂY_THUỐC {tên_chính: $entity})
            WHERE c.công_dụng IS NOT NULL AND c.công_dụng <> ''
            RETURN c.công_dụng as answer
        """,
        "question_templates": [
            "Cây {entity} có công dụng gì?",
            "{entity} dùng để chữa bệnh gì?",
            "Công dụng của {entity} là gì?",
            "Cây {entity} chữa được bệnh gì?"
        ],
        "relation": "CÔNG_DỤNG"
    },
    
    # 6. CÂY THUỐC → LIỀU DÙNG (từ properties)
    "herb_dosage": {
        "query": """
            MATCH (c:CÂY_THUỐC {tên_chính: $entity})
            WHERE c.liều_dùng IS NOT NULL AND c.liều_dùng <> ''
            RETURN c.liều_dùng as answer
        """,
        "question_templates": [
            "Liều dùng của cây {entity} là bao nhiêu?",
            "{entity} dùng liều lượng như thế nào?",
            "Nên dùng bao nhiêu {entity}?",
            "Liều lượng thích hợp cho {entity} là gì?"
        ],
        "relation": "LIỀU_DÙNG"
    },
    
    # 7. CÂY THUỐC → NƠI SỐNG (từ properties)
    "herb_habitat": {
        "query": """
            MATCH (c:CÂY_THUỐC {tên_chính: $entity})
            WHERE c.nơi_sống_thu_hái IS NOT NULL AND c.nơi_sống_thu_hái <> ''
            RETURN c.nơi_sống_thu_hái as answer
        """,
        "question_templates": [
            "{entity} sống ở đâu?",
            "Cây {entity} mọc ở vùng nào?",
            "Nơi sống của {entity} là đâu?",
            "{entity} được thu hái ở đâu?"
        ],
        "relation": "NƠI_SỐNG_THU_HÁI"
    },
    
    # 8. CÂY THUỐC → THÀNH PHẦN HÓA HỌC (từ properties)
    "herb_chemistry": {
        "query": """
            MATCH (c:CÂY_THUỐC {tên_chính: $entity})
            WHERE c.thành_phần_hóa_học IS NOT NULL AND c.thành_phần_hóa_học <> ''
            RETURN c.thành_phần_hóa_học as answer
        """,
        "question_templates": [
            "{entity} chứa thành phần hóa học gì?",
            "Thành phần hóa học của {entity} là gì?",
            "Cây {entity} có chứa chất gì?",
            "{entity} gồm những hợp chất nào?"
        ],
        "relation": "THÀNH_PHẦN_HÓA_HỌC"
    },

    "herb_to_disease": {
        "query": """
            MATCH (c:CÂY_THUỐC {tên_chính: $entity})-[:ĐIỀU_TRỊ]->(b:BỆNH)
            RETURN b.tên_bệnh as answer
        """,
        "question_templates": [
            "Cây {entity} dùng để điều trị bệnh gì?",
            "Cây thuốc {entity} chữa được bệnh gì?",
            "Cây thuốc {entity} điều trị bệnh nào?"
        ],
        "relation": "ĐIỀU_TRỊ"
    },
    
    # ========== BÀI THUỐC (Ít câu hỏi hơn) ==========
    
    # 9. BÀI THUỐC → BỆNH
    "remedy_to_disease": {
        "query": """
            MATCH (r:BÀI_THUỐC {tên_bài_thuốc: $entity})-[:ĐIỀU_TRỊ]->(d:BỆNH)
            RETURN d.tên_bệnh as answer
        """,
        "question_templates": [
            "Bài thuốc {entity} điều trị bệnh gì?",
            "Bài thuốc {entity} chữa bệnh gì?"
        ],
        "relation": "ĐIỀU_TRỊ"
    },
    
    # 10. BÀI THUỐC → NGUYÊN LIỆU
    "remedy_to_ingredients": {
        "query": """
            MATCH (r:BÀI_THUỐC {tên_bài_thuốc: $entity})-[:CHỨA_NGUYÊN_LIỆU]->(n:NGUYÊN_LIỆU)
            RETURN n.tên_nguyên_liệu as answer
        """,
        "question_templates": [
            "Bài thuốc {entity} gồm những nguyên liệu nào?",
            "{entity} chứa nguyên liệu gì?"
        ],
        "relation": "CHỨA_NGUYÊN_LIỆU"
    },
    
    # 11. BÀI THUỐC → CÔNG HIỆU
    "remedy_to_effects": {
        "query": """
            MATCH (r:BÀI_THUỐC {tên_bài_thuốc: $entity})-[:CÓ_CÔNG_HIỆU]->(c:CÔNG_HIỆU)
            RETURN c.tên_công_hiệu as answer
        """,
        "question_templates": [
            "Bài thuốc {entity} có công hiệu gì?"
        ],
        "relation": "CÓ_CÔNG_HIỆU"
    },
    
    # ========== REVERSE QUERIES (Tăng đa dạng) ==========
    
    # 12. HỌ THỰC VẬT → CÂY THUỐC
    "family_to_herbs": {
        "query": """
            MATCH (h:HỌ_THỰC_VẬT {tên_họ: $entity})<-[:THUỘC_HỌ]-(c:CÂY_THUỐC)
            RETURN c.tên_chính as answer
        """,
        "question_templates": [
            "Họ {entity} có những cây thuốc nào?",
            "Cây thuốc nào thuộc họ {entity}?"
        ],
        "relation": "THUỘC_HỌ"
    },
    
    # 13. NGUYÊN LIỆU → CÂY THUỐC
    "ingredient_to_herb": {
        "query": """
            MATCH (n:NGUYÊN_LIỆU {tên_nguyên_liệu: $entity})-[:LÀ_DƯỢC_LIỆU_TỪ]->(c:CÂY_THUỐC)
            RETURN c.tên_chính as answer
        """,
        "question_templates": [
            "Nguyên liệu {entity} lấy từ cây nào?",
            "{entity} là dược liệu từ cây gì?"
        ],
        "relation": "LÀ_DƯỢC_LIỆU_TỪ"
    }
}

# ============= SAMPLING STRATEGY =============
SAMPLING_CONFIG = {
    "CÂY_THUỐC": {
        "max_entities": 1500,      
        "questions_per_entity": 10 
    },
    "BÀI_THUỐC": {
        "max_entities": 300,     
        "questions_per_entity": 5
    },
    "HỌ_THỰC_VẬT": {
        "max_entities": 500,
        "questions_per_entity": 2
    },
    "NGUYÊN_LIỆU": {
        "max_entities": 500,
        "questions_per_entity": 2
    }
}

# ============= HELPER FUNCTIONS =============
def get_entities_by_label(label, property_name, max_entities=100):
    """Lấy danh sách entities theo label"""
    query = f"""
        MATCH (n:{label})
        WITH n, COUNT {{ (n)--() }} AS rel_count
        WHERE rel_count >= 1
        RETURN n.{property_name} as entity
        LIMIT {max_entities}
    """
    result = graph.run(query).data()
    return [r['entity'] for r in result if r['entity']]

# ============= TẠO DATASET =============
def create_1hop_dataset():
    """Tạo dataset 1-hop với FOCUS vào CÂY THUỐC"""
    dataset = []
    
    print("=" * 60)
    print("TẠO DATASET 1-HOP - FOCUS CÂY THUỐC")
    print("=" * 60)
    
    # Mapping entity type với query templates
    entity_to_templates = {
        "CÂY_THUỐC": [
            "herb_to_family", "herb_to_parts", "herb_to_aliases",
            "herb_properties", "herb_uses", "herb_dosage",
            "herb_habitat", "herb_chemistry",
            "herb_to_disease"
        ],
        "BÀI_THUỐC": [
            "remedy_to_disease", "remedy_to_ingredients", "remedy_to_effects"
        ],
        "HỌ_THỰC_VẬT": ["family_to_herbs"],
        "NGUYÊN_LIỆU": ["ingredient_to_herb"]
    }
    
    # Lấy entities
    entities_map = {}
    for entity_type in entity_to_templates.keys():
        config = SAMPLING_CONFIG.get(entity_type, {"max_entities": 50})
        
        property_map = {
            "CÂY_THUỐC": "tên_chính",
            "BÀI_THUỐC": "tên_bài_thuốc",
            "HỌ_THỰC_VẬT": "tên_họ",
            "NGUYÊN_LIỆU": "tên_nguyên_liệu"
        }
        
        entities_map[entity_type] = get_entities_by_label(
            entity_type, 
            property_map[entity_type],
            config["max_entities"]
        )
    print("\nSố lượng entities:")
    for label, entities in entities_map.items():
        print(f"   - {label}: {len(entities)}")
    
    # Tạo questions với sampling
    print("\nĐang tạo questions...")
    
    for entity_type, template_names in entity_to_templates.items():
        entities = entities_map.get(entity_type, [])
        config = SAMPLING_CONFIG.get(entity_type, {"questions_per_entity": 2})
        max_questions = config["questions_per_entity"]
        
        for entity in entities:
            questions_created = 0
            
            for template_name in template_names:
                if questions_created >= max_questions:
                    break
                
                template = QUERY_TEMPLATES[template_name]
                
                # Query để lấy answers
                result = graph.run(
                    template["query"], 
                    entity=entity
                ).data()
                
                if result:
                    answers = [r['answer'] for r in result if r['answer']]
                    
                    if answers:
                        # Random chọn 1 question template
                        question_template = random.choice(template["question_templates"])
                        question = question_template.format(entity=entity)
                        
                        dataset.append({
                            "question": question,
                            "answers": answers if isinstance(answers, list) else [answers],
                            "entity_type": entity_type,
                            "relation": template["relation"]
                        })
                        
                        questions_created += 1
    
    print(f"\n✓ Tạo được {len(dataset)} questions")
    
    # Shuffle và phân chia train/test
    random.shuffle(dataset)
    split_idx = int(len(dataset) * 0.8)
    
    train_data = dataset[:split_idx]
    test_data = dataset[split_idx:]
    
    # Thống kê phân bố
    from collections import Counter
    train_dist = Counter([q['entity_type'] for q in train_data])
    
    # Thêm metadata
    final_dataset = {
        "metadata": {
            "total_questions": len(dataset),
            "train_size": len(train_data),
            "test_size": len(test_data),
            "distribution": dict(train_dist),
            "focus": "CÂY_THUỐC",
            "relations": list(set([q['relation'] for q in dataset]))
        },
        "train": train_data,
        "test": test_data
    }
    
    return final_dataset

# ============= THỐNG KÊ =============
def print_statistics(dataset):
    """In thống kê dataset"""
    print("\n" + "=" * 60)
    print("THỐNG KÊ DATASET")
    print("=" * 60)
    
    metadata = dataset['metadata']
    print(f"\nTổng quan:")
    print(f"   - Tổng số questions: {metadata['total_questions']}")
    print(f"   - Train set: {metadata['train_size']}")
    print(f"   - Test set: {metadata['test_size']}")
    print(f"   - Focus: {metadata['focus']}")
    
    print(f"\nPhân bố theo entity type:")
    for entity_type, count in metadata['distribution'].items():
        percentage = (count / metadata['train_size']) * 100
        print(f"   - {entity_type}: {count} ({percentage:.1f}%)")
    
    print(f"\nRelations ({len(metadata['relations'])}):")
    for rel in sorted(metadata['relations']):
        print(f"   - {rel}")

# ============= MAIN =============
if __name__ == "__main__":
    # Tạo dataset 1-hop
    dataset = create_1hop_dataset()
    output_file = '../../data/benchmark/1hop.json'
    save_json(dataset, output_file)
    print(f"\nĐã lưu dataset vào: {output_file}")
    print_statistics(dataset)

    # Tạo file chỉ gồm question, answers, entity_type
    simple_questions = []
    for q in dataset['train'] + dataset['test']:
        answer = q['answers']
        # Nếu chỉ có 1 đáp án, lấy ra string
        if isinstance(answer, list) and len(answer) == 1:
            answer = answer[0]
        simple_questions.append({
            "question": q['question'],
            "answer": answer,
            "question_type": q['relation']  # Lấy từ trường relation
        })

    # Lưu ra file mới
    with open('../../data/benchmark/1hop.json', 'w', encoding='utf-8') as f:
        json.dump(simple_questions, f, ensure_ascii=False, indent=2)
    print("\nĐã lưu file: 1hop_questions_only.json (chỉ gồm câu hỏi, đáp án, question_type)")
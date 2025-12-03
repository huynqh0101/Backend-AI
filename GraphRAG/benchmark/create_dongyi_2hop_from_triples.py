from utils import read_json, save_json
from openai import OpenAI
from dotenv import load_dotenv
import os
import re
import json
from tqdm import tqdm

load_dotenv()

# ============= LLAMA CLIENT =============
BASE_URL = "https://mkp-api.fptcloud.com"
API_KEY = os.getenv("FPT_API_KEY")
MODEL_NAME = "Llama-3.3-70B-Instruct"

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

# ============= QUESTION TEMPLATES - SỬA "THÌ" → "VÀ" =============
QUESTION_TEMPLATES = {
    # 1. TRIỆU CHỨNG → BỆNH → CÂY THUỐC
    # Cho: Triệu chứng → Hỏi: Bệnh gì? Dùng cây gì?
    "symptom_disease_herb": "Có triệu chứng {head} là bệnh gì và dùng cây thuốc nào chữa?",
    
    # 2. TRIỆU CHỨNG → BỆNH → BÀI THUỐC
    # Cho: Triệu chứng → Hỏi: Bệnh gì? Dùng bài gì?
    "symptom_disease_remedy": "Có triệu chứng {head} là bệnh gì và dùng bài thuốc nào?",
    
    # 3. BỆNH → BÀI THUỐC → NGUYÊN LIỆU
    # Cho: Bệnh → Hỏi: Dùng bài gì? Cần nguyên liệu gì?
    "disease_remedy_ingredients": "Để chữa bệnh {head}, dùng bài thuốc nào và cần nguyên liệu gì?",
    
    # 4. CÂY → HỌ → CÂY KHÁC
    # Cho: Cây → Hỏi: Thuộc họ nào? Cây nào khác cùng họ?
    "herb_family_herb": "Cây {head} thuộc họ nào và còn cây nào khác cùng họ?",
    
    # 5. BÀI THUỐC → NGUYÊN LIỆU → CÂY THUỐC
    # Cho: Bài thuốc → Hỏi: Chứa nguyên liệu gì? Lấy từ cây nào?
    "remedy_ingredient_herb": "Bài thuốc {head} chứa nguyên liệu gì và lấy từ cây thuốc nào?",
    
    # 6. BỆNH → TRIỆU CHỨNG → BÀI THUỐC
    # Cho: Bệnh → Hỏi: Có triệu chứng gì? Dùng bài gì chữa?
    "disease_symptom_remedy": "Bệnh {head} có triệu chứng gì và dùng bài thuốc nào để chữa?",
    
    # 7. BÀI THUỐC → CÔNG HIỆU → BÀI KHÁC
    # Cho: Bài thuốc → Hỏi: Có công hiệu gì? Bài nào khác cũng có công hiệu này?
    "remedy_effect_remedy": "Bài thuốc {head} có công hiệu gì và bài thuốc nào khác cũng có công hiệu tương tự?",
    
    # 8. BỆNH → TRIỆU CHỨNG → CÂY THUỐC
    # Cho: Bệnh → Hỏi: Có triệu chứng gì? Dùng cây gì chữa?
    "disease_symptom_herb": "Bệnh {head} có triệu chứng gì và dùng cây thuốc nào để chữa?",
}


def paraphrase_with_llama(base_question, head, intermediate, pattern):
    """
    Paraphrase câu hỏi - KHÔNG DÙNG NGOẶC VUÔNG
    """
    # ✅ Tạo PROMPT phù hợp với từng pattern
    if pattern in ["symptom_disease_herb", "symptom_disease_remedy"]:
        critical_rules = """CRITICAL RULES:
1. Keep entities WITHOUT brackets (just plain text)
2. MUST keep BOTH parts:
   - Part 1: Ask about DISEASE using "triệu chứng của bệnh gì"
   - Part 2: Ask about HERB/REMEDY
3. First entity is a SYMPTOM, NOT a disease
4. Always use "triệu chứng của bệnh" or "là triệu chứng của bệnh nào"
5. NEVER use "là bệnh gì" alone"""
        
        examples = """EXAMPLES:
Input: "Có triệu chứng Sốt cao thì là triệu chứng của bệnh gì và dùng cây thuốc nào để chữa?"
Output: {"question": "Sốt cao là triệu chứng của bệnh gì và dùng cây thuốc nào chữa?"}

Input: "Có triệu chứng Đau đầu thì là triệu chứng của bệnh gì và dùng bài thuốc nào?"
Output: {"question": "Đau đầu là triệu chứng của bệnh nào và dùng bài thuốc gì?"}"""
    
    elif pattern in ["disease_symptom_herb", "disease_symptom_remedy"]:
        critical_rules = """CRITICAL RULES:
1. Keep entities WITHOUT brackets
2. MUST keep BOTH parts:
   - Part 1: Ask about SYMPTOM (có triệu chứng gì)
   - Part 2: Ask about HERB/REMEDY (dùng cây/bài thuốc nào)
3. First entity is a DISEASE
4. Second entity is a SYMPTOM
5. Use "có triệu chứng" or "biểu hiện" """
        
        examples = """EXAMPLES:
Input: "Bệnh Cảm lạnh có triệu chứng Sốt và dùng cây thuốc nào để chữa?"
Output: {"question": "Bệnh Cảm lạnh có triệu chứng Sốt thì dùng cây gì chữa?"}

Input: "Bệnh Cao huyết áp có triệu chứng Hoa mắt và dùng bài thuốc nào để chữa?"
Output: {"question": "Bệnh Cao huyết áp biểu hiện Hoa mắt thì dùng bài thuốc nào?"}"""
    
    elif pattern == "disease_remedy_ingredients":
        critical_rules = """CRITICAL RULES:
1. Keep entities WITHOUT brackets
2. MUST keep BOTH parts:
   - Part 1: Treatment purpose (để chữa/điều trị)
   - Part 2: Ask about INGREDIENTS (cần nguyên liệu gì)
3. First entity is a DISEASE
4. Second entity is a REMEDY"""
        
        examples = """EXAMPLES:
Input: "Để chữa bệnh Cảm lạnh, bài thuốc Mạch Môn Đông Thang cần nguyên liệu gì?"
Output: {"question": "Chữa Cảm lạnh bằng bài Mạch Môn Đông Thang cần nguyên liệu nào?"}"""
    
    elif pattern == "remedy_ingredient_herb":
        critical_rules = """CRITICAL RULES:
1. Keep entities WITHOUT brackets
2. MUST keep BOTH parts:
   - Part 1: Remedy contains ingredient (chứa nguyên liệu)
   - Part 2: Ask about SOURCE HERB (lấy từ cây nào)
3. First entity is a REMEDY
4. Second entity is an INGREDIENT"""
        
        examples = """EXAMPLES:
Input: "Bài thuốc Thanh Nhiệt chứa nguyên liệu Cam thảo lấy từ cây thuốc nào?"
Output: {"question": "Bài Thanh Nhiệt có nguyên liệu Cam thảo từ cây gì?"}"""
    
    elif pattern == "remedy_effect_remedy":
        critical_rules = """CRITICAL RULES:
1. Keep entities WITHOUT brackets
2. MUST ask about OTHER REMEDIES with same effect
3. First entity is a REMEDY
4. Second entity is an EFFECT (công hiệu)"""
        
        examples = """EXAMPLES:
Input: "Bài thuốc X có công hiệu Thanh nhiệt, bài thuốc nào khác cũng có công hiệu này?"
Output: {"question": "Bài X có công hiệu Thanh nhiệt, bài nào khác cũng có?"}"""
    
    elif pattern == "herb_family_herb":
        critical_rules = """CRITICAL RULES:
1. Keep entities WITHOUT brackets
2. MUST ask about OTHER HERBS in same family
3. First entity is an HERB
4. Second entity is a PLANT FAMILY"""
        
        examples = """EXAMPLES:
Input: "Cây Gừng thuộc họ Họ Gừng, còn cây nào khác cùng họ?"
Output: {"question": "Ngoài Gừng, cây nào thuộc Họ Gừng?"}"""
    
    else:
        critical_rules = "Keep entities without brackets and both parts of the question."
        examples = ""

    prompt = f"""You are an expert in creating natural medical questions in Vietnamese.

TASK: Paraphrase the following question to make it more natural while keeping ALL key information.

ORIGINAL QUESTION: {base_question}

{critical_rules}

GENERAL RULES:
- DO NOT use brackets [] around entities
- Question length < 30 words
- Use natural Vietnamese speaking style
- Return ONLY JSON format: {{"question": "..."}}

{examples}

NOW PARAPHRASE THIS:
{base_question}

RETURN ONLY JSON, NO EXPLANATION."""

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system", 
                    "content": "You are an expert in creating natural medical questions. Keep ALL parts of 2-hop questions. DO NOT use brackets []."
                },
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=200
        )
        
        raw_content = response.choices[0].message.content.strip()
        
        # Loại bỏ <think> tags
        clean_content = re.sub(r'<think>.*?</think>', '', raw_content, flags=re.DOTALL).strip()
        
        # Extract JSON
        match = re.search(r'\{.*\}', clean_content, re.DOTALL)
        if match:
            result = json.loads(match.group(0))
            
            if "question" in result and result["question"]:
                question = result["question"].strip()
                
                # ✅ VALIDATION theo pattern
                if pattern in ["symptom_disease_herb", "symptom_disease_remedy"]:
                    # Phải có "triệu chứng của bệnh"
                    has_symptom_phrase = bool(re.search(
                        r'(triệu\s+chứng\s+(của\s+)?bệnh|là\s+triệu\s+chứng|có\s+triệu\s+chứng)', 
                        question, 
                        re.IGNORECASE
                    ))
                    
                    if not has_symptom_phrase:
                        print(f"⚠️  Thiếu 'triệu chứng của bệnh': {question}")
                        return None
                    
                    # KHÔNG được dùng "là bệnh gì" ở đầu
                    if re.search(r'^.*\s+là\s+bệnh\s+gì', question, re.IGNORECASE):
                        print(f"⚠️  SAI cấu trúc (là bệnh gì): {question}")
                        return None
                
                # ✅ BỎ VALIDATION YES/NO
                # yes_no_patterns = [
                #     r'\s+không\?$', r'\s+chứ\?$', r'\s+à\?$',
                #     r'\s+được\s+không\?$', r'^có\s+phải'
                # ]
                # if any(re.search(p, question, re.IGNORECASE) for p in yes_no_patterns):
                #     print(f"⚠️  Câu YES/NO: {question}")
                #     return None
                
                # Kiểm tra độ dài
                if len(question.split()) > 35:
                    print(f"⚠️  Quá dài ({len(question.split())} từ): {question}")
                    return None
                
                return question
            else:
                return None
    
    except json.JSONDecodeError as e:
        print(f"⚠️  JSON parse error: {e}")
        return None
    except Exception as e:
        print(f"⚠️  LLM error: {e}")
        return None
    
    return None


def create_question_from_triple(triple, use_llm=True):
    """
    ✅ Tạo câu hỏi từ triple - KHÔNG DÙNG NGOẶC VUÔNG
    """
    pattern = triple['pattern']
    
    if pattern not in QUESTION_TEMPLATES:
        print(f"⚠️  Unknown pattern: {pattern}")
        return None
    
    head = triple.get('head')
    intermediate = triple.get('intermediate')
    tail = triple.get('tail')
    
    if not head or not intermediate or not tail:
        return None
    
    head = str(head)
    intermediate = str(intermediate)
    
    # Kiểm tra invalid patterns
    invalid_patterns = [
        r'không\s+có\s+thông\s+tin',
        r'bệnh\s+này',
        r'cây\s+này',
        r'thuốc\s+này',
        r'None',
        r'^$'
    ]
    
    for inv_pattern in invalid_patterns:
        if re.search(inv_pattern, head, re.IGNORECASE) or \
           re.search(inv_pattern, intermediate, re.IGNORECASE):
            return None
    
    # Format tail
    if isinstance(tail, list):
        tail_str = ", ".join([str(t) for t in tail if t])
    else:
        tail_str = str(tail)
    
    if len(tail_str) < 5:
        return None
    
    # ✅ FORMAT ANSWER theo 8 pattern
    answer_formats = {
        "symptom_disease_herb": f"Bệnh: {intermediate}. Cây thuốc: {tail_str}",
        "symptom_disease_remedy": f"Bệnh: {intermediate}. Bài thuốc: {tail_str}",
        "disease_remedy_ingredients": f"Bài thuốc: {intermediate}. Nguyên liệu: {tail_str}",
        "herb_family_herb": f"Họ: {intermediate}. Cây khác: {tail_str}",
        "remedy_ingredient_herb": f"Nguyên liệu: {intermediate}. Cây thuốc: {tail_str}",
        "disease_symptom_remedy": f"Triệu chứng: {intermediate}. Bài thuốc: {tail_str}",
        "remedy_effect_remedy": f"Công hiệu: {intermediate}. Bài thuốc khác: {tail_str}",
        "disease_symptom_herb": f"Triệu chứng: {intermediate}. Cây thuốc: {tail_str}",
    }
    
    answer = answer_formats.get(pattern, f"{intermediate}. {tail_str}")
    
    # ✅ Tạo base question - KHÔNG CÓ NGOẶC VUÔNG
    base_question = QUESTION_TEMPLATES[pattern].format(
        head=head,
        intermediate=intermediate
    )
    
    # Paraphrase
    if use_llm:
        final_question = paraphrase_with_llama(base_question, head, intermediate, pattern)
        
        if final_question is None:
            final_question = base_question
    else:
        final_question = base_question
    
    return {
        "question": final_question,
        "answer": answer,
        "question_type": f"2hop_{pattern}",
        "original_question": base_question,
        "intermediate_node": intermediate,
        "entity": head,
        "tail_entities": tail
    }


# ============= MAIN FUNCTIONS =============
def create_questions_from_triples(triples, use_llm=True):
    """
    Tạo câu hỏi từ danh sách triples
    """
    questions = []
    
    print(f"\nĐang tạo câu hỏi từ {len(triples)} triples...")
    
    for triple in tqdm(triples, desc="Creating questions"):
        q = create_question_from_triple(triple, use_llm=use_llm)
        if q:
            questions.append(q)
    
    return questions


def create_simple_format(questions):
    """
    Tạo format đơn giản cho benchmark
    """
    simple_questions = []
    for q in questions:
        simple_questions.append({
            "question": q['question'],
            "answer": q['answer'],
            "question_type": q['question_type']
        })
    return simple_questions


# ============= MAIN =============
if __name__ == "__main__":
    print("=" * 60)
    print("TẠO CÂU HỎI TỪ 8 LOẠI TRIPLES")
    print("=" * 60)
    
    # Đọc triples
    triples = read_json('../../data/benchmark/dongyi_2hop_triples.json')
    print(f"\n✓ Đọc được {len(triples)} triples")
    
    # Thống kê triples
    from collections import Counter
    triple_dist = Counter([t['pattern'] for t in triples])
    print("\n📊 Phân bố triples:")
    for pattern, count in sorted(triple_dist.items(), key=lambda x: -x[1]):
        print(f"   - {pattern}: {count}")
    
    # Tạo câu hỏi
    print("\n" + "=" * 60)
    print("ĐANG TẠO CÂU HỎI...")
    print("=" * 60)
    
    questions = create_questions_from_triples(
        triples, 
        use_llm=True  # Dùng Llama để paraphrase
    )
    
    print(f"\n✓ Tạo được {len(questions)} câu hỏi")
    
    # Lưu full format
    save_json(questions, '../../data/benchmark/dongyi_2hop_questions.json')
    print("✓ Đã lưu: dongyi_2hop_questions.json")
    
    # Lưu simple format
    simple_questions = create_simple_format(questions)
    save_json(simple_questions, '../../data/benchmark/dongyi_2hop_simple.json')
    print("✓ Đã lưu: dongyi_2hop_simple.json")
    
    # Thống kê
    pattern_dist = Counter([q['question_type'] for q in questions])
    
    print("\n" + "=" * 60)
    print("📊 THỐNG KÊ CÂU HỎI")
    print("=" * 60)
    print(f"Tổng số câu hỏi: {len(questions)}")
    print("\nPhân bố theo pattern:")
    for pattern, count in sorted(pattern_dist.items(), key=lambda x: -x[1]):
        percentage = (count / len(questions)) * 100
        print(f"   - {pattern}: {count} ({percentage:.1f}%)")
    
    # Ví dụ từng loại
    print("\n" + "=" * 60)
    print("📋 VÍ DỤ CÂU HỎI (8 LOẠI)")
    print("=" * 60)
    
    for pattern in QUESTION_TEMPLATES.keys():
        example = next((q for q in questions if q['question_type'] == f"2hop_{pattern}"), None)
        if example:
            print(f"\n{pattern.upper()}:")
            print(f"   Q: {example['question']}")
            print(f"   A: {example['answer']}")
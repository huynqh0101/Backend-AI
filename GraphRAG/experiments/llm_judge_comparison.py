import json
import os
import re
from openai import OpenAI
from dotenv import load_dotenv
from tqdm import tqdm
import time

load_dotenv()

# ============= CONFIG =============
BASE_URL = "https://mkp-api.fptcloud.jp"
API_KEY = os.getenv("FPT_API_KEY")
JUDGE_MODEL = "Llama-3.3-70B-Instruct"

client = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=60.0)

# ============= PATHS =============
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
GRAPHRAG_RESULTS = os.path.join(BASE_DIR, 'results/experiment3_2hop_mixed/results.json')
LLAMA_RESULTS = os.path.join(BASE_DIR, 'results/exp_deepseek/results.json')
OUTPUT_FILE = os.path.join(OUTPUT_DIR, 'judge_results.json')

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============= LLM JUDGE PROMPT =============
JUDGE_PROMPT_TEMPLATE = """Bạn là chuyên gia y học cổ truyền, nhiệm vụ đánh giá chất lượng câu trả lời.

**Câu hỏi:** {question}

**Câu trả lời tham khảo (Reference):** {reference}

**Câu trả lời A (GraphRAG):** {answer_graphrag}

**Câu trả lời B (LLM thuần):** {answer_llm}

---

**Tiêu chí đánh giá (thang điểm 1-5):**
1. **Độ chính xác**: Thông tin có đúng với y học cổ truyền không?
2. **Độ đầy đủ**: Trả lời có bao quát các khía cạnh trong câu hỏi không?
3. **Độ cụ thể**: Có đưa ra thông tin chi tiết (tên cây, bệnh, liều dùng...) không?
4. **Tính liên quan**: Có trả lời đúng trọng tâm câu hỏi không?

**Yêu cầu:**
- So sánh 2 câu trả lời A và B
- Chọn câu trả lời TốT HƠN: "A", "B", hoặc "TIE" (ngang nhau)
- Giải thích ngắn gọn lý do (1-2 câu)

**Định dạng trả lời (BẮT BUỘC):**
```
WINNER: [A/B/TIE]
REASON: [Lý do ngắn gọn]
SCORE_A: [1-5]
SCORE_B: [1-5]
```

Trả lời:"""


def clean_answer(text):
    """Làm sạch câu trả lời"""
    if not text:
        return ""
    text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)
    text = re.sub(r'\*([^*]+)\*', r'\1', text)
    text = text.replace('\\n', ' ').replace('\n', ' ')
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def call_judge(question, reference, answer_graphrag, answer_llm, retry=2):
    """Gọi LLM Judge để đánh giá"""
    prompt = JUDGE_PROMPT_TEMPLATE.format(
        question=question,
        reference=reference,
        answer_graphrag=clean_answer(answer_graphrag),
        answer_llm=clean_answer(answer_llm)
    )
    
    for attempt in range(retry):
        try:
            response = client.chat.completions.create(
                model=JUDGE_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,  # Thấp để đánh giá ổn định
                max_tokens=300
            )
            
            result = response.choices[0].message.content.strip()
            tokens = response.usage.total_tokens if hasattr(response, 'usage') else 0
            
            # Parse kết quả
            winner = "UNKNOWN"
            reason = ""
            score_a = 0
            score_b = 0
            
            # Tìm WINNER
            winner_match = re.search(r'WINNER:\s*([ABT][A-Z]*)', result, re.IGNORECASE)
            if winner_match:
                winner = winner_match.group(1).upper()
                if winner.startswith('T'):
                    winner = "TIE"
            
            # Tìm REASON
            reason_match = re.search(r'REASON:\s*(.+?)(?=SCORE_|$)', result, re.DOTALL | re.IGNORECASE)
            if reason_match:
                reason = reason_match.group(1).strip()
            
            # Tìm SCORE_A
            score_a_match = re.search(r'SCORE_A:\s*([0-5])', result, re.IGNORECASE)
            if score_a_match:
                score_a = int(score_a_match.group(1))
            
            # Tìm SCORE_B
            score_b_match = re.search(r'SCORE_B:\s*([0-5])', result, re.IGNORECASE)
            if score_b_match:
                score_b = int(score_b_match.group(1))
            
            return {
                'winner': winner,
                'reason': reason,
                'score_graphrag': score_a,
                'score_llm': score_b,
                'tokens': tokens,
                'raw_response': result
            }
        
        except Exception as e:
            if attempt < retry - 1:
                time.sleep(2)
                continue
            return {
                'winner': 'ERROR',
                'reason': str(e),
                'score_graphrag': 0,
                'score_llm': 0,
                'tokens': 0,
                'raw_response': ''
            }


def load_results():
    """Load kết quả từ 2 experiments"""
    with open(GRAPHRAG_RESULTS, 'r', encoding='utf-8') as f:
        graphrag_data = json.load(f)
    
    with open(LLAMA_RESULTS, 'r', encoding='utf-8') as f:
        llama_data = json.load(f)
    
    # Tạo dict để map theo question
    graphrag_dict = {item['question']: item for item in graphrag_data}
    llama_dict = {item['question']: item for item in llama_data}
    
    # Chỉ lấy những câu có trong cả 2
    common_questions = set(graphrag_dict.keys()) & set(llama_dict.keys())
    
    paired_data = []
    for question in common_questions:
        g_item = graphrag_dict[question]
        l_item = llama_dict[question]
        
        paired_data.append({
            'question': question,
            'reference_answer': g_item.get('reference_answer', ''),
            'graphrag_answer': g_item.get('generated_answer', ''),
            'graphrag_status': g_item.get('status', 'unknown'),
            'llm_answer': l_item.get('generated_answer', ''),
            'question_type': g_item.get('question_type', 'unknown')
        })
    
    return paired_data


def run_evaluation(data, sample_size=None):
    """Chạy đánh giá"""
    if sample_size:
        data = data[:sample_size]
    
    results = []
    total_tokens = 0
    
    graphrag_wins = 0
    llm_wins = 0
    ties = 0
    errors = 0
    
    print(f"🔍 Evaluating {len(data)} question pairs...")
    
    for idx, item in enumerate(tqdm(data, desc="Judging")):
        question = item['question']
        reference = item['reference_answer']
        answer_graphrag = item['graphrag_answer']
        answer_llm = item['llm_answer']
        
        # Gọi judge
        judgment = call_judge(question, reference, answer_graphrag, answer_llm)
        
        # Cập nhật thống kê
        winner = judgment['winner']
        if winner == 'A':
            graphrag_wins += 1
        elif winner == 'B':
            llm_wins += 1
        elif winner == 'TIE':
            ties += 1
        else:
            errors += 1
        
        total_tokens += judgment['tokens']
        
        # Lưu kết quả
        result_entry = {
            'id': idx + 1,
            'question': question,
            'question_type': item['question_type'],
            'reference_answer': reference,
            'graphrag_answer': answer_graphrag,
            'graphrag_status': item['graphrag_status'],
            'llm_answer': answer_llm,
            'judgment': judgment
        }
        
        results.append(result_entry)
        
        # Checkpoint mỗi 50 câu
        if (idx + 1) % 50 == 0:
            save_results(results, graphrag_wins, llm_wins, ties, errors, total_tokens, is_final=False)
        
        time.sleep(0.5)  # Tránh rate limit
    
    # Lưu kết quả cuối cùng
    save_results(results, graphrag_wins, llm_wins, ties, errors, total_tokens, is_final=True)
    
    return results


def save_results(results, graphrag_wins, llm_wins, ties, errors, total_tokens, is_final=False):
    """Lưu kết quả đánh giá"""
    # Lưu chi tiết
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    # Tính toán thống kê
    total = len(results)
    
    # Phân tích theo question_type
    type_stats = {}
    for item in results:
        qtype = item['question_type']
        winner = item['judgment']['winner']
        
        if qtype not in type_stats:
            type_stats[qtype] = {'graphrag': 0, 'llm': 0, 'tie': 0, 'total': 0}
        
        type_stats[qtype]['total'] += 1
        if winner == 'A':
            type_stats[qtype]['graphrag'] += 1
        elif winner == 'B':
            type_stats[qtype]['llm'] += 1
        elif winner == 'TIE':
            type_stats[qtype]['tie'] += 1
    
    # Tính average scores
    avg_score_graphrag = sum(r['judgment']['score_graphrag'] for r in results) / total if total > 0 else 0
    avg_score_llm = sum(r['judgment']['score_llm'] for r in results) / total if total > 0 else 0
    
    summary = {
        "status": "COMPLETED" if is_final else "IN_PROGRESS",
        "judge_model": JUDGE_MODEL,
        "total_evaluated": total,
        "graphrag_wins": graphrag_wins,
        "llm_wins": llm_wins,
        "ties": ties,
        "errors": errors,
        "graphrag_win_rate": round(graphrag_wins / total * 100, 2) if total > 0 else 0,
        "llm_win_rate": round(llm_wins / total * 100, 2) if total > 0 else 0,
        "tie_rate": round(ties / total * 100, 2) if total > 0 else 0,
        "avg_score_graphrag": round(avg_score_graphrag, 2),
        "avg_score_llm": round(avg_score_llm, 2),
        "total_tokens": total_tokens,
        "type_breakdown": type_stats
    }
    
    summary_file = os.path.join(OUTPUT_DIR, 'summary.json')
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    
    if is_final:
        print(f"\n{'='*60}")
        print(f"🏆 EVALUATION RESULTS")
        print(f"{'='*60}")
        print(f"Total evaluated: {total}")
        print(f"\n📊 Win Rate:")
        print(f"   GraphRAG wins: {graphrag_wins} ({summary['graphrag_win_rate']}%)")
        print(f"   LLM wins: {llm_wins} ({summary['llm_win_rate']}%)")
        print(f"   Ties: {ties} ({summary['tie_rate']}%)")
        print(f"\n⭐ Average Scores (1-5):")
        print(f"   GraphRAG: {avg_score_graphrag:.2f}")
        print(f"   LLM: {avg_score_llm:.2f}")
        print(f"\n💰 Total tokens: {total_tokens:,}")
        print(f"\n📁 Results saved to: {OUTPUT_DIR}")
        print(f"{'='*60}")


def main():
    if not os.path.exists(GRAPHRAG_RESULTS):
        print(f"❌ GraphRAG results not found: {GRAPHRAG_RESULTS}")
        return
    
    if not os.path.exists(LLAMA_RESULTS):
        print(f"❌ LLM results not found: {LLAMA_RESULTS}")
        return
    
    print("📥 Loading results...")
    paired_data = load_results()
    
    print(f"✅ Loaded {len(paired_data)} question pairs")
    
    # ✅ TEST VỚI 10 CÂU TRƯỚC
    print("\n⚠️  Running TEST mode with 10 samples...")
    run_evaluation(paired_data, sample_size=10)  # ← THÊM DÒNG NÀY

if __name__ == "__main__":
    main()
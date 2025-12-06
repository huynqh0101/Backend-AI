import json
import os
import re
from openai import OpenAI
from dotenv import load_dotenv
from tqdm import tqdm
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

load_dotenv()

# ============= CONFIG =============
BASE_URL = "https://mkp-api.fptcloud.jp"
API_KEY = "sk-83FNXHyBMxzX-_4MgdNoyg"
JUDGE_MODEL = "Llama-3.3-70B-Instruct"

client = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=60.0)

# ============= PATHS =============
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Đúng thứ tự: GraphRAG là A, LLM là B
LLAMA_RESULTS = os.path.join(BASE_DIR, "results", "exp_deepseek", "results_2hop.json")
GRAPHRAG_RESULTS = os.path.join(BASE_DIR, "results", "experiment3_2hop_mixed_deepseek", "results.json")

OUTPUT_DIR = os.path.join(BASE_DIR, "results", "judge2")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "judge_results2.json")

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============= LLM JUDGE PROMPT =============
JUDGE_PROMPT_TEMPLATE = """Bạn là chuyên gia đánh giá câu trả lời cho bài toán hỏi đáp tự động. 
Nhiệm vụ của bạn là so sánh hai câu trả lời với đáp án chuẩn (reference answer) và xác định câu nào giống hoặc gần giống đáp án chuẩn hơn.

--------------------
Câu hỏi: {question}

Đáp án chuẩn (reference): {reference}

Câu trả lời A: {answer_graphrag}

Câu trả lời B: {answer_llm}
--------------------

**Tiêu chí đánh giá:**
1. Đối chiếu từng thông tin, ý chính, số liệu, tên riêng, liệt kê... giữa mỗi câu trả lời và đáp án chuẩn.
2. Nếu hai câu trả lời đều đúng về ý nghĩa, dù dùng từ khác, diễn đạt khác, hoặc thứ tự khác, hãy chọn "TIE".
3. Không thiên vị cách diễn đạt, không ưu tiên câu trả lời dài/ngắn, chỉ quan tâm ý nghĩa và độ chính xác.
4. Nếu một câu trả lời đúng hơn, đầy đủ hơn, sát đáp án chuẩn hơn thì chọn câu đó là WINNER.
5. Nếu một câu trả lời sai hoặc thiếu ý quan trọng, điểm thấp hơn.

**Chấm điểm từng câu trả lời (1-10):**
- 10: Giống hệt hoặc rất gần về ý nghĩa so với đáp án chuẩn, kể cả khi diễn đạt khác mà ý nghĩa giống hoặc gần giống với đáp án chuẩn.
- 7-9: Gần giống nghĩa ý chính, chỉ thiếu hoặc thừa chi tiết nhỏ, không ảnh hưởng ý chính.
- 4-6: Đúng một phần, thiếu hoặc sai một số ý quan trọng.
- 1-3: Khác hoàn toàn, sai ý chính hoặc không liên quan.

**Yêu cầu:**
- Nếu cả hai đều đúng hoặc gần đúng về ý nghĩa, chọn "TIE" (kể cả khi cách diễn đạt khác nhau).
- Nếu một câu đúng hơn, chọn "A" hoặc "B".
- Giải thích rõ ràng (1-2 câu) vì sao chọn đáp án đó, chỉ ra điểm giống/khác chính.
- Đánh giá công bằng, không thiên vị cách diễn đạt, không thiên vị độ dài câu trả lời.
- Tuyệt đối phải dựa vào đáp án chuẩn (reference): {reference} để đánh giá.
- Không được tự bổ sung, suy diễn, hoặc sáng tạo thông tin ngoài đáp án chuẩn.
- Nếu đáp án chuẩn không đủ rõ, chỉ đánh giá dựa trên những gì có sẵn, không phán đoán thêm.

**Định dạng trả lời (BẮT BUỘC):**
```
WINNER: [A/B/TIE]
REASON: [Giải thích ngắn gọn, chỉ ra điểm giống/khác chính]
SCORE_A: [1-10]
SCORE_B: [1-10]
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
                temperature=0.2,
                max_tokens=300
            )
            
            result = response.choices[0].message.content.strip()
            tokens = response.usage.total_tokens if hasattr(response, 'usage') else 0
            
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
            
            # Tìm SCORE_A (1-10)
            score_a_match = re.search(r'SCORE_A:\s*(10|[0-9])', result, re.IGNORECASE)
            if score_a_match:
                score_a = int(score_a_match.group(1))

            score_b_match = re.search(r'SCORE_B:\s*(10|[0-9])', result, re.IGNORECASE)
            if score_b_match:
                score_b = int(score_b_match.group(1))
            
            # Nếu cả hai đều đúng (điểm >=7) và khác điểm, cho là hòa
            if score_a >= 7 and score_b >= 7 and winner in ["A", "B"]:
                winner = "TIE"
                reason += " (Cả hai đều gần giống đáp án chuẩn, chỉ khác điểm số nhỏ)"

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
    """Load kết quả từ 2 experiments, ghép theo id"""
    with open(GRAPHRAG_RESULTS, 'r', encoding='utf-8') as f:
        graphrag_data = json.load(f)
    with open(LLAMA_RESULTS, 'r', encoding='utf-8') as f:
        llama_data = json.load(f)

    # Tạo dict theo id (chuyển về str cho chắc)
    graphrag_dict = {str(item['id']): item for item in graphrag_data if 'id' in item}
    llama_dict = {str(item['id']): item for item in llama_data if 'id' in item}

    # Lấy giao các id có ở cả 2 file
    common_ids = set(graphrag_dict.keys()) & set(llama_dict.keys())

    paired_data = []
    for id_ in sorted(common_ids, key=int):
        g_item = graphrag_dict[id_]
        l_item = llama_dict[id_]
        paired_data.append({
            'id': id_,
            'question': g_item.get('question', ''),
            'reference_answer': g_item.get('reference_answer', ''),
            'graphrag_answer': g_item.get('generated_answer', ''),
            'graphrag_status': g_item.get('status', 'unknown'),
            'llm_answer': l_item.get('generated_answer', ''),
            'question_type': g_item.get('question_type', 'unknown')
        })
    return paired_data


def run_evaluation(data, sample_size=None, max_workers=2, start_idx=0):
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
    
    def judge_one(item):
        question = item['question']
        reference = item['reference_answer']
        answer_graphrag = item['graphrag_answer']
        answer_llm = item['llm_answer']
        judgment = call_judge(question, reference, answer_graphrag, answer_llm)
        return {
            'item': item,
            'judgment': judgment
        }

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(judge_one, item) for item in data]
        for idx, future in enumerate(tqdm(as_completed(futures), total=len(futures), desc="Judging")):
            res = future.result()
            item = res['item']
            judgment = res['judgment']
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
            # Sửa dòng này để id tiếp tục từ start_idx + 1
            result_entry = {
                'id': start_idx + idx + 1,
                'question': item['question'],
                'question_type': item['question_type'],
                'reference_answer': item['reference_answer'],
                'graphrag_answer': item['graphrag_answer'],
                'graphrag_status': item['graphrag_status'],
                'llm_answer': item['llm_answer'],
                'judgment': judgment
            }
            results.append(result_entry)
            if (idx + 1) % 10 == 0:
                save_results(results, graphrag_wins, llm_wins, ties, errors, total_tokens, is_final=False)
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
    
    # --- Chạy 3000 câu tiếp theo ---
    part = 2
    start_idx = 2000
    end_idx = 11548
    part_results = run_evaluation(paired_data[start_idx:end_idx], start_idx=start_idx)
    part_file = os.path.join(OUTPUT_DIR, f"judge_results2_part{part}.json")
    with open(part_file, "w", encoding="utf-8") as f:
        json.dump(part_results, f, ensure_ascii=False, indent=2)
    print(f"Đã lưu kết quả phần {part} vào {part_file}")

if __name__ == "__main__":
    main()
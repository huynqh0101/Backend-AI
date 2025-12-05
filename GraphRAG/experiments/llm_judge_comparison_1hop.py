import json
import os
import re
from openai import OpenAI
from dotenv import load_dotenv
from tqdm import tqdm
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

load_dotenv()

BASE_URL = "https://mkp-api.fptcloud.jp"
API_KEY = "sk-lbEdGojFCOlncv-o0NFbuA"
JUDGE_MODEL = "Llama-3.3-70B-Instruct"

client = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=60.0)

# ============= PATHS =============
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RESULTS_A = os.path.join(BASE_DIR, "Result_1hop", "experiment3_deepseek_generation", "results.json")
RESULTS_B = os.path.join(BASE_DIR, "Result_1hop", "deepseek_zero_shot_v2.json")

OUTPUT_DIR = os.path.join(BASE_DIR, 'Result_1hop')
os.makedirs(OUTPUT_DIR, exist_ok=True)
OUTPUT_FILE = os.path.join(OUTPUT_DIR, 'judge_results_1hop_deepseek.json')

JUDGE_PROMPT_TEMPLATE = """Bạn là chuyên gia đánh giá câu trả lời cho bài toán hỏi đáp tự động. 
Nhiệm vụ của bạn là so sánh hai câu trả lời với đáp án chuẩn (reference answer) và xác định câu nào giống hoặc gần giống đáp án chuẩn hơn.

--------------------
Câu hỏi: {question}

Đáp án chuẩn (reference): {reference}

Câu trả lời A: {answer_a}

Câu trả lời B: {answer_b}
--------------------

**Tiêu chí đánh giá:**
1. Đối chiếu từng thông tin, ý chính, số liệu, tên riêng, liệt kê... giữa mỗi câu trả lời và đáp án chuẩn.
2. Nếu hai câu trả lời đều đúng về ý nghĩa, dù dùng từ khác, diễn đạt khác, hoặc thứ tự khác, hãy chọn "TIE".
3. Không thiên vị cách diễn đạt, không ưu tiên câu trả lời dài/ngắn, chỉ quan tâm ý nghĩa và độ chính xác.
4. Nếu một câu trả lời đúng hơn, đầy đủ hơn, sát đáp án chuẩn hơn thì chọn câu đó là WINNER.
5. Nếu một câu trả lời sai hoặc thiếu ý quan trọng, điểm thấp hơn.

**Chấm điểm từng câu trả lời (1-10):**
- 10: Giống hệt hoặc rất gần về ý nghĩa so với đáp án chuẩn, kể cả khi diễn đạt khác mà ý nghĩa giống hoặc gần giống với đáp án chuẩn.
- 7-9: Gần giống, chỉ thiếu hoặc thừa chi tiết nhỏ, không ảnh hưởng ý chính.
- 4-6: Đúng một phần, thiếu hoặc sai một số ý quan trọng.
- 1-3: Khác hoàn toàn, sai ý chính hoặc không liên quan.

**Yêu cầu:**
- Nếu cả hai đều đúng hoặc gần đúng về ý nghĩa, chọn "TIE" (kể cả khi cách diễn đạt khác nhau).
- Nếu một câu đúng hơn, chọn "A" hoặc "B".
- Giải thích rõ ràng (1-2 câu) vì sao chọn đáp án đó, chỉ ra điểm giống/khác chính.
- Đánh giá công bằng, không thiên vị cách diễn đạt, không thiên vị độ dài câu trả lời.

**Định dạng trả lời (BẮT BUỘC):**
```
WINNER: [A/B/TIE]
REASON: [Giải thích ngắn gọn, chỉ ra điểm giống/khác chính]
SCORE_A: [1-10]
SCORE_B: [1-10]
```

Trả lời:"""

def clean_answer(text):
    if not text:
        return ""
    text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)
    text = re.sub(r'\*([^*]+)\*', r'\1', text)
    text = text.replace('\\n', ' ').replace('\n', ' ')
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def call_judge(question, reference, answer_a, answer_b, retry=2):
    prompt = JUDGE_PROMPT_TEMPLATE.format(
        question=question,
        reference=reference,
        answer_a=clean_answer(answer_a),
        answer_b=clean_answer(answer_b)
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
            score_graphrag = 0
            score_llm = 0
            winner_match = re.search(r'WINNER:\s*([ABT][A-Z]*)', result, re.IGNORECASE)
            if winner_match:
                winner = winner_match.group(1).upper()
                if winner.startswith('T'):
                    winner = "TIE"
            reason_match = re.search(r'REASON:\s*(.+?)(?=SCORE_|$)', result, re.DOTALL | re.IGNORECASE)
            if reason_match:
                reason = reason_match.group(1).strip()
            score_a_match = re.search(r'SCORE_A:\s*(10|[0-9])', result, re.IGNORECASE)
            if score_a_match:
                score_graphrag = int(score_a_match.group(1))
            score_b_match = re.search(r'SCORE_B:\s*(10|[0-9])', result, re.IGNORECASE)
            if score_b_match:
                score_llm = int(score_b_match.group(1))
            if score_graphrag >= 7 and score_llm >= 7 and winner in ["A", "B"]:
                winner = "TIE"
                reason += " (Cả hai đều gần giống đáp án chuẩn, chỉ khác điểm số nhỏ)"
            return {
                'winner': winner,
                'reason': reason,
                'score_graphrag': score_graphrag,
                'score_llm': score_llm,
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
    with open(RESULTS_A, 'r', encoding='utf-8') as f:
        data_a = json.load(f)
    with open(RESULTS_B, 'r', encoding='utf-8') as f:
        data_b = json.load(f)
    dict_a = {str(item['id']): item for item in data_a if 'id' in item}
    dict_b = {str(item['id']): item for item in data_b if 'id' in item}
    common_ids = set(dict_a.keys()) & set(dict_b.keys())
    paired_data = []
    for id_ in sorted(common_ids, key=int):
        a_item = dict_a[id_]
        b_item = dict_b[id_]
        paired_data.append({
            'id': id_,
            'question': a_item.get('question', ''),
            'reference_answer': a_item.get('reference_answer', ''),
            'answer_a': a_item.get('generated_answer', ''),
            'answer_b': b_item.get('generated_answer', b_item.get('answer', '')),
            'token_usage_a': a_item.get('total_tokens', 0),
            'token_usage_b': b_item.get('token_usage', 0)
        })
    return paired_data

def run_evaluation(data, sample_size=None, max_workers=3):
    if sample_size:
        data = data[:sample_size]
    results = []
    total_tokens = 0
    a_wins = 0
    b_wins = 0
    ties = 0
    errors = 0
    print(f"🔍 Evaluating {len(data)} question pairs...")
    def judge_one(item):
        question = item['question']
        reference = item['reference_answer']
        answer_a = item['answer_a']
        answer_b = item['answer_b']
        judgment = call_judge(question, reference, answer_a, answer_b)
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
                a_wins += 1
            elif winner == 'B':
                b_wins += 1
            elif winner == 'TIE':
                ties += 1
            else:
                errors += 1
            total_tokens += judgment['tokens']
            result_entry = {
                'id': item['id'],
                'question': item['question'],
                'reference_answer': item['reference_answer'],
                'answer_a': item['answer_a'],
                'answer_b': item['answer_b'],
                'token_usage_a': item['token_usage_a'],
                'token_usage_b': item['token_usage_b'],
                'judgment': judgment
            }
            results.append(result_entry)
            if (idx + 1) % 50 == 0:
                save_results(results, a_wins, b_wins, ties, errors, total_tokens, is_final=False)
    save_results(results, a_wins, b_wins, ties, errors, total_tokens, is_final=True)
    return results

def save_results(results, graphrag_wins, llm_wins, ties, errors, total_tokens, is_final=False):
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    total = len(results)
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
        "total_tokens": total_tokens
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
        print(f"\n⭐ Average Scores (1-10):")
        print(f"   GraphRAG: {avg_score_graphrag:.2f}")
        print(f"   LLM: {avg_score_llm:.2f}")
        print(f"\n💰 Total tokens: {total_tokens:,}")
        print(f"\n📁 Results saved to: {OUTPUT_FILE}")
        print(f"{'='*60}")

def main():
    if not os.path.exists(RESULTS_A):
        print(f"❌ File not found: {RESULTS_A}")
        return
    if not os.path.exists(RESULTS_B):
        print(f"❌ File not found: {RESULTS_B}")
        return
    print("📥 Loading results...")
    paired_data = load_results()
    run_evaluation(paired_data)

if __name__ == "__main__":
    main()
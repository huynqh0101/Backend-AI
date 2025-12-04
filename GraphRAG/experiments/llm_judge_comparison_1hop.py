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
API_KEY = os.getenv("FPT_API_KEY")
JUDGE_MODEL = "Llama-3.3-70B-Instruct"

client = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=60.0)

# ============= PATHS =============
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_A = os.path.join(BASE_DIR, 'output_experiment2/experiment3_llm_generation/results.json')
RESULTS_B = os.path.join(BASE_DIR, 'output_experiment2/deepseek_zero_shot_v2.json')

OUTPUT_DIR = os.path.join(BASE_DIR, 'output_experiment2/judge')
os.makedirs(OUTPUT_DIR, exist_ok=True)
OUTPUT_FILE = os.path.join(OUTPUT_DIR, 'judge_results.json')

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
2. Nếu hai câu trả lời đều đúng về ý nghĩa, dù diễn đạt khác nhau hoặc dùng từ khác, hãy chọn "TIE".
3. Nếu một câu trả lời đúng hơn, đầy đủ hơn, sát đáp án chuẩn hơn thì chọn câu đó là WINNER.
4. Nếu một câu trả lời sai hoặc thiếu ý quan trọng, điểm thấp hơn.
5. Không quan tâm cách diễn đạt, chỉ quan tâm nội dung và độ chính xác.

**Chấm điểm từng câu trả lời (1-10):**
- 10: Giống hệt hoặc rất gần về ý nghĩa so với đáp án chuẩn.
- 7-9: Gần giống, chỉ thiếu hoặc thừa chi tiết nhỏ, không ảnh hưởng ý chính.
- 4-6: Đúng một phần, thiếu hoặc sai một số ý quan trọng.
- 1-3: Khác hoàn toàn, sai ý chính hoặc không liên quan.

**Yêu cầu:**
- Nếu cả hai đều đúng hoặc gần đúng về ý nghĩa, chọn "TIE".
- Nếu một câu đúng hơn, chọn "A" hoặc "B".
- Giải thích rõ ràng (1-2 câu) vì sao chọn đáp án đó, chỉ ra điểm giống/khác chính.
- Đánh giá công bằng, không thiên vị cách diễn đạt.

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
            score_a = 0
            score_b = 0
            winner_match = re.search(r'WINNER:\s*([ABT][A-Z]*)', result, re.IGNORECASE)
            if winner_match:
                winner = winner_match.group(1).upper()
                if winner.startswith('T'):
                    winner = "TIE"
            reason_match = re.search(r'REASON:\s*(.+?)(?=SCORE_|$)', result, re.DOTALL | re.IGNORECASE)
            if reason_match:
                reason = reason_match.group(1).strip()
            score_a_match = re.search(r'SCORE_A:\s*([1-9]|10)', result, re.IGNORECASE)
            if score_a_match:
                score_a = int(score_a_match.group(1))
            score_b_match = re.search(r'SCORE_B:\s*([1-9]|10)', result, re.IGNORECASE)
            if score_b_match:
                score_b = int(score_b_match.group(1))
            return {
                'winner': winner,
                'reason': reason,
                'score_a': score_a,
                'score_b': score_b,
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
                'score_a': 0,
                'score_b': 0,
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

def run_evaluation(data, sample_size=None, max_workers=5):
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

def save_results(results, a_wins, b_wins, ties, errors, total_tokens, is_final=False):
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    total = len(results)
    avg_score_a = sum(r['judgment']['score_a'] for r in results) / total if total > 0 else 0
    avg_score_b = sum(r['judgment']['score_b'] for r in results) / total if total > 0 else 0
    summary = {
        "status": "COMPLETED" if is_final else "IN_PROGRESS",
        "judge_model": JUDGE_MODEL,
        "total_evaluated": total,
        "a_wins": a_wins,
        "b_wins": b_wins,
        "ties": ties,
        "errors": errors,
        "a_win_rate": round(a_wins / total * 100, 2) if total > 0 else 0,
        "b_win_rate": round(b_wins / total * 100, 2) if total > 0 else 0,
        "tie_rate": round(ties / total * 100, 2) if total > 0 else 0,
        "avg_score_a": round(avg_score_a, 2),
        "avg_score_b": round(avg_score_b, 2),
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
        print(f"   A wins: {a_wins} ({summary['a_win_rate']}%)")
        print(f"   B wins: {b_wins} ({summary['b_win_rate']}%)")
        print(f"   Ties: {ties} ({summary['tie_rate']}%)")
        print(f"\n⭐ Average Scores (1-10):")
        print(f"   A: {avg_score_a:.2f}")
        print(f"   B: {avg_score_b:.2f}")
        print(f"\n💰 Total tokens: {total_tokens:,}")
        print(f"\n📁 Results saved to: {OUTPUT_DIR}")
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
    print(f"✅ Loaded {len(paired_data)} question pairs")
    run_evaluation(paired_data, sample_size=10)

if __name__ == "__main__":
    main()
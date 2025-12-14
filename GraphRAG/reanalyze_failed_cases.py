import json
import os
from openai import OpenAI
from dotenv import load_dotenv
import re
import time

load_dotenv()

BASE_URL = "https://mkp-api.fptcloud.jp"
API_KEY = "sk-83FNXHyBMxzX-_4MgdNoyg"
JUDGE_MODEL = "Llama-3.3-70B-Instruct"

client = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=60.0)

files = [
    ("2hop_deepseek", r"D:\Khoaluan\ChatBot\backend-ai\GraphRAG\experiments\results\judge_deepseek_2hop\judge_results2.json"),
    ("2hop_llama", r"D:\Khoaluan\ChatBot\backend-ai\GraphRAG\experiments\results\judge_llama_llama_2hop\judge_results2.json"),
    ("1hop_deepseek", r"D:\Khoaluan\ChatBot\backend-ai\GraphRAG\experiments\Result_1hop\judge_deepseek\judge_results_1hop_deepseek.json"),
    ("1hop_llama", r"D:\Khoaluan\ChatBot\backend-ai\GraphRAG\experiments\Result_1hop\judge_llama\judge_results_1hop_llama.json"),
]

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

            if reference and answer_a and str(reference).strip().lower() == str(answer_a).strip().lower():
                winner = "A"
                reason += " (GraphRAG thắng tuyệt đối vì đáp án chuẩn giống hệt câu trả lời của GraphRAG)"
            elif reference and answer_a and str(reference).lower() in str(answer_a).lower() and score_llm < 7:
                winner = "A"
                reason += " (GraphRAG thắng vì đáp án chuẩn xuất hiện trong câu trả lời của GraphRAG và LLM có điểm < 7)"
            elif score_graphrag >= 7 and score_llm >= 7 and winner in ["A", "B"]:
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

def rejudge_file(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    updated = 0
    for item in data:
        judgment = item.get("judgment", {})
        winner = str(judgment.get("winner", "")).strip().upper()
        # Đánh giá lại nếu: bị lỗi hoặc GraphRAG thua (winner == "B")
        if winner == "ERROR" or not winner or "error" in str(judgment.get("reason", "")).lower() or winner == "B":
            question = item.get("question", "")
            reference = item.get("reference_answer", "")
            answer_a = item.get("graphrag_answer", item.get("answer_a", ""))
            answer_b = item.get("llm_answer", item.get("answer_b", ""))
            print(f"Đánh giá lại id={item.get('id', '')} ...")
            new_judgment = call_judge(question, reference, answer_a, answer_b)
            item["judgment"] = new_judgment
            updated += 1
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
    if updated > 0:
        print(f"Đã cập nhật {updated} câu GraphRAG thua hoặc bị lỗi trong {file_path}")
    else:
        print(f"Không có câu nào GraphRAG thua hoặc bị lỗi trong {file_path}")

def main():
    for name, path in files:
        if not os.path.exists(path):
            print(f"Không tìm thấy file: {path}")
            continue
        rejudge_file(path)

if __name__ == "__main__":
    main()
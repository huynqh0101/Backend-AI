import json
import os
import re
import unicodedata
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
import difflib

# Cấu hình LLM (bạn có thể thay đổi theo API của bạn)
BASE_URL = "https://mkp-api.fptcloud.jp"
API_KEY = "sk-wWvOPiZuiG3tH-aLYlh-8g"
MODEL_NAME = "Llama-3.3-70B-Instruct"
client = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=20.0)

def normalize(text):
    text = str(text).strip().lower()
    text = unicodedata.normalize('NFKD', text)
    text = ''.join([c for c in text if not unicodedata.combining(c)])
    text = re.sub(r'[^\w\s]', '', text)
    return text

def extract_values_from_answer(answer):
    # Tách các giá trị bằng dấu phẩy, bỏ khoảng trắng, normalize
    return [normalize(x) for x in answer.split(',') if x.strip()]

def extract_keywords(text):
    # Lấy các từ có thể là tên bệnh, bộ phận, thành phần (tách theo dấu phẩy, hoặc các từ khóa phổ biến)
    # Có thể mở rộng bằng từ điển bệnh, bộ phận, thành phần...
    return [normalize(x) for x in re.split(r'[,\.;:\-\n]', text) if x.strip()]

def is_answer_correct(generated_answer, reference_answer, fuzzy_ratio=0.85, fuzzy_ratio_loose=0.7):
    gen_norm = normalize(generated_answer)
    ref_norm = normalize(reference_answer)
    # Nếu một chuỗi xuất hiện trong chuỗi còn lại thì coi là đúng
    if gen_norm in ref_norm or ref_norm in gen_norm:
        return True
    gen_set = set(extract_values_from_answer(generated_answer))
    ref_set = set(extract_values_from_answer(reference_answer))
    # 1. So sánh set như cũ
    if ref_set.issubset(gen_set):
        return True
    # 2. So sánh fuzzy toàn bộ chuỗi
    gen_str = ','.join(sorted(gen_set))
    ref_str = ','.join(sorted(ref_set))
    ratio = difflib.SequenceMatcher(None, gen_str, ref_str).ratio()
    if ratio >= fuzzy_ratio:
        return True
    # 3. So sánh từng phần tử của ref_set với gen_set bằng fuzzy
    for ref_item in ref_set:
        found = False
        for gen_item in gen_set:
            if difflib.SequenceMatcher(None, ref_item, gen_item).ratio() >= fuzzy_ratio:
                found = True
                break
        if not found:
            break
    else:
        return True
    # 4. So sánh fuzzy toàn bộ chuỗi với ngưỡng thấp hơn (cho mô tả dài)
    gen_full = normalize(generated_answer)
    ref_full = normalize(reference_answer)
    if difflib.SequenceMatcher(None, gen_full, ref_full).ratio() >= fuzzy_ratio_loose:
        return True
    # 5. So sánh theo từ khóa (nếu mô tả dài)
    gen_kw = set(extract_keywords(generated_answer))
    ref_kw = set(extract_keywords(reference_answer))
    if ref_kw and ref_kw.issubset(gen_kw):
        return True
    return False

def llm_judge(generated, reference, question):
    prompt = f"""
Bạn là chuyên gia đánh giá tự động.
So sánh câu trả lời GraphRAG với đáp án chuẩn cho câu hỏi dưới đây.

- Nếu câu trả lời GraphRAG xuất hiện đầy đủ trong đáp án chuẩn, hoặc đáp án chuẩn xuất hiện đầy đủ trong câu trả lời GraphRAG, hoặc hai câu trả lời có ý nghĩa tương đương (dù khác từ, khác thứ tự, diễn đạt), hãy trả lời: ĐÚNG.
- Nếu thiếu ý chính, hoặc có thông tin sai lệch, hãy trả lời: SAI.
- Chỉ trả về một từ: ĐÚNG hoặc SAI.

Câu hỏi: {question}
Đáp án chuẩn: {reference}
Câu trả lời GraphRAG: {generated}
Kết luận:
"""
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "system", "content": prompt}],
            temperature=0.0,
            max_tokens=10
        )
        result = response.choices[0].message.content.strip().upper()
        return "ĐÚNG" in result
    except Exception as e:
        print("LLM error:", e)
        return False

def calc_accuracy(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    total = 0
    correct = 0
    for item in data:
        gen = item.get("generated_answer", "")
        ref = item.get("reference_answer", "")
        if gen and ref:
            total += 1
            if is_answer_correct(gen, ref):
                correct += 1
    if total == 0:
        print("Không có dữ liệu để tính toán.")
        return
    percent = correct / total * 100
    print(f"Tổng số câu: {total}")
    print(f"Số câu đúng: {correct}")
    print(f"Tỷ lệ đúng: {percent:.2f}%")

def calc_accuracy_llm_multithread(json_path, max_workers=5, num_samples=10, log_path="llm_wrong_log.json"):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    # Lấy 10 câu đầu tiên có đủ trường
    filtered = []
    idx_map = {}  # Map index trong filtered sang index trong data
    for i, item in enumerate(data):
        gen = item.get("generated_answer", "")
        ref = item.get("reference_answer", "")
        q = item.get("question", "")
        if gen and ref:
            filtered.append((gen, ref, q, item.get("id", None)))
            idx_map[len(filtered)-1] = i
        if num_samples and len(filtered) >= num_samples:
            break

    total = len(data)  # Tổng số câu hỏi trong file
    correct = 0
    tasks = []
    results = []
    from tqdm import tqdm

    # Đầu tiên kiểm tra bằng code (so sánh set)
    code_checked = []
    llm_needed = []
    for idx_filt, (gen, ref, q, idx) in enumerate(filtered):
        if is_answer_correct(gen, ref):
            code_checked.append((True, gen, ref, q, idx, idx_filt))
            correct += 1
        else:
            llm_needed.append((gen, ref, q, idx, idx_filt))

    # Chỉ những câu code cho là sai mới đưa vào LLM
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_info = {}
        for gen, ref, q, idx, idx_filt in llm_needed:
            future = executor.submit(llm_judge, gen, ref, q)
            future_to_info[future] = (gen, ref, q, idx, idx_filt)
            tasks.append(future)
        for future in tqdm(as_completed(tasks), total=len(tasks), desc="LLM judging"):
            try:
                res = future.result()
                gen, ref, q, idx, idx_filt = future_to_info[future]
                code_checked.append((res, gen, ref, q, idx, idx_filt))
                if res:
                    correct += 1
            except Exception:
                pass

    # Gán lại trường is_correct vào data gốc
    for res, gen, ref, q, idx, idx_filt in code_checked:
        data_idx = idx_map[idx_filt]
        data[data_idx]["is_correct"] = bool(res)

    # Ghi lại file kết quả đã có trường is_correct
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    total_questions = len(data)
    total_checked = len(code_checked)
    percent_on_checked = correct / total_checked * 100 if total_checked else 0
    percent_on_all = correct / total_questions * 100 if total_questions else 0

    print(f"Tổng số câu hỏi: {total_questions}")
    print(f"Số câu có đủ trường để đánh giá: {total_checked}")
    print(f"Số câu đúng (Code+LLM): {correct}")
    print(f"Tỷ lệ đúng trên số câu có đủ trường: {percent_on_checked:.2f}%")
    print(f"Tỷ lệ đúng trên tổng số câu hỏi: {percent_on_all:.2f}%")

    # Log các câu bị sai vào file JSON
    wrongs = []
    for res, gen, ref, q, idx, idx_filt in code_checked:
        if not res:
            wrongs.append({
                "id": idx,
                "question": q,
                "reference_answer": ref,
                "generated_answer": gen
            })
    if wrongs:
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(wrongs, f, ensure_ascii=False, indent=2)
        print(f"\nĐã ghi {len(wrongs)} câu bị đánh giá SAI vào {log_path}")
    else:
        print("\nKhông có câu nào bị đánh giá SAI.")

    summary = {
        "total_questions": total_questions,
        "total_checked": total_checked,
        "correct": correct,
        "percent_on_checked": percent_on_checked,
        "percent_on_all": percent_on_all
    }
    summary_path = r"D:\Code\Khoaluan\Backend-AI\GraphRAG\experiments\ablation_study\llama_full\summary2hop.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\nĐã ghi summary vào {summary_path}")

if __name__ == "__main__":
    calc_accuracy_llm_multithread(
        r"D:\Code\Khoaluan\Backend-AI\GraphRAG\experiments\ablation_study\llama_full\results_2hop.json",
        max_workers=5,
        num_samples=None,
        log_path="llm_wrong_log_2hop.json"
    )
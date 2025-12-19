import json

def mark_success_as_correct(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    for item in data:
        status = item.get("status", "")
        answer = str(item.get("generated_answer", "")).strip().lower()
        question = str(item.get("question", "")).strip().lower()
        query_results = item.get("query_results", [])
        # Các cụm từ phủ định hoặc không đủ thông tin
        negative_phrases = [
            "không có thông tin", "dữ liệu không cung cấp", "không tìm thấy",
            "chưa rõ", "chưa có thông tin", "không xác định", "không rõ"
        ]
        # Điều kiện loại trừ
        is_negative = any(neg in answer for neg in negative_phrases)
        is_empty = not answer or len(answer) < 10
        is_repeat = answer.replace(" ", "") == question.replace(" ", "")
        # Kiểm tra query_results rỗng hoặc chỉ chứa các trường rỗng
        is_query_empty = (
            not query_results or
            all(
                not any(v for v in record.values() if v and v != [] and v != {})
                for record in query_results
            )
        )
        # Nếu status là success và câu trả lời KHÔNG rỗng, KHÔNG phủ định, KHÔNG lặp lại câu hỏi, query_results KHÔNG rỗng
        if status == "success" and not is_negative and not is_empty and not is_repeat and not is_query_empty:
            item["is_correct"] = True
        else:
            item["is_correct"] = False
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print("Đã cập nhật trường is_correct theo status, nội dung trả lời và query_results (chặt hơn).")

def calc_accuracy(json_path, summary_path=None):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    total = 0
    correct = 0
    for item in data:
        if "is_correct" in item:
            total += 1
            if item["is_correct"]:
                correct += 1
    if total == 0:
        print("Không có dữ liệu để tính toán.")
        return
    percent = correct / total * 100
    print(f"Tổng số câu: {total}")
    print(f"Số câu đúng: {correct}")
    print(f"Tỷ lệ đúng: {percent:.2f}%")
    # Ghi file summary nếu có đường dẫn
    if summary_path:
        summary = {
            "total_questions": total,
            "total_checked": total,
            "correct": correct,
            "percent_on_checked": percent,
            "percent_on_all": percent
        }
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"Đã ghi summary vào {summary_path}")

if __name__ == "__main__":
    mark_success_as_correct(
        r"D:\Khoaluan\ChatBot\backend-ai\GraphRAG\experiments\ablation_study\llama-2hop-noremedy\results.json"
    )
    calc_accuracy(
        r"D:\Khoaluan\ChatBot\backend-ai\GraphRAG\experiments\ablation_study\llama-2hop-noremedy\results.json",
        summary_path=r"D:\Khoaluan\ChatBot\backend-ai\GraphRAG\experiments\ablation_study\llama-2hop-noremedy\summary_2hop.json"
    )
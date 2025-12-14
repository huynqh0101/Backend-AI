import json
import re
import os

def normalize(text):
    return re.sub(r'[^\w\s]', '', str(text).strip().lower())

def extract_values_from_answer(answer):
    # Cải tiến: Chỉ tách khi dấu chấm (.) đi kèm khoảng trắng (\s+) 
    # VÀ ký tự tiếp theo là chữ Viết Hoa (?=[A-ZÀ-Ỹ]).
    # Điều này giúp không bị cắt nhầm các tên khoa học có dấu chấm như "T. tomentosa"
    fields = re.split(r'\.\s+(?=[A-ZÀ-Ỹ])', answer)
    
    values = []
    for field in fields:
        # Tách Key và Value (vd: "Tên khoa học: ABC")
        if ':' in field:
            _, val = field.split(':', 1)
            # Tách các giá trị trong Value bằng dấu phẩy (do code tạo dữ liệu dùng ", ".join)
            vals = [v.strip() for v in val.split(',') if v.strip()]
            values.extend(vals)
        else:
            # Trường hợp fallback nếu không tìm thấy dấu :
            vals = [v.strip() for v in field.split(',') if v.strip()]
            values.extend(vals)
            
    # Normalize để so sánh chính xác
    return [normalize(v) for v in values if v]

def is_answer_correct(query_results, reference_answer):
    if not query_results or not reference_answer:
        return False
    # Lấy tất cả value từ query_results
    items = []
    for row in query_results:
        if isinstance(row, dict):
            for v in row.values():
                if isinstance(v, list):
                    items.extend([str(x).strip() for x in v if x])
                elif v:
                    items.append(str(v).strip())
        elif row:
            items.append(str(row).strip())
    gen_set = set([normalize(x) for x in items if x])
    ref_set = set(extract_values_from_answer(reference_answer))
    if gen_set and ref_set and gen_set == ref_set:
        return True
    if gen_set and ref_set and ref_set.issubset(gen_set):
        return True
    return False

def reevaluate_file(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    updated = 0
    for item in data:
        # Chỉ đánh giá lại nếu có đủ trường
        if "query_results" in item and "reference_answer" in item:
            correct = is_answer_correct(item["query_results"], item["reference_answer"])
            if item.get("is_correct") != correct:
                updated += 1
            item["is_correct"] = correct
    # Ghi đè lại file
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"Đã đánh giá lại {filepath}. Số trường hợp cập nhật: {updated}/{len(data)}")

if __name__ == "__main__":
    files = [
        r"D:\Code\Khoaluan\Backend-AI\GraphRAG\experiments\ablation_study\llama-2hop-noremedy\results.json",
        r"D:\Code\Khoaluan\Backend-AI\GraphRAG\experiments\ablation_study\llama-2hop-noherb\results.json"
    ]
    for file in files:
        if os.path.exists(file):
            reevaluate_file(file)
        else:
            print(f"Không tìm thấy file: {file}")
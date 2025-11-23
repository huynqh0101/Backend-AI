import json

def check_match(ground_truth, chunk):
    if isinstance(ground_truth, str):
        gt_items = [x.strip().lower() for x in ground_truth.replace(' và ', ',').split(',') if x.strip()]
    else:
        gt_items = [str(x).strip().lower() for x in ground_truth]
    chunk_lower = chunk.lower()
    return any(gt in chunk_lower for gt in gt_items)

def calc_metrics(data, key):
    hit_top4 = 0
    rr_sum = 0
    total = len(data)
    for item in data:
        ground_truth = item.get("ground_truth", [])
        result = item.get(key, {})
        chunks = result.get("chunks", [])
        found = False
        rank = 0
        for idx, chunk in enumerate(chunks[:4]):  # Top 4
            if check_match(ground_truth, chunk):
                found = True
                rank = idx + 1
                break
        if found:
            hit_top4 += 1
            rr_sum += 1 / rank
    hit_rate = hit_top4 / total if total > 0 else 0
    mrr = rr_sum / total if total > 0 else 0
    return hit_top4, hit_rate, mrr

def evaluate_experiment(result_file):
    with open(result_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    total = len(data)
    print(f"Tổng số câu: {total}")
    print("--------------------------------------------------")
    for key in ["baseline", "graphrag"]:
        if any(key in item for item in data):
            hit_top4, hit_rate, mrr = calc_metrics(data, key)
            print(f"{key.capitalize()}:")
            print(f"  - Hit Rate (Top 4): {hit_top4}/{total} ({hit_rate:.1%})")
            print(f"  - MRR: {mrr:.3f}")
            print("--------------------------------------------------")

if __name__ == "__main__":
    result_file = "ket_qua_thuc_nghiem_rank.json"  # Đổi đường dẫn nếu cần
    evaluate_experiment(result_file)
import json

def check_match(ground_truth, chunk):
    if isinstance(ground_truth, str):
        gt_items = [x.strip().lower() for x in ground_truth.replace(' và ', ',').split(',') if x.strip()]
    elif isinstance(ground_truth, list):
        gt_items = [str(x).strip().lower() for x in ground_truth if str(x).strip()]
    else:
        gt_items = [str(ground_truth).strip().lower()]
    chunk_lower = chunk.lower()
    return any(gt in chunk_lower for gt in gt_items)

def calc_metrics(data):
    hit_1 = hit_2 = hit_4 = 0
    mrr_1_sum = mrr_2_sum = mrr_4_sum = 0
    total = len(data)
    for item in data:
        ground_truth = item.get("reference_answer", "")
        chunks = [c["content"] for c in item.get("retrieved_chunks", [])]
        found = False
        rank = 0
        for idx, chunk in enumerate(chunks[:4]):  # Top 4
            if chunk.strip() == "":
                continue
            if check_match(ground_truth, chunk):
                found = True
                rank = idx + 1
                break
        # Hit Rate
        if found:
            if rank == 1: hit_1 += 1
            if rank <= 2: hit_2 += 1
            if rank <= 4: hit_4 += 1
        # MRR
        mrr_1_sum += 1/rank if found and rank == 1 else 0
        mrr_2_sum += 1/rank if found and rank <= 2 else 0
        mrr_4_sum += 1/rank if found and rank <= 4 else 0
    hit_rate_1 = hit_1 / total if total > 0 else 0
    hit_rate_2 = hit_2 / total if total > 0 else 0
    hit_rate_4 = hit_4 / total if total > 0 else 0
    mrr_1 = mrr_1_sum / total if total > 0 else 0
    mrr_2 = mrr_2_sum / total if total > 0 else 0
    mrr_4 = mrr_4_sum / total if total > 0 else 0
    return hit_1, hit_rate_1, hit_2, hit_rate_2, hit_4, hit_rate_4, mrr_1, mrr_2, mrr_4

def evaluate_experiment(result_file):
    with open(result_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    total = len(data)
    print(f"Tổng số câu: {total}")
    print("--------------------------------------------------")
    hit_1, hit_rate_1, hit_2, hit_rate_2, hit_4, hit_rate_4, mrr_1, mrr_2, mrr_4 = calc_metrics(data)
    print("\n" + "="*60)
    print("KẾT QUẢ CHI TIẾT GraphRAG")
    print("="*60)
    print(f"1. Hit Rate @ 1: {hit_1}/{total} ({hit_rate_1:.2%})")
    print(f"2. Hit Rate @ 2: {hit_2}/{total} ({hit_rate_2:.2%})")
    print(f"3. Hit Rate @ 4: {hit_4}/{total} ({hit_rate_4:.2%})")
    print("-" * 30)
    print(f"4. MRR @ 1:      {mrr_1:.4f}")
    print(f"5. MRR @ 2:      {mrr_2:.4f}")
    print(f"6. MRR @ 4:      {mrr_4:.4f}")
    print("="*60)

if __name__ == "__main__":
    result_file = "./output/ket_qua_thuc_nghiem_rankv2.json"  # Đổi đường dẫn nếu cần
    evaluate_experiment(result_file)
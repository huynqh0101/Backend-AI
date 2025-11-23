import json

def calc_metrics(data):
    hit_top4 = 0
    rr_sum = 0
    total = len(data)
    for item in data:
        # Hit nếu có chunk nào trong top 4 có hit=1 ở trường rank
        rank_list = item.get("rank", [])
        found = False
        rank = 0
        for idx, rank_info in enumerate(rank_list[:4]):  # Top 4
            if rank_info[1] == 1:  # hit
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
    hit_top4, hit_rate, mrr = calc_metrics(data)
    print("GraphRAG:")
    print(f"  - Hit Rate (Top 4): {hit_top4}/{total} ({hit_rate:.1%})")
    print(f"  - MRR: {mrr:.3f}")
    print("--------------------------------------------------")

if __name__ == "__main__":
    result_file = "ket_qua_thuc_nghiem_rank2.json"
    evaluate_experiment(result_file)
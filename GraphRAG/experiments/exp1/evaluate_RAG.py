import json

# ...existing code...
RESULT_FILE = "GraphRAG/experiments/ket_qua_hybrid_rag_finalv2.json"
# ...existing code...

def calc_metrics(data):
    total = len(data)
    hit_1 = hit_2 = hit_4 = 0
    mrr_1_sum = mrr_2_sum = mrr_4_sum = 0
    for item in data:
        rank_list = item.get("rank", [])
        found = False
        rank = 0
        for idx, r in enumerate(rank_list[:4]):
            if r[1] == 1:
                found = True
                rank = idx + 1
                break
        if found:
            if rank == 1: hit_1 += 1
            if rank <= 2: hit_2 += 1
            if rank <= 4: hit_4 += 1
            mrr_1_sum += 1/rank if rank == 1 else 0
            mrr_2_sum += 1/rank if rank <= 2 else 0
            mrr_4_sum += 1/rank
    hit_rate_1 = hit_1 / total if total > 0 else 0
    hit_rate_2 = hit_2 / total if total > 0 else 0
    hit_rate_4 = hit_4 / total if total > 0 else 0
    mrr_1 = mrr_1_sum / total if total > 0 else 0
    mrr_2 = mrr_2_sum / total if total > 0 else 0
    mrr_4 = mrr_4_sum / total if total > 0 else 0
    print("\n" + "="*50)
    print("KẾT QUẢ ĐÁNH GIÁ HYBRID RAG")
    print("="*50)
    print(f"1. Hit Rate @ 1: {hit_1}/{total} ({hit_rate_1:.2%})")
    print(f"2. Hit Rate @ 2: {hit_2}/{total} ({hit_rate_2:.2%})")
    print(f"3. Hit Rate @ 4: {hit_4}/{total} ({hit_rate_4:.2%})")
    print("-" * 30)
    print(f"4. MRR @ 1:      {mrr_1:.4f}")
    print(f"5. MRR @ 2:      {mrr_2:.4f}")
    print(f"6. MRR @ 4:      {mrr_4:.4f}")
    print("="*50)

def main():
    with open(RESULT_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    calc_metrics(data)

if __name__ == "__main__":
    main()
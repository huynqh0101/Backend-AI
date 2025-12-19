import json

def calc_hitrate_mrr(filepath):
    """
    Tính chi tiết Hit Rate và MRR cho từng vị trí top 1, 2, 3, 4.
    """
    with open(filepath, "r", encoding="utf-8") as f:
        results = json.load(f)

    hit_counts = [0, 0, 0, 0]  # hit@1, hit@2, hit@3, hit@4
    mrr_scores = [0.0, 0.0, 0.0, 0.0]  # mrr@1, mrr@2, mrr@3, mrr@4

    total = len(results)
    for r in results:
        # r['rank'] là danh sách các tuple (chunk, hit, idx, reciprocal_rank)
        found = False
        for i in range(4):
            if i < len(r['rank']) and r['rank'][i][1] == 1:
                hit_counts[i] += 1
                mrr_scores[i] += r['rank'][i][3]
                found = True
                break  # chỉ tính hit đầu tiên
        # Nếu không có hit trong top 4, không cộng gì

    print("Chi tiết Hit Rate:")
    for i in range(4):
        print(f"Hit@{i+1}: {hit_counts[i]}/{total} ({hit_counts[i]/total:.2%})")
    print("\nChi tiết MRR:")
    for i in range(4):
        avg_mrr = mrr_scores[i] / total
        print(f"MRR@{i+1}: {avg_mrr:.4f}")

if __name__ == "__main__":
    calc_hitrate_mrr("D:/Khoaluan/ChatBot/backend-ai/GraphRAG/experiments/ket_qua_hybrid_rag_finalv3_2hop.json")
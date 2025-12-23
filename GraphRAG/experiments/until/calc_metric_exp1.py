import json

def calc_hitrate_mrr(filepath):
    """
    Tính chi tiết Hit Rate và MRR chuẩn cho từng vị trí top 1, 2, 3, 4.
    """
    with open(filepath, "r", encoding="utf-8") as f:
        results = json.load(f)

    hit_counts = [0, 0, 0, 0]  # hit@1, hit@2, hit@3, hit@4
    mrr_scores = [0.0, 0.0, 0.0, 0.0]  # mrr@1, mrr@2, mrr@3, mrr@4

    total = len(results)
    for r in results:
        found = False
        for i in range(4):
            if i < len(r['rank']) and r['rank'][i][1] == 1:
                hit_counts[i] += 1
                found = True
                break  # chỉ tính hit đầu tiên

    print("Chi tiết Hit Rate:")
    for i in range(4):
        print(f"Hit@{i+1}: {sum(hit_counts[:i+1])}/{total} ({sum(hit_counts[:i+1])/total:.2%})")

    print("\nChi tiết MRR (chuẩn):")
    for topk in range(1, 5):
        mrr_k = 0.0
        for r in results:
            rr = 0.0
            for i in range(topk):
                if i < len(r['rank']) and r['rank'][i][1] == 1:
                    rr = 1.0 / (i + 1)
                    break
            mrr_k += rr
        mrr_k /= total
        print(f"MRR@{topk}: {mrr_k:.4f}")

if __name__ == "__main__":
    calc_hitrate_mrr("D:/Khoaluan/ChatBot/backend-ai/GraphRAG/experiments/ket_qua_hybrid_rag_finalv3_2hop_ll.json")
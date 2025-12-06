import json
import os

def calculate_summary(results, summary_file):
    graphrag_wins = sum(1 for r in results if r.get("judgment", {}).get("winner") == "A")
    llm_wins = sum(1 for r in results if r.get("judgment", {}).get("winner") == "B")
    ties = sum(1 for r in results if r.get("judgment", {}).get("winner") == "TIE")
    errors = sum(1 for r in results if r.get("judgment", {}).get("winner") == "ERROR")
    total = len(results)
    avg_score_graphrag = (
        sum(r.get("judgment", {}).get("score_graphrag", 0) for r in results) / total if total > 0 else 0
    )
    avg_score_llm = (
        sum(r.get("judgment", {}).get("score_llm", 0) for r in results) / total if total > 0 else 0
    )
    total_tokens = sum(r.get("judgment", {}).get("tokens", 0) for r in results)
    type_stats = {}
    for r in results:
        qtype = r.get("question_type", "unknown")
        winner = r.get("judgment", {}).get("winner")
        if qtype not in type_stats:
            type_stats[qtype] = {"graphrag": 0, "llm": 0, "tie": 0, "total": 0}
        type_stats[qtype]["total"] += 1
        if winner == "A":
            type_stats[qtype]["graphrag"] += 1
        elif winner == "B":
            type_stats[qtype]["llm"] += 1
        elif winner == "TIE":
            type_stats[qtype]["tie"] += 1
    summary = {
        "status": "COMPLETED",
        "total_evaluated": total,
        "graphrag_wins": graphrag_wins,
        "llm_wins": llm_wins,
        "ties": ties,
        "errors": errors,
        "graphrag_win_rate": round(graphrag_wins / total * 100, 2) if total > 0 else 0,
        "llm_win_rate": round(llm_wins / total * 100, 2) if total > 0 else 0,
        "tie_rate": round(ties / total * 100, 2) if total > 0 else 0,
        "avg_score_graphrag": round(avg_score_graphrag, 2),
        "avg_score_llm": round(avg_score_llm, 2),
        "total_tokens": total_tokens,
        "type_breakdown": type_stats
    }
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"Đã tạo lại file summary: {summary_file}")

if __name__ == "__main__":
    judge_file = r"D:\Code\Khoaluan\Backend-AI\GraphRAG\experiments\results\judge_llama_llama_2hop\judge_results2.json"
    summary_file = r"D:\Code\Khoaluan\Backend-AI\GraphRAG\experiments\results\judge_llama_llama_2hop\summary.json"
    with open(judge_file, "r", encoding="utf-8") as f:
        results = json.load(f)
    calculate_summary(results, summary_file)
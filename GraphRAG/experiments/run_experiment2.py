import json
import os
import sys
from tqdm import tqdm

# --- CẤU HÌNH IMPORT GRAPH RAG ---
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from query_Llama_v1 import fpt_generate_cypher, run_query, KG_SCHEMA

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_BENCHMARK = os.path.join(BASE_DIR, '../../data/benchmark/1hop.json')
OUTPUT_FILE = os.path.join(BASE_DIR, 'ket_qua_thuc_nghiem_rank2.json')

class GraphRAG_Experiment:
    def retrieve_chunks(self, question):
        try:
            cypher = fpt_generate_cypher(question, KG_SCHEMA)
            if not cypher: return []
            raw_results = run_query(cypher)
            if not raw_results: return []
            num_chunks = 4
            chunk_size = (len(raw_results) + num_chunks - 1) // num_chunks
            grouped_chunks = []
            for i in range(0, len(raw_results), chunk_size):
                batch = raw_results[i : i + chunk_size]
                batch_text = " | ".join([str(list(record.values())[0]) for record in batch])
                grouped_chunks.append(batch_text)
            return grouped_chunks[:num_chunks]
        except Exception as e:
            return []

def check_match(ground_truth, chunk):
    if isinstance(ground_truth, str):
        gt_items = [x.strip().lower() for x in ground_truth.replace(' và ', ',').split(',') if x.strip()]
    else:
        gt_items = [str(x).strip().lower() for x in ground_truth]
    chunk_lower = chunk.lower()
    for gt in gt_items:
        if gt in chunk_lower:
            return True
    return False

def get_rank(ground_truth, chunks):
    if not chunks: return 0
    for i, chunk in enumerate(chunks):
        chunk_str = str(chunk)
        if check_match(ground_truth, chunk_str):
            return i + 1
    return 0

def main():
    graph_system = GraphRAG_Experiment()
    if not os.path.exists(DATA_BENCHMARK):
        print(f"❌ Không tìm thấy file benchmark: {DATA_BENCHMARK}")
        return
    with open(DATA_BENCHMARK, 'r', encoding='utf-8') as f:
        dataset = json.load(f)
    results = []
    sample_data = dataset[:15]
    print(f"\n🚀 BẮT ĐẦU THỰC NGHIỆM GRAPH RAG (Mẫu thử: {len(sample_data)} câu)...")
    print("-" * 60)
    for i, item in enumerate(tqdm(sample_data)):
        question = item['question']
        ground_truth = item['answer']
        g_raw = graph_system.retrieve_chunks(question)
        g_chunks = [str(r) for r in g_raw]
        g_rank = get_rank(ground_truth, g_chunks)
        reciprocal = 1/g_rank if g_rank > 0 else 0

        retrieved_chunks = [{"content": c} for c in g_chunks]
        rank_list = []
        evaluated_chunks = []
        for idx, chunk in enumerate(g_chunks):
            hit = check_match(ground_truth, chunk)
            score = 1.0 if hit else 0.0
            reciprocal = 1/(idx+1) if hit else 0.0
            rank_list.append([idx+1, int(hit), score, reciprocal])
            evaluated_chunks.append([idx+1, score])
        mrr_score = sum(r[3] for r in rank_list) / len(g_chunks) if g_chunks else 0.0
        token_usage = len(question.split()) + sum(len(c.split()) for c in g_chunks)  # hoặc đo token thực tế nếu dùng LLM

        results.append({
            "id": i,
            "question": question,
            "reference_answer": ground_truth,
            "retrieved_chunks": retrieved_chunks,
            "rank": rank_list,
            "mrr_score": mrr_score,
            "evaluated_chunks": evaluated_chunks,
            "token_usage": token_usage
        })

    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    total = len(results)
    if total > 0:
        g_hits = sum(1 for r in results if any(x[1] == 1 for x in r['rank']))  # hit nếu có chunk nào đúng
        g_mrr = sum(r['mrr_score'] for r in results) / total
        print("\n" + "="*50)
        print("📊 KẾT QUẢ ĐÁNH GIÁ GRAPH RAG")
        print("="*50)
        print(f"1. Hit Rate (Tỷ lệ tìm thấy trong Top 4): {g_hits}/{total} ({(g_hits/total)*100:.1f}%)")
        print(f"2. MRR (Mean Reciprocal Rank): {g_mrr:.3f}")
        print("="*50)
        print(f"📄 File chi tiết đã lưu tại: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
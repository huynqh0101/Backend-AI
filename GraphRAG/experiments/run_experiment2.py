import json
import pandas as pd
import os
import sys
from tqdm import tqdm

# --- THƯ VIỆN BASELINE (VECTOR SEARCH) ---
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

# --- CẤU HÌNH IMPORT GRAPH RAG ---
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from query_Llama_v1 import fpt_generate_cypher, run_query, KG_SCHEMA

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_BENCHMARK = os.path.join(BASE_DIR, '../../data/benchmark/1hop.json')
CSV_CAY_THUOC = os.path.join(BASE_DIR, '../../data/cay_thuoc.csv')
CSV_BAI_THUOC = os.path.join(BASE_DIR, '../../data/data_translated.csv')
OUTPUT_FILE = os.path.join(BASE_DIR, 'ket_qua_thuc_nghiem_rank.json')

def build_baseline_rag():
    print("\n🔄 [Baseline] Đang nạp dữ liệu và tạo Vector Index...")
    docs = []
    if os.path.exists(CSV_CAY_THUOC):
        df = pd.read_csv(CSV_CAY_THUOC)
        for _, r in df.iterrows():
            content = f"Tên: {r.get('ten_chinh', '')}. Tên khác: {r.get('ten_khac', '')}. Công dụng: {r.get('cong_dung', '')}. Mô tả: {r.get('mo_ta', '')}"
            docs.append(Document(page_content=content, metadata={"source": "cay_thuoc"}))
    if os.path.exists(CSV_BAI_THUOC):
        df = pd.read_csv(CSV_BAI_THUOC)
        for _, r in df.iterrows():
            content = f"Bài thuốc: {r.get('ten_bai_thuoc', '')}. Chữa bệnh: {r.get('benh_chua', '')}. Thành phần: {r.get('nguyen_lieu', '')}. Cách dùng: {r.get('cach_dung', '')}"
            docs.append(Document(page_content=content, metadata={"source": "bai_thuoc"}))
    if not docs:
        print(f"⚠️ Cảnh báo: Không tìm thấy dữ liệu CSV tại {CSV_CAY_THUOC} hoặc {CSV_BAI_THUOC}")
        return None
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = FAISS.from_documents(docs, embeddings)
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})
    print(f"✅ [Baseline] Đã index xong {len(docs)} tài liệu.")
    return retriever

class GraphRAG_Experiment:
    def retrieve_chunks(self, question):
        try:
            cypher = fpt_generate_cypher(question, KG_SCHEMA)
            if not cypher: return []
            raw_results = run_query(cypher)
            if not raw_results: return []

            # GOM NHÓM: Chia toàn bộ kết quả thành 4 nhóm lớn
            num_chunks = 4
            chunk_size = (len(raw_results) + num_chunks - 1) // num_chunks
            grouped_chunks = []
            for i in range(0, len(raw_results), chunk_size):
                batch = raw_results[i : i + chunk_size]
                # Ghép các giá trị lại thành một đoạn văn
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
        chunk_str = json.dumps(chunk, ensure_ascii=False) if isinstance(chunk, dict) else str(chunk)
        if check_match(ground_truth, chunk_str):
            return i + 1
    return 0

def main():
    baseline_system = build_baseline_rag()
    graph_system = GraphRAG_Experiment()
    if not os.path.exists(DATA_BENCHMARK):
        print(f"❌ Không tìm thấy file benchmark: {DATA_BENCHMARK}")
        return
    with open(DATA_BENCHMARK, 'r', encoding='utf-8') as f:
        dataset = json.load(f)
    results = []
    sample_data = dataset
    print(f"\n🚀 BẮT ĐẦU THỰC NGHIỆM (Mẫu thử: {len(sample_data)} câu)...")
    print("-" * 60)
    for i, item in enumerate(tqdm(sample_data)):
        question = item['question']
        ground_truth = item['answer']
        b_chunks = []
        if baseline_system:
            b_docs = baseline_system.invoke(question)
            b_chunks = [d.page_content for d in b_docs]
        b_rank = get_rank(ground_truth, b_chunks)
        g_raw = graph_system.retrieve_chunks(question)
        g_chunks = [json.dumps(r, ensure_ascii=False) for r in g_raw]
        g_rank = get_rank(ground_truth, g_chunks)
        results.append({
            "id": i,
            "question": question,
            "ground_truth": ground_truth,
            "baseline": {
                "rank": b_rank,
                "hit": b_rank > 0,
                "chunks": b_chunks
            },
            "graphrag": {
                "rank": g_rank,
                "hit": g_rank > 0,
                "chunks": g_chunks
            }
        })
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    total = len(results)
    if total > 0:
        b_hits = sum(1 for r in results if r['baseline']['hit'])
        g_hits = sum(1 for r in results if r['graphrag']['hit'])
        b_mrr = sum((1/r['baseline']['rank']) for r in results if r['baseline']['rank'] > 0) / total
        g_mrr = sum((1/r['graphrag']['rank']) for r in results if r['graphrag']['rank'] > 0) / total
        print("\n" + "="*50)
        print("📊 KẾT QUẢ ĐÁNH GIÁ (RANKING & MRR)")
        print("="*50)
        print(f"1. Hit Rate (Tỷ lệ tìm thấy trong Top 4):")
        print(f"   - Baseline: {b_hits}/{total} ({(b_hits/total)*100:.1f}%)")
        print(f"   - GraphRAG: {g_hits}/{total} ({(g_hits/total)*100:.1f}%)")
        print("-" * 50)
        print(f"2. MRR (Mean Reciprocal Rank - Càng cao càng tốt):")
        print(f"   - Baseline: {b_mrr:.3f}")
        print(f"   - GraphRAG: {g_mrr:.3f}")
        print("="*50)
        print(f"📄 File chi tiết đã lưu tại: {OUTPUT_FILE}")
        print("👉 Hãy mở file JSON này và gửi cho thầy xem cấu trúc.")

if __name__ == "__main__":
    main()
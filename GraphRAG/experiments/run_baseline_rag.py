import json
import pandas as pd
import os
from tqdm import tqdm
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_BENCHMARK = os.path.join(BASE_DIR, '../../data/benchmark/1hop.json')
CSV_CAY_THUOC = os.path.join(BASE_DIR, '../../data/cay_thuoc.csv')
CSV_BAI_THUOC = os.path.join(BASE_DIR, '../../data/data_translated.csv')
OUTPUT_FILE = os.path.join(BASE_DIR, 'ket_qua_baseline_rag.json')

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
        print(f"⚠️ Không tìm thấy dữ liệu CSV tại {CSV_CAY_THUOC} hoặc {CSV_BAI_THUOC}")
        return None
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = FAISS.from_documents(docs, embeddings)
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})
    print(f"✅ Đã index xong {len(docs)} tài liệu.")
    return retriever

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
    baseline_system = build_baseline_rag()
    if not baseline_system:
        return
    if not os.path.exists(DATA_BENCHMARK):
        print(f"❌ Không tìm thấy file benchmark: {DATA_BENCHMARK}")
        return
    with open(DATA_BENCHMARK, 'r', encoding='utf-8') as f:
        dataset = json.load(f)
    results = []
    print(f"\n🚀 BẮT ĐẦU THỰC NGHIỆM BASELINE RAG (Tổng số: {len(dataset)} câu)...")
    print("-" * 60)
    for i, item in enumerate(tqdm(dataset)):
        question = item['question']
        ground_truth = item['answer']
        b_chunks = []
        b_rank = 0
        if baseline_system:
            b_docs = baseline_system.invoke(question)
            b_chunks = [d.page_content for d in b_docs]
            b_rank = get_rank(ground_truth, b_chunks)
        results.append({
            "id": i,
            "question": question,
            "ground_truth": ground_truth,
            "baseline": {
                "rank": b_rank,
                "hit": b_rank > 0,
                "chunks": b_chunks
            }
        })
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    total = len(results)
    if total > 0:
        b_hits = sum(1 for r in results if r['baseline']['hit'])
        b_mrr = sum((1/r['baseline']['rank']) for r in results if r['baseline']['rank'] > 0) / total
        print("\n" + "="*50)
        print("📊 KẾT QUẢ ĐÁNH GIÁ BASELINE RAG")
        print("="*50)
        print(f"1. Hit Rate (Tỷ lệ tìm thấy trong Top 4): {b_hits}/{total} ({(b_hits/total)*100:.1f}%)")
        print(f"2. MRR (Mean Reciprocal Rank): {b_mrr:.3f}")
        print("="*50)
        print(f"📄 File chi tiết đã lưu tại: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
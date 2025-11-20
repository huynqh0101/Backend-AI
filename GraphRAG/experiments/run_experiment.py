import json
import pandas as pd
import os
from tqdm import tqdm

# Thư viện cho Baseline RAG (Vector Search)
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from query_Llama_v1 import fpt_generate_cypher, run_query, llm_generate_answer, KG_SCHEMA

# --- CẤU HÌNH ĐƯỜNG DẪN ---
# Hãy đảm bảo các file này tồn tại trong dự án của bạn
DATA_BENCHMARK = '../../data/benchmark/1hop.json'
CSV_CAY_THUOC = '../../data/cay_thuoc.csv'
CSV_BAI_THUOC = '../../data/data_translated.csv'
OUTPUT_FILE = 'ket_qua_thuc_nghiem.json'

# ==============================================================================
# 1. XÂY DỰNG BASELINE RAG (VECTOR SEARCH)
# ==============================================================================
def build_baseline_rag():
    """Tạo hệ thống tìm kiếm Vector tiêu chuẩn từ dữ liệu CSV"""
    print("\n[Baseline] Đang nạp dữ liệu và tạo Vector Index...")
    docs = []
    
    # Nạp dữ liệu Cây Thuốc
    if os.path.exists(CSV_CAY_THUOC):
        df_cay = pd.read_csv(CSV_CAY_THUOC)
        for _, row in df_cay.iterrows():
            # Tạo chunk văn bản: Gộp các thông tin quan trọng lại
            content = f"Tên cây: {row.get('ten_chinh', '')}. Tên khác: {row.get('ten_khac', '')}. " \
                      f"Mô tả: {row.get('mo_ta', '')}. Công dụng: {row.get('cong_dung', '')}."
            docs.append(Document(page_content=content, metadata={"source": "cay_thuoc"}))

    # Nạp dữ liệu Bài Thuốc
    if os.path.exists(CSV_BAI_THUOC):
        df_bai = pd.read_csv(CSV_BAI_THUOC)
        for _, row in df_bai.iterrows():
            content = f"Bài thuốc: {row.get('ten_bai_thuoc', '')}. Chủ trị: {row.get('benh_chua', '')}. " \
                      f"Thành phần: {row.get('nguyen_lieu', '')}. Cách dùng: {row.get('cach_dung', '')}."
            docs.append(Document(page_content=content, metadata={"source": "bai_thuoc"}))
    
    if not docs:
        print("Cảnh báo: Không tìm thấy dữ liệu CSV để tạo Baseline. Hãy kiểm tra lại đường dẫn.")
        return None

    # Tạo Vector Store (Dùng model embedding nhẹ để chạy nhanh)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = FAISS.from_documents(docs, embeddings)
    
    # Tạo retriever trả về top-4 chunk
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})
    print(f"[Baseline] Đã index xong {len(docs)} tài liệu.")
    return retriever

# ==============================================================================
# 2. ADAPTER CHO GRAPH RAG (CỦA BẠN)
# ==============================================================================
class GraphRAG_Experiment:
    def retrieve_chunks(self, question):
        try:
            cypher = fpt_generate_cypher(question, KG_SCHEMA)
            results = run_query(cypher)
            # Chỉ lấy top-4 kết quả đầu tiên
            return results[:4] if results else []
        except Exception as e:
            print(f"❌ Lỗi GraphRAG: {e}")
            return []

# ==============================================================================
# 3. HÀM ĐÁNH GIÁ (CHECK HIT)
# ==============================================================================
def check_hit(ground_truth, chunks):
    if not chunks:
        return False

    combined_text = " ".join([str(c).lower() for c in chunks])

    # Nếu đáp án là list, kiểm tra từng phần tử
    if isinstance(ground_truth, list):
        for ans in ground_truth:
            ans_lower = str(ans).lower()
            if ans_lower in combined_text:
                return True
        return False

    # Nếu đáp án là chuỗi, kiểm tra như cũ
    answer_lower = str(ground_truth).lower()
    if answer_lower in combined_text:
        return True

    # Nếu đáp án dài, tách theo dấu phẩy, kiểm tra từng từ khóa
    keywords = [w.strip() for w in answer_lower.split(',') if len(w.strip()) > 2]
    if not keywords:
        keywords = [answer_lower]
    for kw in keywords:
        if kw in combined_text:
            return True

    return False

# ==============================================================================
# 4. CHƯƠNG TRÌNH CHÍNH
# ==============================================================================
def main():
    # --- A. Khởi tạo ---
    baseline_system = build_baseline_rag()
    graph_system = GraphRAG_Experiment() # Class kế thừa mới tạo
    
    # --- B. Đọc dữ liệu test ---
    try:
        with open(DATA_BENCHMARK, 'r', encoding='utf-8') as f:
            dataset = json.load(f)
    except FileNotFoundError:
        print(f"❌ Không tìm thấy file {DATA_BENCHMARK}")
        return

    results = []
    print(f"\n🚀 BẮT ĐẦU THỰC NGHIỆM TRÊN {len(dataset)} CÂU HỎI...\n")

    # --- C. Chạy vòng lặp ---
    for i, item in enumerate(tqdm(dataset[:200])): 
        question = item['question']
        ground_truth = item['answer']
        
        # 1. Chạy Baseline
        baseline_chunks = []
        if baseline_system:
            docs = baseline_system.invoke(question)
            baseline_chunks = [d.page_content for d in docs]
            
        # 2. Chạy GraphRAG
        raw_graph_data = graph_system.retrieve_chunks(question)
        graph_chunks = [json.dumps(record, ensure_ascii=False) for record in raw_graph_data]
        
        # 3. Đánh giá (Retrieval Quality)
        baseline_hit = check_hit(ground_truth, baseline_chunks)
        graph_hit = check_hit(ground_truth, graph_chunks)
        
        # 4. Lưu kết quả
        results.append({
            "id": i,
            "question": question,
            "ground_truth": ground_truth,
            "baseline": {
                "chunks": baseline_chunks,
                "hit": baseline_hit
            },
            "graphrag": {
                "chunks": graph_chunks,
                "hit": graph_hit
            }
        })

    # --- D. Tổng hợp & Xuất báo cáo ---
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    b_hits = sum(1 for r in results if r['baseline']['hit'])
    g_hits = sum(1 for r in results if r['graphrag']['hit'])
    num_test = len(results)
    print("\n" + "="*40)
    print("📊 KẾT QUẢ SƠ BỘ (RETRIEVAL)")
    print("="*40)
    print(f"Baseline RAG Hit Rate: {b_hits}/{num_test} ({(b_hits/num_test)*100:.1f}%)")
    print(f"GraphRAG Hit Rate:     {g_hits}/{num_test} ({(g_hits/num_test)*100:.1f}%)")
    print(f"\n📄 Xem chi tiết tại file: {OUTPUT_FILE}")
    

if __name__ == "__main__":
    main()
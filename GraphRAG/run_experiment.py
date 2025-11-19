import json
import pandas as pd
import os
from tqdm import tqdm

# Thư viện cho Baseline RAG (Vector Search)
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

# Import hệ thống GraphRAG của BẠN (đảm bảo file này nằm cùng thư mục)
from query_dongyi_v5 import Neo4jRAG

# --- CẤU HÌNH ĐƯỜNG DẪN ---
# Hãy đảm bảo các file này tồn tại trong dự án của bạn
DATA_BENCHMARK = 'data/benchmark/1hop.json'  # File câu hỏi test
CSV_CAY_THUOC = 'data/cay_thuoc.csv'         # Dữ liệu gốc cây thuốc
CSV_BAI_THUOC = 'data/data_translated.csv'   # Dữ liệu gốc bài thuốc
OUTPUT_FILE = 'ket_qua_thuc_nghiem.json'     # File kết quả

# ==============================================================================
# 1. XÂY DỰNG BASELINE RAG (VECTOR SEARCH)
# ==============================================================================
def build_baseline_rag():
    """Tạo hệ thống tìm kiếm Vector tiêu chuẩn từ dữ liệu CSV"""
    print("\n🔄 [Baseline] Đang nạp dữ liệu và tạo Vector Index...")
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
        print("⚠️ Cảnh báo: Không tìm thấy dữ liệu CSV để tạo Baseline. Hãy kiểm tra lại đường dẫn.")
        return None

    # Tạo Vector Store (Dùng model embedding nhẹ để chạy nhanh)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = FAISS.from_documents(docs, embeddings)
    
    # Tạo retriever trả về top-4 chunk
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})
    print(f"✅ [Baseline] Đã index xong {len(docs)} tài liệu.")
    return retriever

# ==============================================================================
# 2. ADAPTER CHO GRAPH RAG (CỦA BẠN)
# ==============================================================================
class GraphRAG_Experiment(Neo4jRAG):
    """Kế thừa class của bạn để chỉ lấy dữ liệu thô (retrieve)"""
    
    def retrieve_chunks(self, question):
        """Chạy pipeline đến bước truy vấn Neo4j rồi dừng lại"""
        try:
            # B1: Phân tích câu hỏi (LLM)
            analysis = self.analyze_question(question)
            
            # B2: Chuẩn hóa từ khóa
            orig_kws = analysis.get('keywords', [question])
            norm_kws = self.normalize_keywords(orig_kws)
            analysis['keywords'] = norm_kws
            
            # B3: Sinh Cypher (LLM)
            cypher = self.generate_cypher(analysis)
            
            # B4: Thực thi truy vấn -> Lấy CHUNKS
            # Hàm execute_query của bạn trả về List[Dict], đây chính là chunks của Graph
            graph_data = self.execute_query(cypher, norm_kws)
            
            # Chỉ lấy Top-4 kết quả đầu tiên
            return graph_data[:4]
        except Exception as e:
            print(f"❌ Lỗi GraphRAG: {e}")
            return []

# ==============================================================================
# 3. HÀM ĐÁNH GIÁ (CHECK HIT)
# ==============================================================================
def check_hit(ground_truth, chunks):
    """Kiểm tra đơn giản: Đáp án có nằm trong chunks không?"""
    if not chunks: return False
    
    # Chuyển tất cả chunk thành một chuỗi văn bản thường để tìm kiếm
    combined_text = " ".join([str(c).lower() for c in chunks])
    answer_lower = str(ground_truth).lower()
    
    # Cách 1: Tìm chính xác (Exact match)
    if answer_lower in combined_text:
        return True
        
    # Cách 2: Tìm theo từ khóa chính (nếu đáp án dài)
    # Ví dụ: Nếu đáp án là "Lá tre, Thạch cao", tìm thấy "Lá tre" là tính Hit
    keywords = [w.strip() for w in answer_lower.split(',') if len(w.strip()) > 2]
    if not keywords: keywords = [answer_lower]
    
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
    for i, item in enumerate(tqdm(dataset)):
        question = item['question']
        ground_truth = item['answer']
        
        # 1. Chạy Baseline
        baseline_chunks = []
        if baseline_system:
            docs = baseline_system.invoke(question)
            baseline_chunks = [d.page_content for d in docs]
            
        # 2. Chạy GraphRAG
        # Graph trả về list of dicts, ta convert sang string để dễ so sánh/lưu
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
    
    print("\n" + "="*40)
    print("📊 KẾT QUẢ SƠ BỘ (RETRIEVAL)")
    print("="*40)
    print(f"Baseline RAG Hit Rate: {b_hits}/{len(dataset)} ({(b_hits/len(dataset))*100:.1f}%)")
    print(f"GraphRAG Hit Rate:     {g_hits}/{len(dataset)} ({(g_hits/len(dataset))*100:.1f}%)")
    print(f"\n📄 Xem chi tiết tại file: {OUTPUT_FILE}")
    
    graph_system.close()

if __name__ == "__main__":
    main()
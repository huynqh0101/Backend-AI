import json
import pandas as pd
import os
from tqdm import tqdm

# Thư viện Vector & Keyword Search
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_community.retrievers.ensemble import EnsembleRetriever
from langchain_core.documents import Document

# --- CẤU HÌNH ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_BENCHMARK = os.path.join(BASE_DIR, '../../data/benchmark/1hop.json')
CSV_CAY_THUOC = os.path.join(BASE_DIR, '../../data/cay_thuoc.csv')
CSV_BAI_THUOC = os.path.join(BASE_DIR, '../../data/data_translated.csv')
OUTPUT_FILE = os.path.join(BASE_DIR, 'ket_qua_hybrid_rag.json')

EMBEDDING_MODEL_NAME = "dangvantuan/vietnamese-embedding"

def create_smart_chunks(row, type="cay"):
    """
    Tạo các chunk thông minh: Luôn giữ Tên thực thể ở đầu mỗi chunk
    """
    chunks = []
    
    if type == "cay":
        name = str(row.get('Tên chính', '')).strip()
        if not name or name.lower() == 'nan': return []
        
        # Chunk 1: Nhận dạng (Tên, Tên khác, Khoa học, Họ)
        id_parts = [f"Dược liệu: {name}"]
        if pd.notna(row.get('Tên khác')): id_parts.append(f"Tên khác: {row.get('Tên khác')}")
        if pd.notna(row.get('Tên khoa học')): id_parts.append(f"Tên khoa học: {row.get('Tên khoa học')}")
        if pd.notna(row.get('Họ')): id_parts.append(f"Thuộc họ: {row.get('Họ')}")
        chunks.append("\n".join(id_parts))
        
        # Chunk 2: Y học (Quan trọng nhất - Công dụng, Bệnh, Tính vị)
        med_parts = [f"Dược liệu: {name}"] # Lặp lại tên để giữ ngữ cảnh
        if pd.notna(row.get('Công dụng, chỉ định và phối hợp')): 
            med_parts.append(f"Công dụng: {row.get('Công dụng, chỉ định và phối hợp')}")
        if pd.notna(row.get('Bệnh')): 
            med_parts.append(f"Chữa bệnh: {row.get('Bệnh')}")
        if pd.notna(row.get('Tính vị, tác dụng')): 
            med_parts.append(f"Tính vị: {row.get('Tính vị, tác dụng')}")
        if len(med_parts) > 1: chunks.append("\n".join(med_parts))
        
        # Chunk 3: Sinh học (Mô tả, Bộ phận dùng, Nơi sống)
        bio_parts = [f"Dược liệu: {name}"]
        if pd.notna(row.get('Mô tả')): bio_parts.append(f"Mô tả: {row.get('Mô tả')}")
        if pd.notna(row.get('Bộ phận dùng')): bio_parts.append(f"Bộ phận dùng: {row.get('Bộ phận dùng')}")
        if pd.notna(row.get('Nơi sống và thu hái')): bio_parts.append(f"Phân bố: {row.get('Nơi sống và thu hái')}")
        if len(bio_parts) > 1: chunks.append("\n".join(bio_parts))

    elif type == "bai_thuoc":
        name = str(row.get('ten_bai_thuoc', '')).strip()
        if not name or name.lower() == 'nan': return []
        
        # Chunk 1: Tổng quan & Công dụng
        main_parts = [f"Bài thuốc: {name}"]
        if pd.notna(row.get('ten_benh')): main_parts.append(f"Chủ trị: {row.get('ten_benh')}")
        if pd.notna(row.get('cong_hieu')): main_parts.append(f"Công hiệu: {row.get('cong_hieu')}")
        if pd.notna(row.get('trieu_chung')): main_parts.append(f"Triệu chứng: {row.get('trieu_chung')}")
        chunks.append("\n".join(main_parts))
        
        # Chunk 2: Chi tiết (Thành phần, Cách dùng)
        detail_parts = [f"Bài thuốc: {name}"]
        if pd.notna(row.get('nguyen_lieu')): detail_parts.append(f"Thành phần: {row.get('nguyen_lieu')}")
        if pd.notna(row.get('lieu_luong_cach_dung')): detail_parts.append(f"Cách dùng: {row.get('lieu_luong_cach_dung')}")
        if len(detail_parts) > 1: chunks.append("\n".join(detail_parts))

    return chunks

def build_hybrid_retriever():
    print(f"\n🔄 [Hybrid] Đang xử lý dữ liệu & Tạo Index...")
    docs = []
    
    # 1. Load Cây Thuốc
    if os.path.exists(CSV_CAY_THUOC):
        df = pd.read_csv(CSV_CAY_THUOC, on_bad_lines='skip', encoding='utf-8')
        print(f"   - Xử lý {len(df)} cây thuốc...")
        for _, row in df.iterrows():
            chunks = create_smart_chunks(row, "cay")
            for chunk in chunks:
                docs.append(Document(page_content=chunk, metadata={"source": "cay_thuoc"}))
    
    # 2. Load Bài Thuốc
    if os.path.exists(CSV_BAI_THUOC):
        df = pd.read_csv(CSV_BAI_THUOC, on_bad_lines='skip', encoding='utf-8')
        print(f"   - Xử lý {len(df)} bài thuốc...")
        for _, row in df.iterrows():
            chunks = create_smart_chunks(row, "bai_thuoc")
            for chunk in chunks:
                docs.append(Document(page_content=chunk, metadata={"source": "bai_thuoc"}))
    
    print(f"   -> Tổng cộng: {len(docs)} chunks.")

    # 3. Tạo VECTOR Retriever (FAISS) - Hiểu ngữ nghĩa
    print("   - Tạo Vector Index (Semantic Search)...")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    vector_store = FAISS.from_documents(docs, embeddings)
    vector_retriever = vector_store.as_retriever(search_kwargs={"k": 4})

    # 4. Tạo KEYWORD Retriever (BM25) - Bắt từ khóa chính xác
    print("   - Tạo BM25 Index (Keyword Search)...")
    keyword_retriever = BM25Retriever.from_documents(docs)
    keyword_retriever.k = 4

    # 5. Kết hợp (Ensemble)
    # Trọng số 0.5 - 0.5 nghĩa là coi trọng cả từ khóa lẫn ngữ nghĩa
    print("   - Kết hợp Hybrid Search...")
    ensemble_retriever = EnsembleRetriever(
        retrievers=[vector_retriever, keyword_retriever],
        weights=[0.5, 0.5]
    )
    
    print("✅ [Hybrid RAG] Hoàn tất.")
    return ensemble_retriever

def check_match(ground_truth, chunk):
    chunk_lower = str(chunk).lower()
    if isinstance(ground_truth, list):
        for ans in ground_truth:
            if str(ans).lower() in chunk_lower: return True
        return False
    ans_lower = str(ground_truth).lower()
    if ans_lower in chunk_lower: return True
    keywords = [k.strip() for k in ans_lower.split(',') if len(k.strip()) > 2]
    if not keywords: return False
    match_count = sum(1 for k in keywords if k in chunk_lower)
    return (match_count / len(keywords)) > 0.5

def get_rank(ground_truth, chunks):
    if not chunks: return 0
    for i, chunk in enumerate(chunks):
        if check_match(ground_truth, chunk): return i + 1
    return 0

def main():
    retriever = build_hybrid_retriever()
    if not retriever: return

    if not os.path.exists(DATA_BENCHMARK):
        print("❌ Không tìm thấy file benchmark!")
        return
        
    with open(DATA_BENCHMARK, 'r', encoding='utf-8') as f:
        dataset = json.load(f)

    results = []
    print(f"\n🚀 BẮT ĐẦU THỰC NGHIỆM HYBRID RAG (Tổng: {len(dataset)} câu)...")
    
    for i, item in enumerate(tqdm(dataset)):
        question = item['question']
        ground_truth = item['answer']
        
        chunks = []
        rank = 0
        
        try:
            # Lấy top 4 chunk từ hệ thống Hybrid
            docs = retriever.invoke(question)
            # Giới hạn lấy 4 kết quả tốt nhất (vì ensemble có thể trả về nhiều hơn)
            chunks = [d.page_content for d in docs][:4]
            rank = get_rank(ground_truth, chunks)
        except Exception as e:
            pass
            
        results.append({
            "id": i,
            "question": question,
            "ground_truth": ground_truth,
            "baseline": {"rank": rank, "hit": rank > 0, "chunks": chunks}
        })

    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    total = len(results)
    if total > 0:
        hits = sum(1 for r in results if r['baseline']['hit'])
        mrr = sum((1/r['baseline']['rank']) for r in results if r['baseline']['rank'] > 0) / total
        
        print("\n" + "="*50)
        print("KẾT QUẢ HYBRID RAG (Vector + Keyword)")
        print("="*50)
        print(f"1. Hit Rate: {hits}/{total} ({(hits/total)*100:.1f}%)")
        print(f"2. MRR: {mrr:.3f}")
        print("="*50)
        print(f"File kết quả: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
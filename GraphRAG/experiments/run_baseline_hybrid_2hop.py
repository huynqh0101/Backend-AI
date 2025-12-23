import json
import pandas as pd
import os
import torch
from tqdm import tqdm

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

# --- CẤU HÌNH ĐƯỜNG DẪN ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_BENCHMARK = r'D:\Khoaluan\ChatBot\backend-ai\data\benchmark\dongyi_all_questions.json'
CSV_CAY_THUOC = os.path.join(BASE_DIR, '../../data/cay_thuoc.csv')
CSV_BAI_THUOC = os.path.join(BASE_DIR, '../../data/bai_thuoc.csv')
OUTPUT_FILE = os.path.join(BASE_DIR, 'ket_qua_hybrid_rag_finalv3.json')

EMBEDDING_MODEL_NAME = "dangvantuan/vietnamese-embedding"
#EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
# ==============================================================================
# 1. HÀM XỬ LÝ DỮ LIỆU (CHUNKING)
# ==============================================================================
def create_smart_chunks(row, type="cay"):
    """
    Chunk hóa dữ liệu cây thuốc/bài thuốc tối ưu cho benchmark 2-hop/mixed.
    Trả về tối đa 4 chunk giàu ngữ cảnh nhất, phù hợp với các template câu hỏi.
    """
    def safe_str(val):
        if val is None:
            return ""
        if isinstance(val, float):
            if pd.isna(val):
                return ""
            return str(val)
        return str(val)

    chunks = []
    if type == "cay":
        name = safe_str(row.get('Tên chính', '')).strip()
        if not name or name.lower() == 'nan':
            return []

        # 1. Chunk nhận diện + tên khoa học + họ + công dụng + bệnh
        chunk1 = [
            f"Dược liệu: {name}",
            f"Tên khác: {safe_str(row.get('Tên khác', '')).strip()}",
            f"Tên khoa học: {safe_str(row.get('Tên khoa học', '')).strip()}",
            f"Họ: {safe_str(row.get('Họ', '')).strip()}",
            f"Công dụng: {safe_str(row.get('Công dụng, chỉ định và phối hợp', '')).strip()}",
            f"Bệnh: {safe_str(row.get('Bệnh', '')).strip()}",
        ]
        chunk1 = [x for x in chunk1 if x.split(":", 1)[-1].strip()]
        if chunk1:
            chunks.append("\n".join(chunk1))

        # 2. Chunk mô tả + bộ phận dùng + nơi sống + thành phần hóa học + tính vị
        chunk2 = [
            f"Mô tả: {safe_str(row.get('Mô tả', '')).strip()}",
            f"Bộ phận dùng: {safe_str(row.get('Bộ phận dùng', '')).strip()}",
            f"Nơi sống và thu hái: {safe_str(row.get('Nơi sống và thu hái', '')).strip()}",
            f"Thành phần hoá học: {safe_str(row.get('Thành phần hoá học', '')).strip()}",
            f"Tính vị, tác dụng: {safe_str(row.get('Tính vị, tác dụng', '')).strip()}",
        ]
        chunk2 = [x for x in chunk2 if x.split(":", 1)[-1].strip()]
        if chunk2:
            chunks.append(f"Dược liệu: {name}\n" + "\n".join(chunk2))

        # 3. Chunk liều dùng + đơn thuốc
        chunk3 = [
            f"Liều dùng: {safe_str(row.get('Liều dùng', '')).strip()}",
            f"Đơn thuốc: {safe_str(row.get('Đơn thuốc', '')).strip()}",
        ]
        chunk3 = [x for x in chunk3 if x.split(":", 1)[-1].strip()]
        if chunk3:
            chunks.append(f"Dược liệu: {name}\n" + "\n".join(chunk3))

        # 4. Chunk tổng hợp cho các truy vấn về triệu chứng, bệnh, công dụng
        chunk4 = []
        if row.get('Bệnh', '') or row.get('Công dụng, chỉ định và phối hợp', '') or row.get('Tính vị, tác dụng', ''):
            chunk4.append(f"Bệnh: {safe_str(row.get('Bệnh', '')).strip()}")
            chunk4.append(f"Công dụng: {safe_str(row.get('Công dụng, chỉ định và phối hợp', '')).strip()}")
            chunk4.append(f"Tính vị: {safe_str(row.get('Tính vị, tác dụng', '')).strip()}")
            chunk4 = [x for x in chunk4 if x.split(":", 1)[-1].strip()]
            if chunk4:
                chunks.append(f"Dược liệu: {name}\n" + "\n".join(chunk4))

    elif type == "bai_thuoc":
        name = safe_str(row.get('ten_bai_thuoc', '')).strip()
        if not name or name.lower() == 'nan':
            return []

        # 1. Chunk nhận diện + chủ trị + triệu chứng + công hiệu + công dụng khác
        chunk1 = [
            f"Bài thuốc: {name}",
            f"Chủ trị: {safe_str(row.get('ten_benh', '')).strip()}",
            f"Triệu chứng: {safe_str(row.get('trieu_chung', '')).strip()}",
            f"Công hiệu: {safe_str(row.get('cong_hieu', '')).strip()}",
            f"Công dụng khác: {safe_str(row.get('cong_dung_khac', '')).strip()}",
        ]
        chunk1 = [x for x in chunk1 if x.split(":", 1)[-1].strip()]
        if chunk1:
            chunks.append("\n".join(chunk1))

        # 2. Chunk thành phần + liều lượng & cách dùng
        chunk2 = [
            f"Thành phần: {safe_str(row.get('nguyen_lieu', '')).strip()}",
            f"Liều lượng & cách dùng: {safe_str(row.get('lieu_luong_cach_dung', '')).strip()}",
        ]
        chunk2 = [x for x in chunk2 if x.split(":", 1)[-1].strip()]
        if chunk2:
            chunks.append(f"Bài thuốc: {name}\n" + "\n".join(chunk2))

        # 3. Chunk lưu ý, chú ý, ghi chú, đối tượng phù hợp, mô tả bệnh
        chunk3 = [
            f"Chú ý: {safe_str(row.get('chu_y', '')).strip()}",
            f"Lưu ý: {safe_str(row.get('luu_y', '')).strip()}",
            f"Ghi chú: {safe_str(row.get('ghi_chu', '')).strip()}",
            f"Đối tượng phù hợp: {safe_str(row.get('doi_tuong_phu_hop', '')).strip()}",
            f"Mô tả bệnh: {safe_str(row.get('mo_ta_benh', '')).strip()}",
        ]
        chunk3 = [x for x in chunk3 if x.split(":", 1)[-1].strip()]
        if chunk3:
            chunks.append(f"Bài thuốc: {name}\n" + "\n".join(chunk3))

        # 4. Chunk tổng hợp cho các truy vấn về nguyên liệu, công hiệu, triệu chứng
        chunk4 = []
        if row.get('nguyen_lieu', '') or row.get('cong_hieu', '') or row.get('trieu_chung', ''):
            chunk4.append(f"Nguyên liệu: {safe_str(row.get('nguyen_lieu', '')).strip()}")
            chunk4.append(f"Công hiệu: {safe_str(row.get('cong_hieu', '')).strip()}")
            chunk4.append(f"Triệu chứng: {safe_str(row.get('trieu_chung', '')).strip()}")
            chunk4 = [x for x in chunk4 if x.split(":", 1)[-1].strip()]
            if chunk4:
                chunks.append(f"Bài thuốc: {name}\n" + "\n".join(chunk4))

    # Trả về tối đa 4 chunk quan trọng nhất, loại chunk rỗng/ngắn
    return [c for c in chunks if len(c.strip()) > 15][:4]

# ==============================================================================
# 2. THUẬT TOÁN HYBRID FUSION (RRF) - Thay thế EnsembleRetriever
# ==============================================================================
def rrf_fusion(results_list, k=30):
    """
    Trộn kết quả từ Vector và Keyword search.
    """
    fused_scores = {}
    doc_map = {}

    for docs in results_list:
        for rank, doc in enumerate(docs):
            doc_str = doc.page_content
            doc_map[doc_str] = doc
            # Công thức Reciprocal Rank Fusion
            score = 1 / (rank + k)
            if doc_str in fused_scores:
                fused_scores[doc_str] += score
            else:
                fused_scores[doc_str] = score

    # Sắp xếp theo điểm giảm dần
    sorted_results = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
    return [doc_map[doc_str] for doc_str, score in sorted_results]

# ==============================================================================
# 3. KHỞI TẠO SEARCH ENGINE (Quan trọng: Đã fix lỗi Model)
# ==============================================================================
def build_search_engine():
    print(f"\n⚙️  [INIT] Đang khởi tạo hệ thống...")
    docs = []
    
    # --- Load dữ liệu ---
    print("   1. Load dữ liệu CSV...")
    if os.path.exists(CSV_CAY_THUOC):
        df = pd.read_csv(CSV_CAY_THUOC, on_bad_lines='skip', encoding='utf-8')
        for _, row in df.iterrows():
            chunks = create_smart_chunks(row, "cay")
            for chunk in chunks:
                docs.append(Document(page_content=chunk, metadata={"source": "cay_thuoc"}))
    
    if os.path.exists(CSV_BAI_THUOC):
        df = pd.read_csv(CSV_BAI_THUOC, on_bad_lines='skip', encoding='utf-8')
        for _, row in df.iterrows():
            chunks = create_smart_chunks(row, "bai_thuoc")
            for chunk in chunks:
                docs.append(Document(page_content=chunk, metadata={"source": "bai_thuoc"}))
    
    print(f"      -> Tổng: {len(docs)} chunks.")

    # --- Vector Index (Fix lỗi IndexError & TypeError ở đây) ---
    print("   2. Tạo Vector Index (FAISS)...")
    
    # Khởi tạo embeddings KHÔNG truyền tham số truncation vào encode_kwargs
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    
    embeddings._client.max_seq_length = 256

    vector_store = FAISS.from_documents(docs, embeddings)
    vector_store.save_local("faiss_index")
    vector_retriever = vector_store.as_retriever(search_kwargs={"k": 10})

    # --- Keyword Index ---
    print("   3. Tạo Keyword Index (BM25)...")
    keyword_retriever = BM25Retriever.from_documents(docs)
    keyword_retriever.k = 10 

    return vector_retriever, keyword_retriever

# ==============================================================================
# 4. HÀM CHECK KẾT QUẢ
# ==============================================================================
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

# ==============================================================================
# 5. CHƯƠNG TRÌNH CHÍNH
# ==============================================================================
def main():
    try:
        vector_retriever, keyword_retriever = build_search_engine()
    except Exception as e:
        print(f"\n❌ LỖI KHỞI TẠO: {e}")
        return

    if not os.path.exists(DATA_BENCHMARK):
        print(f"❌ Không tìm thấy file benchmark: {DATA_BENCHMARK}")
        return
        
    with open(DATA_BENCHMARK, 'r', encoding='utf-8') as f:
        dataset = json.load(f)

    results = []
    print(f"\n🚀 BẮT ĐẦU THỰC NGHIỆM ({len(dataset)} câu)...")
    
    for i, item in enumerate(tqdm(dataset)):
        question = item['question']
        ground_truth = item['answer']
        chunks = []
        rank = 0
        
        try:
            # 1. Retrieve song song
            vec_docs = vector_retriever.invoke(question)
            kw_docs = keyword_retriever.invoke(question)
            
            # 2. Hybrid Fusion
            final_docs = rrf_fusion([vec_docs, kw_docs])
            
            # 3. Top 4
            top_docs = final_docs[:4]
            chunks = [d.page_content for d in top_docs]
            rank_list = []
            evaluated_chunks = []
            for idx, chunk in enumerate(chunks):
                hit = check_match(ground_truth, chunk)
                score = 1.0 if hit else 0.0
                reciprocal = 1/(idx+1) if hit else 0.0
                rank_list.append([idx+1, int(hit), score, reciprocal])
                evaluated_chunks.append([idx+1, score])
            mrr_score = sum(r[3] for r in rank_list) / len(chunks) if chunks else 0.0
            token_usage = len(question.split()) + sum(len(c.split()) for c in chunks)

            # Nếu chưa đủ 4 chunk thì bổ sung chunk rỗng
            while len(chunks) < 4:
                chunks.append("")
                rank_list.append([len(chunks), 0, 0.0, 0.0])
                evaluated_chunks.append([len(chunks), 0.0])

            results.append({
                "id": i,
                "question": question,
                "ground_truth": ground_truth,
                "retrieved_chunks": [{"content": c} for c in chunks],
                "rank": rank_list,
                "mrr_score": mrr_score,
                "evaluated_chunks": evaluated_chunks,
                "token_usage": token_usage
            })
            
        except Exception:
            pass
            
    # Lưu kết quả
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # In báo cáo
    if len(results) > 0:
        # Hit: có ít nhất một chunk đúng trong top 4
        hits = sum(1 for r in results if any(x[1] == 1 for x in r['rank']))
        # MRR: trung bình mrr_score
        mrr = sum(r['mrr_score'] for r in results) / len(results)
        print("\n" + "="*50)
        print(f"✅ Hit Rate: {hits}/{len(results)} ({hits/len(results):.2%})")
        print(f"✅ MRR:      {mrr:.4f}")
        print("="*50)

if __name__ == "__main__":
    main()
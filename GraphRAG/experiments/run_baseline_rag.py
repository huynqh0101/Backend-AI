import json
import pandas as pd
import os
from tqdm import tqdm

# Thư viện Vector Search
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
# ✅ THÊM THƯ VIỆN CẮT VĂN BẢN
from langchain_text_splitters import RecursiveCharacterTextSplitter

# --- CẤU HÌNH ĐƯỜNG DẪN ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_BENCHMARK = os.path.join(BASE_DIR, '../../data/benchmark/1hop.json')
CSV_CAY_THUOC = os.path.join(BASE_DIR, '../../data/cay_thuoc.csv')
CSV_BAI_THUOC = os.path.join(BASE_DIR, '../../data/data_translated.csv')
OUTPUT_FILE = os.path.join(BASE_DIR, 'ket_qua_baseline_rag.json')

# --- CẤU HÌNH MODEL ---
EMBEDDING_MODEL_NAME = "dangvantuan/vietnamese-embedding"

def build_baseline_rag():
    print(f"\n🔄 [Baseline] Đang xử lý dữ liệu và tạo Vector Index với model '{EMBEDDING_MODEL_NAME}'...")
    raw_docs = []
    
    # --- 1. XỬ LÝ CÂY THUỐC ---
    if os.path.exists(CSV_CAY_THUOC):
        try:
            df = pd.read_csv(CSV_CAY_THUOC, on_bad_lines='skip', encoding='utf-8')
            print(f"   - Đã đọc {len(df)} dòng Cây thuốc.")
            
            for _, row in df.iterrows():
                name = str(row.get('Tên chính', '')).strip()
                if not name or name.lower() == 'nan': continue
                
                info_parts = [f"Tên cây thuốc: {name}"]
                if pd.notna(row.get('Tên khác')): info_parts.append(f"Tên gọi khác: {row.get('Tên khác')}")
                if pd.notna(row.get('Công dụng, chỉ định và phối hợp')): info_parts.append(f"Công dụng: {row.get('Công dụng, chỉ định và phối hợp')}")
                if pd.notna(row.get('Bệnh')): info_parts.append(f"Chữa bệnh: {row.get('Bệnh')}")
                if pd.notna(row.get('Mô tả')): info_parts.append(f"Mô tả: {row.get('Mô tả')}")
                if pd.notna(row.get('Bộ phận dùng')): info_parts.append(f"Bộ phận dùng: {row.get('Bộ phận dùng')}")
                if pd.notna(row.get('Tính vị, tác dụng')): info_parts.append(f"Tính vị: {row.get('Tính vị, tác dụng')}")
                if pd.notna(row.get('Đơn thuốc')): info_parts.append(f"Đơn thuốc: {row.get('Đơn thuốc')}")

                full_text = "\n".join(info_parts)
                raw_docs.append(Document(page_content=full_text, metadata={"source": "cay_thuoc", "id": name}))
        except Exception as e:
            print(f"⚠️ Lỗi đọc file Cây thuốc: {e}")

    # --- 2. XỬ LÝ BÀI THUỐC ---
    if os.path.exists(CSV_BAI_THUOC):
        try:
            df = pd.read_csv(CSV_BAI_THUOC, on_bad_lines='skip', encoding='utf-8')
            print(f"   - Đã đọc {len(df)} dòng Bài thuốc.")
            
            for _, row in df.iterrows():
                name = str(row.get('ten_bai_thuoc', '')).strip()
                if not name or name.lower() == 'nan': continue
                
                info_parts = [f"Tên bài thuốc: {name}"]
                if pd.notna(row.get('ten_benh')): info_parts.append(f"Chủ trị bệnh: {row.get('ten_benh')}")
                if pd.notna(row.get('trieu_chung')): info_parts.append(f"Triệu chứng: {row.get('trieu_chung')}")
                if pd.notna(row.get('cong_hieu')): info_parts.append(f"Công hiệu: {row.get('cong_hieu')}")
                if pd.notna(row.get('nguyen_lieu')): info_parts.append(f"Thành phần: {row.get('nguyen_lieu')}")
                if pd.notna(row.get('lieu_luong_cach_dung')): info_parts.append(f"Cách dùng: {row.get('lieu_luong_cach_dung')}")

                full_text = "\n".join(info_parts)
                raw_docs.append(Document(page_content=full_text, metadata={"source": "bai_thuoc", "id": name}))
        except Exception as e:
            print(f"⚠️ Lỗi đọc file Bài thuốc: {e}")
            
    if not raw_docs:
        print("❌ Không có dữ liệu!")
        return None

    # --- ✅ BƯỚC QUAN TRỌNG: CẮT NHỎ VĂN BẢN (SPLITTING) ---
    # Model dangvantuan chỉ chịu được khoảng 256-512 từ.
    # Ta cắt thành các đoạn 400 ký tự, chồng lấn 50 ký tự để giữ ngữ cảnh.
    print(f"   - Đang cắt nhỏ {len(raw_docs)} tài liệu gốc...")
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,      # Kích thước mỗi chunk (đủ nhỏ để không lỗi model)
        chunk_overlap=50,    # Phần chồng lấn để không mất ý ở chỗ cắt
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    
    final_docs = text_splitter.split_documents(raw_docs)
    print(f"   -> Đã tạo ra {len(final_docs)} chunks nhỏ.")

    # --- TẠO VECTOR STORE ---
    print("   - Đang tạo Embeddings (dangvantuan/vietnamese-embedding)...")
    
    # Thêm encode_kwargs để ép model chạy trên CPU nếu cần và chuẩn hóa vector
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={'device': 'cpu'}, 
        encode_kwargs={'normalize_embeddings': True} 
    )
    
    # Nạp các chunks ĐÃ CẮT vào FAISS
    vector_store = FAISS.from_documents(final_docs, embeddings)
    
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})
    print("✅ [Baseline] Hoàn tất.")
    return retriever

def check_match(ground_truth, chunk):
    chunk_lower = str(chunk).lower()
    if isinstance(ground_truth, list):
        for ans in ground_truth:
            if str(ans).lower() in chunk_lower: return True
        return False
    ans_lower = str(ground_truth).lower()
    if ans_lower in chunk_lower: return True
    keywords = [k.strip() for k in ans_lower.split(',') if len(k.strip()) > 2]
    match_count = sum(1 for k in keywords if k in chunk_lower)
    return keywords and (match_count / len(keywords) > 0.5)

def get_rank(ground_truth, chunks):
    if not chunks: return 0
    for i, chunk in enumerate(chunks):
        if check_match(ground_truth, chunk): return i + 1
    return 0

def main():
    baseline_system = build_baseline_rag()
    if not baseline_system: return

    if not os.path.exists(DATA_BENCHMARK):
        print(f"❌ Không tìm thấy file: {DATA_BENCHMARK}")
        return
        
    with open(DATA_BENCHMARK, 'r', encoding='utf-8') as f:
        dataset = json.load(f)

    results = []
    print(f"\n🚀 BẮT ĐẦU THỰC NGHIỆM BASELINE RAG (Tổng: {len(dataset)} câu)...")
    
    for i, item in enumerate(tqdm(dataset)):
        question = item['question']
        ground_truth = item['answer']
        
        b_chunks = []
        b_rank = 0
        
        if baseline_system:
            # Xử lý lỗi nếu văn bản quá dài lúc query (dù hiếm khi xảy ra với query)
            try:
                b_docs = baseline_system.invoke(question)
                b_chunks = [d.page_content for d in b_docs]
                b_rank = get_rank(ground_truth, b_chunks)
            except Exception as e:
                print(f"Lỗi query câu {i}: {e}")
            
        results.append({
            "id": i,
            "question": question,
            "ground_truth": ground_truth,
            "baseline": {"rank": b_rank, "hit": b_rank > 0, "chunks": b_chunks}
        })

    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    total = len(results)
    if total > 0:
        b_hits = sum(1 for r in results if r['baseline']['hit'])
        b_mrr = sum((1/r['baseline']['rank']) for r in results if r['baseline']['rank'] > 0) / total
        
        print("\n" + "="*50)
        print("📊 KẾT QUẢ ĐÁNH GIÁ BASELINE RAG (Đã fix lỗi Length)")
        print("="*50)
        print(f"1. Hit Rate: {b_hits}/{total} ({(b_hits/total)*100:.1f}%)")
        print(f"2. MRR: {b_mrr:.3f}")
        print("="*50)
        print(f"📄 File kết quả: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
import os
import re
from openai import OpenAI
from neo4j import GraphDatabase
from dotenv import load_dotenv

load_dotenv()

BASE_URL = "https://mkp-api.fptcloud.com"
API_KEY = os.getenv("FPT_API_KEY")
MODEL_NAME = "Llama-3.3-70B-Instruct"

NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USER = os.getenv("NEO4J_USER")
NEO4J_PASS = os.getenv("NEO4J_PASS")
NEO4J_AUTH = (NEO4J_USER, NEO4J_PASS)

# Khởi tạo Client
client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
driver = GraphDatabase.driver(NEO4J_URI, auth=NEO4J_AUTH)

KG_SCHEMA = """
NODES:
- CÂY_THUỐC {tên_chính, tên_khoa_học, mô_tả, tính_vị_tác_dụng, công_dụng, liều_dùng, nơi_sống_thu_hái, thành_phần_hóa_học, đơn_thuốc}
- TÊN_KHÁC {tên}
- HỌ_THỰC_VẬT {tên_họ}
- BỘ_PHẬN_DÙNG {tên_bộ_phận}
- BÀI_THUỐC {tên_bài_thuốc, liều_lượng_cách_dùng, chú_ý, ghi_chú, đối_tượng_phù_hợp, lưu_ý, công_dụng_khác}
- NGUYÊN_LIỆU {tên_nguyên_liệu}
- BỆNH {tên_bệnh, mô_tả, mã_bệnh}
- TRIỆU_CHỨNG {mô_tả}
- CÔNG_HIỆU {tên_công_hiệu}

RELATIONSHIPS:
- (CÂY_THUỐC)-[:CÒN_GỌI_LÀ]->(TÊN_KHÁC)
- (CÂY_THUỐC)-[:THUỘC_HỌ]->(HỌ_THỰC_VẬT)
- (CÂY_THUỐC)-[:SỬ_DỤNG_BỘ_PHẬN]->(BỘ_PHẬN_DÙNG)
- (CÂY_THUỐC)-[:ĐIỀU_TRỊ]->(BỆNH)
- (BÀI_THUỐC)-[:ĐIỀU_TRỊ]->(BỆNH)
- (BÀI_THUỐC)-[:TRỊ_TRIỆU_CHỨNG]->(TRIỆU_CHỨNG)
- (BÀI_THUỐC)-[:CÓ_CÔNG_HIỆU]->(CÔNG_HIỆU)
- (BÀI_THUỐC)-[:CHỨA_NGUYÊN_LIỆU]->(NGUYÊN_LIỆU)
- (BỆNH)-[:CÓ_TRIỆU_CHỨNG]->(TRIỆU_CHỨNG)
- (NGUYÊN_LIỆU)-[:LÀ_DƯỢC_LIỆU_TỪ]->(CÂY_THUỐC)
"""

def fpt_generate_cypher(question, schema):
    """Sinh câu lệnh Cypher từ câu hỏi tự nhiên sử dụng Llama-3.3-70B-Instruct"""
    
    system_prompt = f"""
Bạn là chuyên gia Neo4j Cypher. Nhiệm vụ: Viết câu truy vấn Cypher chính xác để trả lời câu hỏi.

QUY TẮC TUYỆT ĐỐI:
1. CHỈ trả về mã Cypher. KHÔNG giải thích, KHÔNG thêm lời dẫn.
2. Đặt code trong block markdown: ```cypher ... ```
3. LUÔN dùng hàm `toLower()` cho cả hai vế so sánh chuỗi.
4. Dùng toán tử `=` (BẰNG CHÍNH XÁC) khi tìm theo tên cây cụ thể.
   VD: "Cây Đề", "Cây actisô" → WHERE toLower(c.tên_chính) = toLower('đề')
5. CHỈ dùng `CONTAINS` khi câu hỏi có "gồm", "có những", "chứa" hoặc tìm theo họ thực vật.
   VD: "Họ Lan có những cây nào?" → WHERE ... CONTAINS toLower('lan')
6. CHỈ viết MỘT câu truy vấn duy nhất.

SCHEMA:
{schema}

VÍ DỤ (FEW-SHOT):

Q: "Cây tre còn gọi là gì?"
A: MATCH (c:CÂY_THUỐC)-[:CÒN_GỌI_LÀ]->(t:TÊN_KHÁC) WHERE toLower(c.tên_chính) = toLower('tre') RETURN t.tên

Q: "Cây cam thảo thuộc họ nào?"
A: MATCH (c:CÂY_THUỐC)-[:THUỘC_HỌ]->(h:HỌ_THỰC_VẬT) WHERE toLower(c.tên_chính) = toLower('cam thảo') RETURN h.tên_họ

Q: "Bộ phận dùng của cây actisô là gì?"
A: MATCH (c:CÂY_THUỐC)-[:SỬ_DỤNG_BỘ_PHẬN]->(bp:BỘ_PHẬN_DÙNG) WHERE toLower(c.tên_chính) = toLower('actisô') RETURN bp.tên_bộ_phận

Q: "Phần nào của cây Đề được dùng làm thuốc?"
A: MATCH (c:CÂY_THUỐC)-[:SỬ_DỤNG_BỘ_PHẬN]->(bp:BỘ_PHẬN_DÙNG) WHERE toLower(c.tên_chính) = toLower('đề') RETURN bp.tên_bộ_phận

Q: "Huyết rồng có tính vị gì?"
A: MATCH (c:CÂY_THUỐC) WHERE toLower(c.tên_chính) = toLower('huyết rồng') RETURN c.tính_vị_tác_dụng

Q: "Bài thuốc mướp hầm thịt nạc gồm những gì?"
A: MATCH (bt:BÀI_THUỐC)-[:CHỨA_NGUYÊN_LIỆU]->(nl:NGUYÊN_LIỆU)
   WHERE toLower(bt.tên_bài_thuốc) CONTAINS toLower('mướp hầm thịt nạc')
   RETURN nl.tên_nguyên_liệu

Q: "Bài thuốc mướp hầm thịt nạc có nguyên liệu là gì?"
A: MATCH (bt:BÀI_THUỐC)-[:CHỨA_NGUYÊN_LIỆU]->(nl:NGUYÊN_LIỆU)
   WHERE toLower(bt.tên_bài_thuốc) CONTAINS toLower('mướp hầm thịt nạc')
   RETURN nl.tên_nguyên_liệu

Q: "Cây actisô có chứa chất gì?"
A: MATCH (c:CÂY_THUỐC) WHERE toLower(c.tên_chính) = toLower('actisô') RETURN c.thành_phần_hóa_học

Q: "Cây Dây lá bạc có tác dụng gì?"
A: MATCH (c:CÂY_THUỐC) WHERE toLower(c.tên_chính) = toLower('dây lá bạc') RETURN c.tính_vị_tác_dụng, c.công_dụng

Q: "Cây đại thuộc họ thực vật nào?"
A: MATCH (c:CÂY_THUỐC)-[:THUỘC_HỌ]->(h:HỌ_THỰC_VẬT) WHERE toLower(c.tên_chính) = toLower('đại') RETURN h.tên_họ

Q: "Cây đại sử dụng bộ phận nào?"
A: MATCH (c:CÂY_THUỐC)-[:SỬ_DỤNG_BỘ_PHẬN]->(b:BỘ_PHẬN_DÙNG) WHERE toLower(c.tên_chính) = toLower('đại') RETURN b.tên_bộ_phận

Q: "Cây đại còn gọi là gì?"
A: MATCH (c:CÂY_THUỐC)-[:CÒN_GỌI_LÀ]->(t:TÊN_KHÁC) WHERE toLower(c.tên_chính) = toLower('đại') RETURN t.tên

Q: "Cây đại có công dụng gì?"
A: MATCH (c:CÂY_THUỐC) WHERE toLower(c.tên_chính) = toLower('đại') RETURN c.công_dụng

Q: "Họ Lan - orchidaceae có những cây thuốc nào?"
A: MATCH (h:HỌ_THỰC_VẬT)<-[:THUỘC_HỌ]-(c:CÂY_THUỐC) 
   WHERE toLower(h.tên_họ) CONTAINS toLower('lan') OR toLower(h.tên_họ) CONTAINS toLower('orchidaceae') 
   RETURN c.tên_chính

Q: "Bài thuốc Thanh nhiệt giải độc gồm những nguyên liệu nào?"
A: MATCH (bt:BÀI_THUỐC)-[:CHỨA_NGUYÊN_LIỆU]->(nl:NGUYÊN_LIỆU) WHERE toLower(bt.tên_bài_thuốc) = toLower('Thanh nhiệt giải độc') RETURN nl.tên_nguyên_liệu

Q: "Nguyên liệu củ cải lấy từ cây gì?"
A: MATCH (n:NGUYÊN_LIỆU)-[:LÀ_DƯỢC_LIỆU_TỪ]->(c:CÂY_THUỐC) WHERE toLower(n.tên_nguyên_liệu) = toLower('củ cải') RETURN c.tên_chính

Q: "Cây đại dùng để điều trị bệnh gì?"
A: MATCH (c:CÂY_THUỐC)-[:ĐIỀU_TRỊ]->(b:BỆNH) WHERE toLower(c.tên_chính) = toLower('đại') RETURN b.tên_bệnh

Q: "Bài thuốc Thanh nhiệt giải độc điều trị bệnh gì?"
A: MATCH (bt:BÀI_THUỐC)-[:ĐIỀU_TRỊ]->(b:BỆNH) WHERE toLower(bt.tên_bài_thuốc) = toLower('Thanh nhiệt giải độc') RETURN b.tên_bệnh

Q: "Nấm tán da cam dùng phần nào của cây?"
A: MATCH (c:CÂY_THUỐC)-[:SỬ_DỤNG_BỘ_PHẬN]->(bp:BỘ_PHẬN_DÙNG) WHERE toLower(c.tên_chính) = toLower('Nấm tán da cam') RETURN bp.tên_bộ_phận
"""
    user_prompt = f"Câu hỏi: {question}"
    
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.1,
            max_tokens=1024
        )
        
        raw_content = response.choices[0].message.content.strip()
        
        # --- XỬ LÝ OUTPUT CỦA Llama-3.3-70B-Instruct ---
        
        # 1. Loại bỏ thẻ <think>...</think> (Phần suy luận nháp của model)
        clean_content = re.sub(r'<think>.*?</think>', '', raw_content, flags=re.DOTALL).strip()
        
        # 2. Trích xuất code từ Markdown ```cypher ... ```
        match = re.search(r"```(?:cypher)?(.*?)```", clean_content, re.DOTALL)
        if match:
            cypher_query = match.group(1).strip()
        else:
            # Nếu không có markdown, cố gắng lấy dòng bắt đầu bằng MATCH
            lines = [line.strip() for line in clean_content.split('\n') if line.strip()]
            cypher_lines = [l for l in lines if not l.startswith('//')]
            cypher_query = '\n'.join(cypher_lines).strip()

        # 3. Chặn lỗi lặp query (lấy phần trước dấu chấm phẩy đầu tiên nếu có)
        if ";" in cypher_query:
            cypher_query = cypher_query.split(";")[0]
            
        return cypher_query

    except Exception as e:
        print(f"❌ Lỗi gọi API FPT: {e}")
        return ""

def run_query(cypher, database="dongyi"):
    if not cypher: return []
    try:
        with driver.session(database=database) as session:
            result = session.run(cypher)
            return [dict(record) for record in result]
    except Exception as e:
        print(f"❌ Lỗi thực thi Cypher: {e}")
        return []

def llm_generate_answer(question, results, custom_prompt=None):
    context = "\n".join([str(r) for r in results])
    
    #Hãy trả lời cho câu hỏi của người dùng bằng định dạng Markdown 
    prompt = custom_prompt or f"""
Bạn là trợ lý Đông y. Dựa trên thông tin sau từ cơ sở dữ liệu Neo4j, hãy luôn trả lời tôi bằng tiếng Việt.

Yêu cầu:
- Trình bày đầy đủ, rõ ràng các thông tin liên quan.
- Trả lời thân thiện, dễ hiểu cho người không chuyên.

Câu hỏi: {question}

Thông tin truy vấn:
{context}

Chỉ trả lời, không giải thích cách truy vấn.
"""
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": prompt}
        ],
        temperature=0.5,
        max_tokens=700
    )
    return response.choices[0].message.content.strip()

def main():
    print(f"\n🚀 HỆ THỐNG TRA CỨU ĐÔNG Y (Model: {MODEL_NAME})")
    print("   Sẵn sàng! Gõ 'exit' để thoát.")
    print("-" * 60)
    
    try:
        while True:
            question = input("\n💬 Câu hỏi của bạn: ").strip()
            if not question: continue
            if question.lower() in ["exit", "quit"]:
                print("👋 Tạm biệt!")
                break
            
            print("⏳ Đang suy luận và sinh query...")
            cypher = fpt_generate_cypher(question, KG_SCHEMA)
            
            if cypher:
                print(f"\n🔹 Generated Cypher:\n{cypher}")
                print("-" * 30)
                
                results = run_query(cypher)
                
                if results:
                    print(f"✅ Tìm thấy {len(results)} kết quả:")
                    for idx, res in enumerate(results):
                        print(f" {idx+1}. {res}")
                    #Sinh câu trả lời tự nhiên từ LLM
                    answer = llm_generate_answer(question, results)
                    print("\n📝 Trả lời:")
                    print(answer)
                else:
                    print("⚠️  Query chạy thành công nhưng không tìm thấy dữ liệu nào phù hợp.")
            else:
                print("⚠️  Không thể sinh câu lệnh truy vấn.")
                
    except KeyboardInterrupt:
        print("\n👋 Đã dừng chương trình.")
    finally:
        driver.close()

if __name__ == "__main__":
    main()
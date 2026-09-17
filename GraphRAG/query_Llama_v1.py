import os
import re
from openai import OpenAI
from neo4j import GraphDatabase
from dotenv import load_dotenv

load_dotenv()

BASE_URL = "https://mkp-api.fptcloud.jp"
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
SCHEMA ĐỒ THỊ TRI THỨC ĐÔNG Y (CHI TIẾT):

NODES:
- CÂY_THUỐC {
    tên_chính, tên_khoa_học, mô_tả, tính_vị_tác_dụng, công_dụng, liều_dùng, nơi_sống_thu_hái, thành_phần_hóa_học, đơn_thuốc
}
- TÊN_KHÁC {tên}
- HỌ_THỰC_VẬT {tên_họ}
- BỘ_PHẬN_DÙNG {tên_bộ_phận}
- BỆNH {tên_bệnh, mô_tả, mã_bệnh}
- TRIỆU_CHỨNG {mô_tả}
- BÀI_THUỐC {
    tên_bài_thuốc, liều_lượng_cách_dùng, chú_ý, ghi_chú, đối_tượng_phù_hợp, lưu_ý, công_dụng_khác
}
- NGUYÊN_LIỆU {tên_nguyên_liệu}
- CÔNG_HIỆU {tên_công_hiệu}
- CÔNG_DỤNG {mô_tả}

RELATIONSHIPS:
- (CÂY_THUỐC)-[:CÒN_GỌI_LÀ]->(TÊN_KHÁC)
- (CÂY_THUỐC)-[:THUỘC_HỌ]->(HỌ_THỰC_VẬT)
- (CÂY_THUỐC)-[:SỬ_DỤNG_BỘ_PHẬN]->(BỘ_PHẬN_DÙNG)
- (CÂY_THUỐC)-[:ĐIỀU_TRỊ]->(BỆNH)
- (CÂY_THUỐC)-[:CÓ_CÔNG_DỤNG]->(CÔNG_DỤNG)
- (NGUYÊN_LIỆU)-[:LÀ_DƯỢC_LIỆU_TỪ]->(CÂY_THUỐC)
- (BÀI_THUỐC)-[:ĐIỀU_TRỊ]->(BỆNH)
- (BÀI_THUỐC)-[:CẢI_THIỆN_TRIỆU_CHỨNG]->(TRIỆU_CHỨNG)
- (BÀI_THUỐC)-[:CÓ_CÔNG_HIỆU]->(CÔNG_HIỆU)
- (BÀI_THUỐC)-[:CHỨA_NGUYÊN_LIỆU {liều_lượng}]->(NGUYÊN_LIỆU)
- (BỆNH)-[:CÓ_TRIỆU_CHỨNG]->(TRIỆU_CHỨNG)

LƯU Ý QUAN TRỌNG:
- Một số thuộc tính có thể rỗng hoặc thiếu, cần kiểm tra kỹ khi truy vấn.
- Một node có thể có nhiều quan hệ cùng loại (VD: một cây thuốc có nhiều tên khác, một bài thuốc chứa nhiều nguyên liệu).
- Quan hệ [:CHỨA_NGUYÊN_LIỆU] có thuộc tính liều_lượng (nếu có).
- Một NGUYÊN_LIỆU có thể liên kết với nhiều CÂY_THUỐC qua [:LÀ_DƯỢC_LIỆU_TỪ].
- Một BỆNH có thể có nhiều TRIỆU_CHỨNG.
- Một BÀI_THUỐC có thể điều trị nhiều BỆNH, trị nhiều TRIỆU_CHỨNG, có nhiều CÔNG_HIỆU.
- Một số trường hợp tên bệnh, nguyên liệu, bộ phận... là danh sách (phải tách ra từng node riêng biệt).
- Khi so sánh chuỗi, luôn dùng toLower() để tránh lỗi phân biệt hoa/thường.
- Một số trường hợp dữ liệu có thể bị trùng lặp tên, cần truy vấn bao quát.
- Nếu tên bài thuốc hoặc nguyên liệu trong câu hỏi có nhiều thành phần (có thể phân tách bởi dấu phẩy, dấu chấm phẩy, hoặc từ "và"), hãy sinh truy vấn so khớp từng thành phần với tên trong database, dùng nhiều điều kiện CONTAINS hoặc REGEX.
- Ví dụ: Nếu người dùng hỏi "canh rau hẹ tiết lợn", hãy sinh truy vấn tìm các bài thuốc có tên chứa cả "rau hẹ" và "tiết lợn" (không cần đúng thứ tự, có thể có dấu phẩy hoặc không).
HÃY LUÔN TUÂN THỦ ĐÚNG CẤU TRÚC VÀ QUAN HỆ TRÊN KHI SINH QUERY CYPHER.
"""

def fpt_generate_cypher(question, schema):
    """Sinh câu lệnh Cypher từ câu hỏi tự nhiên sử dụng Llama-3.3-70B-Instruct"""
    
    system_prompt = f"""
Bạn là chuyên gia Neo4j Cypher. Nhiệm vụ: Viết câu truy vấn Cypher chính xác để trả lời câu hỏi.

QUY TẮC TUYỆT ĐỐI:
1. CHỈ trả về mã Cypher. KHÔNG giải thích, KHÔNG thêm lời dẫn.
2. Đặt code trong block markdown: ```cypher ... ```
3. LUÔN dùng hàm `toLower()` cho cả hai vế so sánh chuỗi.
   VD: `WHERE toLower(n.tên) CONTAINS toLower('...')`
4. CHỈ viết MỘT câu truy vấn duy nhất.

SCHEMA:
{schema}

VÍ DỤ (FEW-SHOT):

Q: "Cây tre còn gọi là gì?"
A: MATCH (c:CÂY_THUỐC)-[:CÒN_GỌI_LÀ]->(t:TÊN_KHÁC) WHERE toLower(c.tên_chính) CONTAINS toLower('tre') RETURN t.tên

Q: "Cây cam thảo thuộc họ nào?"
A: MATCH (c:CÂY_THUỐC)-[:THUỘC_HỌ]->(h:HỌ_THỰC_VẬT) WHERE toLower(c.tên_chính) = toLower('cam thảo') RETURN h.tên_họ

Q: "Bộ phận dùng của cây actisô là gì?"
A: MATCH (c:CÂY_THUỐC)-[:SỬ_DỤNG_BỘ_PHẬN]->(bp:BỘ_PHẬN_DÙNG) WHERE toLower(c.tên_chính) CONTAINS toLower('actisô') RETURN bp.tên_bộ_phận

Q: "Bài thuốc mướp hầm thịt nạc gồm những gì?"
A: MATCH (bt:BÀI_THUỐC)-[:CHỨA_NGUYÊN_LIỆU]->(nl:NGUYÊN_LIỆU)
   WHERE toLower(bt.tên_bài_thuốc) CONTAINS toLower('mướp hầm thịt nạc')
   RETURN nl.tên_nguyên_liệu

Q: "Bài thuốc mướp hầm thịt nạc có nguyên liệu là gì?"
A: MATCH (bt:BÀI_THUỐC)-[:CHỨA_NGUYÊN_LIỆU]->(nl:NGUYÊN_LIỆU)
   WHERE toLower(bt.tên_bài_thuốc) CONTAINS toLower('mướp hầm thịt nạc')
   RETURN nl.tên_nguyên_liệu

Q: "Cây actisô có chứa chất gì?"
A: MATCH (c:CÂY_THUỐC) WHERE toLower(c.tên_chính) CONTAINS toLower('actisô') RETURN c.thành_phần_hóa_học

Q: "Cây Dây lá bạc có tác dụng gì?"
A: MATCH (c:CÂY_THUỐC) WHERE toLower(c.tên_chính) CONTAINS toLower('dây lá bạc') RETURN c.tính_vị_tác_dụng, c.công_dụng

Q: "Cây đại thuộc họ thực vật nào?"
A: MATCH (c:CÂY_THUỐC)-[:THUỘC_HỌ]->(h:HỌ_THỰC_VẬT) WHERE toLower(c.tên_chính) = toLower('đại') RETURN h.tên_họ

Q: "Cây đại sử dụng bộ phận nào?"
A: MATCH (c:CÂY_THUỐC)-[:SỬ_DỤNG_BỘ_PHẬN]->(b:BỘ_PHẬN_DÙNG) WHERE toLower(c.tên_chính) = toLower('đại') RETURN b.tên_bộ_phận

Q: "Cây đại còn gọi là gì?"
A: MATCH (c:CÂY_THUỐC)-[:CÒN_GỌI_LÀ]->(t:TÊN_KHÁC) WHERE toLower(c.tên_chính) = toLower('đại') RETURN t.tên

Q: "Cây đại có công dụng gì?"
A: MATCH (c:CÂY_THUỐC) WHERE toLower(c.tên_chính) = toLower('đại') RETURN c.công_dụng

Q: "Bài thuốc Thanh nhiệt giải độc gồm những nguyên liệu nào?"
A: MATCH (bt:BÀI_THUỐC)-[:CHỨA_NGUYÊN_LIỆU]->(nl:NGUYÊN_LIỆU) WHERE toLower(bt.tên_bài_thuốc) = toLower('Thanh nhiệt giải độc') RETURN nl.tên_nguyên_liệu

Q: "Nguyên liệu củ cải lấy từ cây gì?"
A: MATCH (n:NGUYÊN_LIỆU)-[:LÀ_DƯỢC_LIỆU_TỪ]->(c:CÂY_THUỐC) WHERE toLower(n.tên_nguyên_liệu) = toLower('củ cải') RETURN c.tên_chính

Q: "Cây đại dùng để điều trị bệnh gì?"
A: MATCH (c:CÂY_THUỐC)-[:ĐIỀU_TRỊ]->(b:BỆNH) WHERE toLower(c.tên_chính) = toLower('đại') RETURN b.tên_bệnh

Q: "Bài thuốc Thanh nhiệt giải độc điều trị bệnh gì?"
A: MATCH (bt:BÀI_THUỐC)-[:ĐIỀU_TRỊ]->(b:BỆNH) WHERE toLower(bt.tên_bài_thuốc) = toLower('Thanh nhiệt giải độc') RETURN b.tên_bệnh
"""
    user_prompt = f"Câu hỏi: {question}"
    
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.1, # Giữ thấp để code ổn định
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
    print(f"\nHỆ THỐNG TRA CỨU ĐÔNG Y (Model: {MODEL_NAME})")
    print("   Sẵn sàng! Gõ 'exit' để thoát.")
    print("-" * 60)
    
    try:
        while True:
            question = input("\nCâu hỏi của bạn: ").strip()
            if not question: continue
            if question.lower() in ["exit", "quit"]:
                print("👋 Tạm biệt!")
                break
            
            print("Đang suy luận và sinh query...")
            cypher = fpt_generate_cypher(question, KG_SCHEMA)
            
            if cypher:
                print(f"\n🔹 Generated Cypher:\n{cypher}")
                print("-" * 30)
                
                results = run_query(cypher)
                
                if results:
                    print(f"Tìm thấy {len(results)} kết quả:")
                    for idx, res in enumerate(results):
                        print(f" {idx+1}. {res}")
                    #Sinh câu trả lời tự nhiên từ LLM
                    answer = llm_generate_answer(question, results)
                    print("\nTrả lời:")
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
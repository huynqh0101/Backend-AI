from neo4j import GraphDatabase
from dotenv import load_dotenv
import os

load_dotenv()

# Cấu hình Neo4j
URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
AUTH = (os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", "huy1552004"))

def create_fulltext_index():
    driver = GraphDatabase.driver(URI, auth=AUTH)
    with driver.session() as session:
        print("⏳ Đang tạo Full-text Index... (Vui lòng đợi)")
        
        # 1. Xóa index cũ nếu có (để cập nhật mới)
        try:
            session.run("DROP INDEX dongyi_search IF EXISTS")
        except Exception:
            pass
            
        # 2. Tạo Index mới bao phủ TẤT CẢ các tên quan trọng
        # Index này sẽ tìm trong: Tên cây, Tên bài thuốc, Tên bệnh, Triệu chứng, Nguyên liệu, Tên khác
        query = """
        CREATE FULLTEXT INDEX dongyi_search FOR (n:CÂY_THUỐC|BÀI_THUỐC|BỆNH|TRIỆU_CHỨNG|NGUYÊN_LIỆU|TÊN_KHÁC) 
        ON EACH [n.tên_chính, n.tên_bài_thuốc, n.tên_bệnh, n.mô_tả, n.tên_nguyên_liệu, n.tên]
        """
        session.run(query)
        print("Đã tạo Index 'dongyi_search' thành công!")
        print("Bây giờ bạn có thể tìm kiếm thông minh với độ chính xác cao.")
    
    driver.close()

if __name__ == "__main__":
    create_fulltext_index()
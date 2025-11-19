"""
Export tất cả dữ liệu từ Knowledge Graph V5 ra CSV files
"""
from neo4j import GraphDatabase
import csv
import os
from datetime import datetime

NEO4J_URI = "neo4j://localhost:7687"
NEO4J_USERNAME = "neo4j"
NEO4J_PASSWORD = "huy1552004"
NEO4J_DATABASE = "dongyi"

# Tạo thư mục output
OUTPUT_DIR = "GraphRAG/export_data"
os.makedirs(OUTPUT_DIR, exist_ok=True)

driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))

def run_query(query, params=None):
    """Execute Cypher query"""
    with driver.session(database=NEO4J_DATABASE) as session:
        result = session.run(query, params or {})
        return [dict(record) for record in result]

def export_to_csv(data, filename, fieldnames):
    """Export data to CSV file"""
    filepath = os.path.join(OUTPUT_DIR, filename)
    
    if not data:
        print(f"   ⚠️  Không có dữ liệu cho {filename}")
        return
    
    with open(filepath, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(data)
    
    print(f"   ✅ Đã xuất {len(data)} dòng → {filename}")

print("=" * 70)
print("📤 EXPORT KNOWLEDGE GRAPH V5 DATA")
print("=" * 70)
print(f"📁 Output folder: {OUTPUT_DIR}\n")

# ========== 1. CÂY THUỐC ==========
print("1. 🌿 EXPORT CÂY THUỐC...")
cay_thuoc = run_query("""
    MATCH (c:CÂY_THUỐC)
    OPTIONAL MATCH (c)-[:CÒN_GỌI_LÀ]->(a:TÊN_KHÁC)
    OPTIONAL MATCH (c)-[:THUỘC_HỌ]->(h:HỌ_THỰC_VẬT)
    OPTIONAL MATCH (c)-[:SỬ_DỤNG_BỘ_PHẬN]->(p:BỘ_PHẬN_DÙNG)
    
    WITH c, 
         collect(DISTINCT a.tên) AS ten_khac,
         collect(DISTINCT h.tên_họ)[0] AS ho,
         collect(DISTINCT p.tên_bộ_phận) AS bo_phan
    
    RETURN 
        c.tên_chính AS ten_chinh,
        c.tên_khoa_học AS ten_khoa_hoc,
        ten_khac,
        ho,
        c.mô_tả AS mo_ta,
        c.tính_vị_tác_dụng AS tinh_vi_tac_dung,
        c.công_dụng AS cong_dung,
        c.liều_dùng AS lieu_dung,
        bo_phan
    ORDER BY c.tên_chính
""")

# Format lists as strings
for item in cay_thuoc:
    item['ten_khac'] = ', '.join(item['ten_khac']) if item['ten_khac'] else ''
    item['bo_phan'] = ', '.join(item['bo_phan']) if item['bo_phan'] else ''

export_to_csv(cay_thuoc, 'cay_thuoc.csv', 
    ['ten_chinh', 'ten_khoa_hoc', 'ten_khac', 'ho', 'mo_ta', 
     'tinh_vi_tac_dung', 'cong_dung', 'lieu_dung', 'bo_phan'])

# ========== 2. BÀI THUỐC ==========
print("\n2. 💊 EXPORT BÀI THUỐC...")
bai_thuoc = run_query("""
    MATCH (r:BÀI_THUỐC)
    OPTIONAL MATCH (r)-[:ĐIỀU_TRỊ]->(b:BỆNH)
    OPTIONAL MATCH (r)-[:CÓ_CÔNG_HIỆU]->(e:CÔNG_HIỆU)
    OPTIONAL MATCH (r)-[:TRỊ_TRIỆU_CHỨNG]->(tc:TRIỆU_CHỨNG)
    
    WITH r,
         collect(DISTINCT b.tên_bệnh) AS benh,
         collect(DISTINCT e.tên_công_hiệu) AS cong_hieu,
         collect(DISTINCT tc.mô_tả) AS trieu_chung
    
    RETURN 
        r.tên_bài_thuốc AS ten_bai_thuoc,
        r.liều_lượng_cách_dùng AS lieu_luong_cach_dung,
        r.chú_ý AS chu_y,
        r.ghi_chú AS ghi_chu,
        r.đối_tượng_phù_hợp AS doi_tuong_phu_hop,
        benh,
        cong_hieu,
        trieu_chung
    ORDER BY r.tên_bài_thuốc
""")

for item in bai_thuoc:
    item['benh'] = ', '.join(item['benh']) if item['benh'] else ''
    item['cong_hieu'] = ', '.join(item['cong_hieu']) if item['cong_hieu'] else ''
    item['trieu_chung'] = ', '.join(item['trieu_chung'][:5]) if item['trieu_chung'] else ''

export_to_csv(bai_thuoc, 'bai_thuoc.csv',
    ['ten_bai_thuoc', 'lieu_luong_cach_dung', 'chu_y', 'ghi_chu', 
     'doi_tuong_phu_hop', 'benh', 'cong_hieu', 'trieu_chung'])

# ========== 3. BÀI THUỐC - NGUYÊN LIỆU ==========
print("\n3. 🧪 EXPORT BÀI THUỐC - NGUYÊN LIỆU...")
bai_thuoc_nguyen_lieu = run_query("""
    MATCH (r:BÀI_THUỐC)-[rel:CHỨA_NGUYÊN_LIỆU]->(n:NGUYÊN_LIỆU)
    OPTIONAL MATCH (n)-[:LÀ_DƯỢC_LIỆU_TỪ]->(c:CÂY_THUỐC)
    
    RETURN 
        r.tên_bài_thuốc AS bai_thuoc,
        n.tên_nguyên_liệu AS nguyen_lieu,
        rel.liều_lượng AS lieu_luong,
        c.tên_chính AS cay_thuoc_nguon
    ORDER BY r.tên_bài_thuốc, n.tên_nguyên_liệu
""")

export_to_csv(bai_thuoc_nguyen_lieu, 'bai_thuoc_nguyen_lieu.csv',
    ['bai_thuoc', 'nguyen_lieu', 'lieu_luong', 'cay_thuoc_nguon'])

# ========== 4. NGUYÊN LIỆU ==========
print("\n4. 🌾 EXPORT NGUYÊN LIỆU...")
nguyen_lieu = run_query("""
    MATCH (n:NGUYÊN_LIỆU)
    OPTIONAL MATCH (n)-[:LÀ_DƯỢC_LIỆU_TỪ]->(c:CÂY_THUỐC)
    OPTIONAL MATCH (r:BÀI_THUỐC)-[:CHỨA_NGUYÊN_LIỆU]->(n)
    
    WITH n, c,
         count(DISTINCT r) AS so_bai_thuoc
    
    RETURN 
        n.tên_nguyên_liệu AS ten_nguyen_lieu,
        c.tên_chính AS tu_cay_thuoc,
        so_bai_thuoc,
        CASE WHEN c IS NULL THEN 'Chưa match' ELSE 'Đã match' END AS trang_thai
    ORDER BY trang_thai DESC, so_bai_thuoc DESC
""")

export_to_csv(nguyen_lieu, 'nguyen_lieu.csv',
    ['ten_nguyen_lieu', 'tu_cay_thuoc', 'so_bai_thuoc', 'trang_thai'])

# ========== 5. BỆNH ==========
print("\n5. 🏥 EXPORT BỆNH...")
benh = run_query("""
    MATCH (b:BỆNH)
    OPTIONAL MATCH (r:BÀI_THUỐC)-[:ĐIỀU_TRỊ]->(b)
    OPTIONAL MATCH (b)-[:CÓ_TRIỆU_CHỨNG]->(tc:TRIỆU_CHỨNG)
    
    WITH b,
         count(DISTINCT r) AS so_bai_thuoc,
         collect(DISTINCT tc.mô_tả)[..5] AS trieu_chung
    
    RETURN 
        b.tên_bệnh AS ten_benh,
        b.mã_bệnh AS ma_benh,
        b.mô_tả AS mo_ta,
        so_bai_thuoc,
        trieu_chung
    ORDER BY so_bai_thuoc DESC
""")

for item in benh:
    item['trieu_chung'] = ', '.join(item['trieu_chung']) if item['trieu_chung'] else ''

export_to_csv(benh, 'benh.csv',
    ['ten_benh', 'ma_benh', 'mo_ta', 'so_bai_thuoc', 'trieu_chung'])

# ========== 6. CÔNG HIỆU ==========
print("\n6. ✨ EXPORT CÔNG HIỆU...")
cong_hieu = run_query("""
    MATCH (e:CÔNG_HIỆU)
    OPTIONAL MATCH (r:BÀI_THUỐC)-[:CÓ_CÔNG_HIỆU]->(e)
    
    WITH e, count(DISTINCT r) AS so_bai_thuoc
    
    RETURN 
        e.tên_công_hiệu AS ten_cong_hieu,
        so_bai_thuoc
    ORDER BY so_bai_thuoc DESC
""")

export_to_csv(cong_hieu, 'cong_hieu.csv',
    ['ten_cong_hieu', 'so_bai_thuoc'])

# ========== 7. TRIỆU CHỨNG ==========
print("\n7. 🩺 EXPORT TRIỆU CHỨNG...")
trieu_chung = run_query("""
    MATCH (tc:TRIỆU_CHỨNG)
    OPTIONAL MATCH (r:BÀI_THUỐC)-[:TRỊ_TRIỆU_CHỨNG]->(tc)
    OPTIONAL MATCH (b:BỆNH)-[:CÓ_TRIỆU_CHỨNG]->(tc)
    
    WITH tc, 
         count(DISTINCT r) AS so_bai_thuoc,
         count(DISTINCT b) AS so_benh
    
    RETURN 
        tc.mô_tả AS mo_ta,
        so_bai_thuoc,
        so_benh
    ORDER BY so_bai_thuoc DESC
    LIMIT 1000
""")

export_to_csv(trieu_chung, 'trieu_chung.csv',
    ['mo_ta', 'so_bai_thuoc', 'so_benh'])

# ========== 8. HỌ THỰC VẬT ==========
print("\n8. 🌳 EXPORT HỌ THỰC VẬT...")
ho_thuc_vat = run_query("""
    MATCH (h:HỌ_THỰC_VẬT)
    OPTIONAL MATCH (c:CÂY_THUỐC)-[:THUỘC_HỌ]->(h)
    
    WITH h, 
         count(c) AS so_cay,
         collect(c.tên_chính)[..10] AS cac_cay
    
    RETURN 
        h.tên_họ AS ten_ho,
        so_cay,
        cac_cay
    ORDER BY so_cay DESC
""")

for item in ho_thuc_vat:
    item['cac_cay'] = ', '.join(item['cac_cay']) if item['cac_cay'] else ''

export_to_csv(ho_thuc_vat, 'ho_thuc_vat.csv',
    ['ten_ho', 'so_cay', 'cac_cay'])

# ========== 9. BỘ PHẬN DÙNG ==========
print("\n9. 🍃 EXPORT BỘ PHẬN DÙNG...")
bo_phan_dung = run_query("""
    MATCH (p:BỘ_PHẬN_DÙNG)
    OPTIONAL MATCH (c:CÂY_THUỐC)-[:SỬ_DỤNG_BỘ_PHẬN]->(p)
    
    WITH p, 
         count(c) AS so_cay,
         collect(c.tên_chính)[..10] AS cac_cay
    
    RETURN 
        p.tên_bộ_phận AS ten_bo_phan,
        so_cay,
        cac_cay
    ORDER BY so_cay DESC
""")

for item in bo_phan_dung:
    item['cac_cay'] = ', '.join(item['cac_cay']) if item['cac_cay'] else ''

export_to_csv(bo_phan_dung, 'bo_phan_dung.csv',
    ['ten_bo_phan', 'so_cay', 'cac_cay'])

# ========== 10. TÊN KHÁC ==========
print("\n10. 🔖 EXPORT TÊN KHÁC...")
ten_khac = run_query("""
    MATCH (c:CÂY_THUỐC)-[:CÒN_GỌI_LÀ]->(a:TÊN_KHÁC)
    RETURN 
        c.tên_chính AS cay_thuoc,
        a.tên AS ten_khac
    ORDER BY c.tên_chính, a.tên
""")

export_to_csv(ten_khac, 'ten_khac.csv',
    ['cay_thuoc', 'ten_khac'])

# ========== 11. FULL PATH: CÂY → NGUYÊN LIỆU → BÀI THUỐC → BỆNH ==========
print("\n11. 🛤️  EXPORT FULL PATH (CÂY → NGUYÊN LIỆU → BÀI THUỐC → BỆNH)...")
full_paths = run_query("""
    MATCH (c:CÂY_THUỐC)<-[:LÀ_DƯỢC_LIỆU_TỪ]-(n:NGUYÊN_LIỆU)
          <-[rel:CHỨA_NGUYÊN_LIỆU]-(r:BÀI_THUỐC)-[:ĐIỀU_TRỊ]->(b:BỆNH)
    
    RETURN 
        c.tên_chính AS cay_thuoc,
        n.tên_nguyên_liệu AS nguyen_lieu,
        rel.liều_lượng AS lieu_luong,
        r.tên_bài_thuốc AS bai_thuoc,
        b.tên_bệnh AS benh
    ORDER BY c.tên_chính, r.tên_bài_thuốc
    LIMIT 1000
""")

export_to_csv(full_paths, 'full_paths.csv',
    ['cay_thuoc', 'nguyen_lieu', 'lieu_luong', 'bai_thuoc', 'benh'])

# ========== 12. SUMMARY STATISTICS ==========
print("\n12. 📊 TẠO FILE THỐNG KÊ...")
stats = run_query("""
    CALL () {
        MATCH (c:CÂY_THUỐC) RETURN count(c) AS cay_thuoc
    }
    CALL () {
        MATCH (r:BÀI_THUỐC) RETURN count(r) AS bai_thuoc
    }
    CALL () {
        MATCH (n:NGUYÊN_LIỆU) RETURN count(n) AS nguyen_lieu
    }
    CALL () {
        MATCH (b:BỆNH) RETURN count(b) AS benh
    }
    CALL () {
        MATCH (n:NGUYÊN_LIỆU)-[:LÀ_DƯỢC_LIỆU_TỪ]->() 
        RETURN count(n) AS nguyen_lieu_matched
    }
    CALL () {
        MATCH ()-[r]->() RETURN count(r) AS relationships
    }
    
    RETURN cay_thuoc, bai_thuoc, nguyen_lieu, benh, 
           nguyen_lieu_matched, relationships
""")[0]

stats['nguyen_lieu_unmatched'] = stats['nguyen_lieu'] - stats['nguyen_lieu_matched']
stats['match_rate'] = f"{(stats['nguyen_lieu_matched'] / stats['nguyen_lieu'] * 100):.1f}%" if stats['nguyen_lieu'] > 0 else "0%"
stats['timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

export_to_csv([stats], 'summary_statistics.csv',
    ['timestamp', 'cay_thuoc', 'bai_thuoc', 'nguyen_lieu', 'benh', 
     'nguyen_lieu_matched', 'nguyen_lieu_unmatched', 'match_rate', 'relationships'])

print("\n" + "=" * 70)
print("✅ HOÀN THÀNH EXPORT")
print("=" * 70)
print(f"\n📁 Tất cả file đã được lưu tại: {OUTPUT_DIR}/")
print("\n📋 Danh sách file:")
print("   1. cay_thuoc.csv")
print("   2. bai_thuoc.csv")
print("   3. bai_thuoc_nguyen_lieu.csv")
print("   4. nguyen_lieu.csv")
print("   5. benh.csv")
print("   6. cong_hieu.csv")
print("   7. trieu_chung.csv")
print("   8. ho_thuc_vat.csv")
print("   9. bo_phan_dung.csv")
print("   10. ten_khac.csv")
print("   11. full_paths.csv")
print("   12. summary_statistics.csv")

driver.close()
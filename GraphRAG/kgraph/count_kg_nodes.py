"""
Đếm số lượng nodes và relationships chi tiết theo từng loại trong Knowledge Graph
"""
from neo4j import GraphDatabase

NEO4J_URI = "neo4j://localhost:7687"
NEO4J_USERNAME = "neo4j"
NEO4J_PASSWORD = "huy1552004"
NEO4J_DATABASE = "dongyi"

driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))

def run_query(query):
    with driver.session(database=NEO4J_DATABASE) as session:
        result = session.run(query)
        return [dict(record) for record in result]

def print_table(data, headers, col_widths=None):
    """In bảng đơn giản"""
    if not col_widths:
        col_widths = [25, 15, 10]
    
    # Top line
    print("╔" + "═" * (col_widths[0] + 2) + "╦" + "═" * (col_widths[1] + 2) + "╦" + "═" * (col_widths[2] + 2) + "╗")
    
    # Header
    print(f"║ {headers[0]:<{col_widths[0]}} ║ {headers[1]:<{col_widths[1]}} ║ {headers[2]:<{col_widths[2]}} ║")
    print("╠" + "═" * (col_widths[0] + 2) + "╬" + "═" * (col_widths[1] + 2) + "╬" + "═" * (col_widths[2] + 2) + "╣")
    
    # Data
    for row in data:
        print(f"║ {row[0]:<{col_widths[0]}} ║ {row[1]:<{col_widths[1]}} ║ {row[2]:<{col_widths[2]}} ║")
    
    # Bottom line
    print("╚" + "═" * (col_widths[0] + 2) + "╩" + "═" * (col_widths[1] + 2) + "╩" + "═" * (col_widths[2] + 2) + "╝")

print("=" * 80)
print("📊 KNOWLEDGE GRAPH - THỐNG KÊ CHI TIẾT")
print("=" * 80)

# ============= 1. ĐẾM NODES THEO LABEL =============
print("\n🔢 1. SỐ LƯỢNG NODES THEO TỪNG LOẠI:")
print("-" * 80)

# Lấy tất cả labels
labels_query = "CALL db.labels() YIELD label RETURN label ORDER BY label"
labels = [item['label'] for item in run_query(labels_query)]

node_counts = []
for label in labels:
    try:
        result = run_query(f"MATCH (n:`{label}`) RETURN count(n) as count")
        if result:
            count = result[0]["count"]
            if count > 0:  # Chỉ thêm nếu có nodes
                node_counts.append({"label": label, "count": count})
    except Exception as e:
        print(f"⚠️  Lỗi khi đếm {label}: {e}")

# Sắp xếp theo số lượng giảm dần
node_counts = sorted(node_counts, key=lambda x: -x["count"])

# Tính tổng
total_nodes = sum(item["count"] for item in node_counts)

# In bảng
table_data = []
for item in node_counts:
    percentage = (item["count"] / total_nodes * 100) if total_nodes > 0 else 0
    table_data.append([
        item["label"], 
        f"{item['count']:,}", 
        f"{percentage:.1f}%"
    ])

# Thêm dòng tổng
table_data.append(["─" * 25, "─" * 15, "─" * 10])
table_data.append(["TỔNG", f"{total_nodes:,}", "100%"])

print_table(table_data, ["Label", "Số lượng", "Tỷ lệ"])

# ============= 2. ĐẾM RELATIONSHIPS THEO TYPE =============
print("\n🔗 2. SỐ LƯỢNG RELATIONSHIPS THEO TỪNG LOẠI:")
print("-" * 80)

# Lấy tất cả relationship types
rel_types_query = "CALL db.relationshipTypes() YIELD relationshipType RETURN relationshipType ORDER BY relationshipType"
rel_types = [item['relationshipType'] for item in run_query(rel_types_query)]

rel_counts = []
for rel_type in rel_types:
    try:
        result = run_query(f"MATCH ()-[r:`{rel_type}`]->() RETURN count(r) as count")
        if result:
            count = result[0]["count"]
            if count > 0:
                rel_counts.append({"relationshipType": rel_type, "count": count})
    except Exception as e:
        print(f"⚠️  Lỗi khi đếm {rel_type}: {e}")

# Sắp xếp theo số lượng giảm dần
rel_counts = sorted(rel_counts, key=lambda x: -x["count"])

# Tính tổng
total_rels = sum(item["count"] for item in rel_counts)

# In bảng
table_data = []
for item in rel_counts:
    percentage = (item["count"] / total_rels * 100) if total_rels > 0 else 0
    table_data.append([
        item["relationshipType"], 
        f"{item['count']:,}", 
        f"{percentage:.1f}%"
    ])

table_data.append(["─" * 25, "─" * 15, "─" * 10])
table_data.append(["TỔNG", f"{total_rels:,}", "100%"])

print_table(table_data, ["Relationship Type", "Số lượng", "Tỷ lệ"])

# ============= 3. CHI TIẾT CÁC LOẠI NODE QUAN TRỌNG =============
print("\n📋 3. CHI TIẾT CÁC LOẠI NODE QUAN TRỌNG:")
print("-" * 80)

# 3.1. CÂY THUỐC (nếu có)
if 'CÂY_THUỐC' in labels:
    try:
        cay_thuoc_stats = run_query("""
            MATCH (c:CÂY_THUỐC)
            OPTIONAL MATCH (c)-[:ĐIỀU_TRỊ]->(b:BỆNH)
            OPTIONAL MATCH (c)-[:THUỘC_HỌ]->(h:HỌ_THỰC_VẬT)
            RETURN 
                count(DISTINCT c) as total,
                count(DISTINCT CASE WHEN c.tên_khoa_học IS NOT NULL THEN c END) as co_ten_khoa_hoc,
                count(DISTINCT CASE WHEN h IS NOT NULL THEN c END) as co_ho,
                count(DISTINCT CASE WHEN b IS NOT NULL THEN c END) as co_benh
        """)[0]

        print("\n🌿 CÂY THUỐC:")
        print(f"   • Tổng số: {cay_thuoc_stats['total']:,}")
        print(f"   • Có tên khoa học: {cay_thuoc_stats['co_ten_khoa_hoc']:,} ({cay_thuoc_stats['co_ten_khoa_hoc']/cay_thuoc_stats['total']*100:.1f}%)")
        print(f"   • Có họ thực vật: {cay_thuoc_stats['co_ho']:,} ({cay_thuoc_stats['co_ho']/cay_thuoc_stats['total']*100:.1f}%)")
        print(f"   • Có liên kết bệnh: {cay_thuoc_stats['co_benh']:,} ({cay_thuoc_stats['co_benh']/cay_thuoc_stats['total']*100:.1f}%)")
    except Exception as e:
        print(f"\n⚠️  Lỗi khi thống kê CÂY_THUỐC: {e}")

# 3.2. BÀI THUỐC (nếu có)
if 'BÀI_THUỐC' in labels:
    try:
        bai_thuoc_stats = run_query("""
            MATCH (r:BÀI_THUỐC)
            OPTIONAL MATCH (r)-[:ĐIỀU_TRỊ]->(b:BỆNH)
            OPTIONAL MATCH (r)-[:CHỨA_NGUYÊN_LIỆU]->(n:NGUYÊN_LIỆU)
            OPTIONAL MATCH (r)-[:CÓ_CÔNG_HIỆU]->(e:CÔNG_HIỆU)
            RETURN 
                count(DISTINCT r) as total,
                count(DISTINCT CASE WHEN b IS NOT NULL THEN r END) as co_benh,
                count(DISTINCT CASE WHEN n IS NOT NULL THEN r END) as co_nguyen_lieu,
                count(DISTINCT CASE WHEN e IS NOT NULL THEN r END) as co_cong_hieu
        """)[0]

        print("\n💊 BÀI THUỐC:")
        print(f"   • Tổng số: {bai_thuoc_stats['total']:,}")
        print(f"   • Có liên kết bệnh: {bai_thuoc_stats['co_benh']:,} ({bai_thuoc_stats['co_benh']/bai_thuoc_stats['total']*100:.1f}%)")
        print(f"   • Có nguyên liệu: {bai_thuoc_stats['co_nguyen_lieu']:,} ({bai_thuoc_stats['co_nguyen_lieu']/bai_thuoc_stats['total']*100:.1f}%)")
        print(f"   • Có công hiệu: {bai_thuoc_stats['co_cong_hieu']:,} ({bai_thuoc_stats['co_cong_hieu']/bai_thuoc_stats['total']*100:.1f}%)")
    except Exception as e:
        print(f"\n⚠️  Lỗi khi thống kê BÀI_THUỐC: {e}")

# 3.3. NGUYÊN LIỆU (nếu có)
if 'NGUYÊN_LIỆU' in labels:
    try:
        nguyen_lieu_stats = run_query("""
            MATCH (n:NGUYÊN_LIỆU)
            OPTIONAL MATCH (n)-[:LÀ_DƯỢC_LIỆU_TỪ]->(c:CÂY_THUỐC)
            RETURN 
                count(DISTINCT n) as total,
                count(DISTINCT CASE WHEN c IS NOT NULL THEN n END) as matched,
                count(DISTINCT CASE WHEN c IS NULL THEN n END) as unmatched
        """)[0]

        print("\n🌾 NGUYÊN LIỆU:")
        print(f"   • Tổng số: {nguyen_lieu_stats['total']:,}")
        print(f"   • Đã match với cây: {nguyen_lieu_stats['matched']:,} ({nguyen_lieu_stats['matched']/nguyen_lieu_stats['total']*100:.1f}%)")
        print(f"   • Chưa match: {nguyen_lieu_stats['unmatched']:,} ({nguyen_lieu_stats['unmatched']/nguyen_lieu_stats['total']*100:.1f}%)")
    except Exception as e:
        print(f"\n⚠️  Lỗi khi thống kê NGUYÊN_LIỆU: {e}")

# 3.4. BỆNH (nếu có)
if 'BỆNH' in labels:
    try:
        benh_stats = run_query("""
            MATCH (b:BỆNH)
            OPTIONAL MATCH (b)<-[:ĐIỀU_TRỊ]-(r:BÀI_THUỐC)
            OPTIONAL MATCH (b)<-[:ĐIỀU_TRỊ]-(c:CÂY_THUỐC)
            OPTIONAL MATCH (b)-[:CÓ_TRIỆU_CHỨNG]->(tc:TRIỆU_CHỨNG)
            RETURN 
                count(DISTINCT b) as total,
                count(DISTINCT CASE WHEN r IS NOT NULL THEN b END) as co_bai_thuoc,
                count(DISTINCT CASE WHEN c IS NOT NULL THEN b END) as co_cay_thuoc,
                count(DISTINCT CASE WHEN tc IS NOT NULL THEN b END) as co_trieu_chung
        """)[0]

        print("\n🏥 BỆNH:")
        print(f"   • Tổng số: {benh_stats['total']:,}")
        print(f"   • Có bài thuốc: {benh_stats['co_bai_thuoc']:,} ({benh_stats['co_bai_thuoc']/benh_stats['total']*100:.1f}%)")
        print(f"   • Có cây thuốc: {benh_stats['co_cay_thuoc']:,} ({benh_stats['co_cay_thuoc']/benh_stats['total']*100:.1f}%)")
        print(f"   • Có triệu chứng: {benh_stats['co_trieu_chung']:,} ({benh_stats['co_trieu_chung']/benh_stats['total']*100:.1f}%)")
    except Exception as e:
        print(f"\n⚠️  Lỗi khi thống kê BỆNH: {e}")

# ============= 4. TOP NODES THEO KẾT NỐI =============
print("\n🏆 4. TOP 10 NODES NHIỀU KẾT NỐI NHẤT:")
print("-" * 80)

# Top Cây thuốc
if 'CÂY_THUỐC' in labels:
    try:
        top_herbs = run_query("""
            MATCH (c:CÂY_THUỐC)-[r]->()
            RETURN c.tên_chính as name, count(r) as connections
            ORDER BY connections DESC
            LIMIT 10
        """)
        
        if top_herbs:
            print("\n🌿 Top 10 Cây thuốc:")
            for i, item in enumerate(top_herbs, 1):
                print(f"   {i}. {item['name']}: {item['connections']:,} kết nối")
    except Exception as e:
        print(f"\n⚠️  Lỗi khi lấy top cây thuốc: {e}")

# Top Bệnh
if 'BỆNH' in labels:
    try:
        top_diseases = run_query("""
            MATCH (b:BỆNH)<-[r]-()
            RETURN b.tên_bệnh as name, count(r) as connections
            ORDER BY connections DESC
            LIMIT 10
        """)
        
        if top_diseases:
            print("\n🏥 Top 10 Bệnh:")
            for i, item in enumerate(top_diseases, 1):
                print(f"   {i}. {item['name']}: {item['connections']:,} kết nối")
    except Exception as e:
        print(f"\n⚠️  Lỗi khi lấy top bệnh: {e}")

# Top Bài thuốc
if 'BÀI_THUỐC' in labels:
    try:
        top_remedies = run_query("""
            MATCH (r:BÀI_THUỐC)-[rel]->()
            RETURN r.tên_bài_thuốc as name, count(rel) as connections
            ORDER BY connections DESC
            LIMIT 10
        """)
        
        if top_remedies:
            print("\n💊 Top 10 Bài thuốc:")
            for i, item in enumerate(top_remedies, 1):
                print(f"   {i}. {item['name']}: {item['connections']:,} kết nối")
    except Exception as e:
        print(f"\n⚠️  Lỗi khi lấy top bài thuốc: {e}")

# ============= 5. TÓM TẮT =============
print("\n" + "=" * 80)
print("📊 TÓM TẮT:")
print("=" * 80)
print(f"• Tổng số Nodes: {total_nodes:,}")
print(f"• Tổng số Relationships: {total_rels:,}")
if total_nodes > 0:
    print(f"• Mật độ kết nối: {total_rels/total_nodes:.2f} relationships/node")

driver.close()
print("\n✅ Hoàn tất!")
"""Script kiểm tra Knowledge Graph V5"""
from neo4j import GraphDatabase

NEO4J_URI = "neo4j://localhost:7687"
NEO4J_USERNAME = "neo4j"
NEO4J_PASSWORD = "huy1552004"
NEO4J_DATABASE = "dongyi"

driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))

def run_query(query, params=None):
    with driver.session(database=NEO4J_DATABASE) as session:
        result = session.run(query, params or {})
        return [dict(record) for record in result]

print("=" * 70)
print("🔍 KIỂM TRA KNOWLEDGE GRAPH V5")
print("=" * 70)

# 1. Tổng quan
print("\n1. 📊 TỔNG QUAN:")
stats = run_query("""
    MATCH (n) WITH count(n) AS nodes
    MATCH ()-[r]->() WITH nodes, count(r) AS rels
    RETURN nodes, rels
""")[0]
print(f"   ├─ Total Nodes: {stats['nodes']}")
print(f"   └─ Total Relationships: {stats['rels']}")

# 2. Nodes theo label
print("\n2. 🏷️  NODES THEO LABEL:")
labels = run_query("""
    MATCH (n)
    RETURN labels(n)[0] AS label, count(n) AS count
    ORDER BY count DESC
""")
for item in labels:
    print(f"   ├─ {item['label']}: {item['count']}")

# 3. Relationships theo type
print("\n3. 🔗 RELATIONSHIPS THEO TYPE:")
rels = run_query("""
    MATCH ()-[r]->()
    RETURN type(r) AS type, count(r) AS count
    ORDER BY count DESC
""")
for item in rels:
    print(f"   ├─ {item['type']}: {item['count']}")

# 4. Kiểm tra NULL/NaN trong CÂY_THUỐC
print("\n4. ⚠️  KIỂM TRA DỮ LIỆU LỖI (CÂY_THUỐC):")
nulls = run_query("""
    MATCH (c:CÂY_THUỐC)
    WHERE c.tên_chính IS NULL 
       OR c.tên_chính = ''
       OR toString(c.tên_chính) = 'nan'
    RETURN count(c) AS null_count
""")[0]
print(f"   ├─ Nodes có tên NULL/rỗng: {nulls['null_count']}")

# 5. Nodes bị cô lập
print("\n5. 🚨 NODES BỊ CÔ LẬP (không có relationship):")
isolated_herbs = run_query("""
    MATCH (c:CÂY_THUỐC)
    WHERE NOT (c)-[]-()
    RETURN count(c) AS count
""")[0]
print(f"   ├─ CÂY_THUỐC cô lập: {isolated_herbs['count']}")

isolated_ingredients = run_query("""
    MATCH (n:NGUYÊN_LIỆU)
    WHERE NOT (n)-[]-()
    RETURN count(n) AS count
""")[0]
print(f"   └─ NGUYÊN_LIỆU cô lập: {isolated_ingredients['count']}")

# 6. Kiểm tra path: CÂY_THUỐC → NGUYÊN_LIỆU → BÀI_THUỐC
print("\n6. 🛤️  KIỂM TRA PATH: CÂY_THUỐC → NGUYÊN_LIỆU → BÀI_THUỐC")
paths = run_query("""
    MATCH (c:CÂY_THUỐC)<-[:LÀ_DƯỢC_LIỆU_TỪ]-(n:NGUYÊN_LIỆU)<-[:CHỨA_NGUYÊN_LIỆU]-(r:BÀI_THUỐC)
    RETURN count(*) AS path_count
""")[0]
print(f"   ├─ Số path hợp lệ: {paths['path_count']}")

if paths['path_count'] > 0:
    sample_paths = run_query("""
        MATCH (c:CÂY_THUỐC)<-[:LÀ_DƯỢC_LIỆU_TỪ]-(n:NGUYÊN_LIỆU)<-[:CHỨA_NGUYÊN_LIỆU]-(r:BÀI_THUỐC)
        RETURN c.tên_chính AS cay, 
               n.tên_nguyên_liệu AS nguyen_lieu, 
               r.tên_bài_thuốc AS bai_thuoc
        LIMIT 5
    """)
    print(f"   └─ Ví dụ ({len(sample_paths)} paths):")
    for i, p in enumerate(sample_paths, 1):
        print(f"      {i}. {p['cay']} → {p['nguyen_lieu']} → {p['bai_thuoc']}")
else:
    print(f"   └─ ⚠️  KHÔNG TÌM THẤY PATH NÀO!")

# 7. Thống kê matching NGUYÊN_LIỆU với CÂY_THUỐC
print("\n7. 📈 THỐNG KÊ MATCHING:")
total_ingredients = run_query("""
    MATCH (n:NGUYÊN_LIỆU)
    RETURN count(n) AS total
""")[0]['total']

matched_ingredients = run_query("""
    MATCH (n:NGUYÊN_LIỆU)-[:LÀ_DƯỢC_LIỆU_TỪ]->(c:CÂY_THUỐC)
    RETURN count(DISTINCT n) AS matched
""")[0]['matched']

match_rate = (matched_ingredients / total_ingredients * 100) if total_ingredients > 0 else 0

print(f"   ├─ Tổng NGUYÊN_LIỆU: {total_ingredients}")
print(f"   ├─ Đã match với CÂY_THUỐC: {matched_ingredients} ({match_rate:.1f}%)")
print(f"   └─ Chưa match: {total_ingredients - matched_ingredients}")

# 8. Top NGUYÊN_LIỆU chưa match
if total_ingredients - matched_ingredients > 0:
    print("\n8. ⚠️  TOP NGUYÊN_LIỆU CHƯA MATCH:")
    unmatched = run_query("""
        MATCH (n:NGUYÊN_LIỆU)
        WHERE NOT (n)-[:LÀ_DƯỢC_LIỆU_TỪ]->()
        RETURN n.tên_nguyên_liệu AS name
        LIMIT 10
    """)
    for i, item in enumerate(unmatched, 1):
        print(f"   {i}. {item['name']}")

# 9. Kiểm tra BÀI_THUỐC → BỆNH
print("\n9. 💊 KIỂM TRA BÀI_THUỐC → BỆNH:")
remedy_disease = run_query("""
    MATCH (r:BÀI_THUỐC)-[:ĐIỀU_TRỊ]->(b:BỆNH)
    RETURN count(*) AS count
""")[0]
print(f"   ├─ Số liên kết BÀI_THUỐC → BỆNH: {remedy_disease['count']}")

sample_remedy = run_query("""
    MATCH (r:BÀI_THUỐC)-[:ĐIỀU_TRỊ]->(b:BỆNH)
    RETURN r.tên_bài_thuốc AS remedy, b.tên_bệnh AS disease
    LIMIT 3
""")
print(f"   └─ Ví dụ:")
for s in sample_remedy:
    print(f"      • {s['remedy']} → {s['disease']}")

# 10. Kiểm tra CÔNG HIỆU
print("\n10. ✨ KIỂM TRA CÔNG HIỆU:")
effects_count = run_query("""
    MATCH (r:BÀI_THUỐC)-[:CÓ_CÔNG_HIỆU]->(e:CÔNG_HIỆU)
    RETURN count(*) AS count
""")[0]
print(f"   ├─ Số liên kết BÀI_THUỐC → CÔNG_HIỆU: {effects_count['count']}")

top_effects = run_query("""
    MATCH (r:BÀI_THUỐC)-[:CÓ_CÔNG_HIỆU]->(e:CÔNG_HIỆU)
    RETURN e.tên_công_hiệu AS effect, count(r) AS count
    ORDER BY count DESC
    LIMIT 5
""")
print(f"   └─ Top 5 công hiệu phổ biến:")
for i, e in enumerate(top_effects, 1):
    print(f"      {i}. {e['effect']}: {e['count']} bài thuốc")

# 11. Kiểm tra CÂY_THUỐC → HỌ
print("\n11. 🌳 KIỂM TRA CÂY_THUỐC → HỌ THỰC VẬT:")
herb_family = run_query("""
    MATCH (c:CÂY_THUỐC)-[:THUỘC_HỌ]->(h:HỌ_THỰC_VẬT)
    RETURN count(*) AS count
""")[0]
print(f"   ├─ Số liên kết CÂY_THUỐC → HỌ: {herb_family['count']}")

top_families = run_query("""
    MATCH (c:CÂY_THUỐC)-[:THUỘC_HỌ]->(h:HỌ_THỰC_VẬT)
    RETURN h.tên_họ AS family, count(c) AS count
    ORDER BY count DESC
    LIMIT 5
""")
print(f"   └─ Top 5 họ có nhiều cây thuốc:")
for i, f in enumerate(top_families, 1):
    print(f"      {i}. {f['family']}: {f['count']} cây")

# 12. Sample random nodes
print("\n12. 🎲 SAMPLE RANDOM NODES:")

print("\n   a) 3 CÂY_THUỐC ngẫu nhiên:")
random_herbs = run_query("""
    MATCH (c:CÂY_THUỐC)
    WHERE c.tên_chính IS NOT NULL
    RETURN c.tên_chính AS name, c.tên_khoa_học AS latin
    LIMIT 3
""")
for i, h in enumerate(random_herbs, 1):
    print(f"      {i}. {h['name']} ({h['latin']})")

print("\n   b) 3 BÀI_THUỐC ngẫu nhiên:")
random_remedies = run_query("""
    MATCH (r:BÀI_THUỐC)
    RETURN r.tên_bài_thuốc AS name
    LIMIT 3
""")
for i, r in enumerate(random_remedies, 1):
    print(f"      {i}. {r['name']}")

print("\n" + "=" * 70)
print("✅ HOÀN THÀNH KIỂM TRA")
print("=" * 70)

# Tổng kết
print("\n📋 TỔNG KẾT:")
if paths['path_count'] > 0:
    print("   ✅ Graph có path hợp lệ CÂY_THUỐC → NGUYÊN_LIỆU → BÀI_THUỐC")
else:
    print("   ❌ CẢNH BÁO: Không có path CÂY_THUỐC → NGUYÊN_LIỆU → BÀI_THUỐC")
    print("      → Cần cải thiện matching giữa NGUYÊN_LIỆU và CÂY_THUỐC")

if match_rate < 30:
    print(f"   ⚠️  Match rate thấp ({match_rate:.1f}%)")
    print("      → Xem lại hàm parse_nguyen_lieu() và matching logic")
elif match_rate < 50:
    print(f"   ⚠️  Match rate trung bình ({match_rate:.1f}%)")
else:
    print(f"   ✅ Match rate tốt ({match_rate:.1f}%)")

driver.close()
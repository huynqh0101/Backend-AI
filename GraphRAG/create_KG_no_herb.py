from py2neo import Graph, Node, Relationship
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
import re

def uppercase_first_letter(text):
    if isinstance(text, str) and text.strip():
        return text.strip().capitalize()
    return text

def clear_graph():
    query = "MATCH (n) DETACH DELETE n"
    graph.run(query)
    print("✓ Graph cleared")

def parse_list_field(text):
    if not isinstance(text, str) or not text.strip():
        return []
    items = re.split(r',\s*|;', text)
    return [uppercase_first_letter(item.strip()) for item in items if item.strip()]

def get_or_create_node(label, key, value, **properties):
    node = graph.nodes.match(label, **{key: value}).first()
    if node is None:
        node = Node(label, **{key: value}, **properties)
        graph.create(node)
    return node

def parse_nguyen_lieu(nguyen_lieu_text):
    if not isinstance(nguyen_lieu_text, str) or not nguyen_lieu_text.strip():
        return []
    ingredients = []
    items = nguyen_lieu_text.split(',')
    for item in items:
        item = item.strip()
        if not item or len(item) < 2:
            continue
        item = re.sub(r'\s+', ' ', item)
        match = re.match(
            r'^(.+?)\s*(\d+(?:[.,]\d+)?)\s*(g|gr|ml|mg|kg|viên|lạng|cân|đồng)?$', 
            item, 
            re.IGNORECASE
        )
        if match:
            name = match.group(1).strip()
            quantity = match.group(2)
            unit = match.group(3) or ''
            quantity = quantity.replace(',', '.')
            quantity_str = quantity + unit
        else:
            name = item.strip()
            quantity_str = ""
        skip_patterns = [
            r'^(và|hoặc|hay|với|cùng|thêm)$',
            r'^(nấu|sắc|cho\s*vào|rửa\s*sạch|dùng|uống|ăn).*',
            r'^\d+\s*(ml|l|bát|chén|thìa)$',
        ]
        should_skip = False
        for pattern in skip_patterns:
            if re.match(pattern, name.lower()):
                should_skip = True
                break
        if should_skip:
            continue
        ingredients.append({
            'name': uppercase_first_letter(name),
            'quantity': quantity_str
        })
    return ingredients

def extract_effects(cong_hieu):
    if not isinstance(cong_hieu, str) or not cong_hieu.strip():
        return []
    effects = re.split(r'[,\.\;]', cong_hieu)
    return [uppercase_first_letter(effect.strip()) for effect in effects if effect.strip() and len(effect.strip()) > 2]

# ============= PROCESS CÂY THUỐC (KHÔNG TẠO NODE CÂY_THUỐC) =============
def process_cay_thuoc(row):
    try:
        ten_chinh = row['Tên chính']
        ten_khac = row['Tên khác']
        ten_khoa_hoc = row['Tên khoa học']
        ho = row['Họ']
        mo_ta = row['Mô tả']
        bo_phan_dung = row['Bộ phận dùng']
        noi_song_thu_hai = row['Nơi sống và thu hái']
        thanh_phan_hoa_hoc = row['Thành phần hoá học']
        tinh_vi_tac_dung = row['Tính vị, tác dụng']
        cong_dung = row['Công dụng, chỉ định và phối hợp']
        lieu_dung = row['Liều dùng']
        don_thuoc = row['Đơn thuốc']
        mo_ta_benh = row.get('Mô tả bệnh', '')

        # KHÔNG tạo node CÂY_THUỐC

        # TÊN KHÁC
        ten_khac_list = parse_list_field(ten_khac)
        for alias in ten_khac_list:
            alias_node = get_or_create_node("TÊN_KHÁC", "tên", alias)
            # KHÔNG liên kết với CÂY_THUỐC

        # HỌ THỰC VẬT
        if ho and isinstance(ho, str) and ho.strip():
            family_node = get_or_create_node("HỌ_THỰC_VẬT", "tên_họ", uppercase_first_letter(ho))
            # KHÔNG liên kết với CÂY_THUỐC

        # BỘ PHẬN DÙNG
        bo_phan_list = parse_list_field(bo_phan_dung)
        for bo_phan in bo_phan_list:
            if len(bo_phan) > 1:
                part_node = get_or_create_node("BỘ_PHẬN_DÙNG", "tên_bộ_phận", bo_phan)
                # KHÔNG liên kết với CÂY_THUỐC

        # BỆNH
        benh_list = parse_list_field(row.get('Bệnh', ''))
        for ten_benh in benh_list:
            if ten_benh and isinstance(ten_benh, str) and len(ten_benh) > 1 and ten_benh.lower() not in ['ít', 'nhiều', 'và', 'hoặc']:
                benh_node = get_or_create_node(
                    "BỆNH", "tên_bệnh", ten_benh,
                    mô_tả=mo_ta_benh if isinstance(mo_ta_benh, str) else ""
                )
                # KHÔNG liên kết với CÂY_THUỐC

        # CÔNG DỤNG
        if cong_dung and len(cong_dung) > 1:
            cong_dung_node = get_or_create_node("CÔNG_DỤNG", "mô_tả", cong_dung.strip())
            # KHÔNG liên kết với CÂY_THUỐC

        print(f"✓ Processed herb info: {ten_chinh}")

    except Exception as e:
        print(f"Error processing cây thuốc '{row.get('Tên chính', 'Unknown')}': {e}")

# ============= PROCESS BÀI THUỐC =============
def process_bai_thuoc(row):
    try:
        ma_benh = row['ma_benh']
        ten_benh = row['ten_benh']
        ten_bai_thuoc = row['ten_bai_thuoc']
        mo_ta_benh = row['mo_ta_benh']
        lieu_luong_cach_dung = row['lieu_luong_cach_dung']
        nguyen_lieu = row['nguyen_lieu'] 
        cong_hieu = row['cong_hieu']
        chu_y = row['chu_y']
        ghi_chu = row['ghi_chu']
        doi_tuong_phu_hop = row['doi_tuong_phu_hop']
        luu_y = row['luu_y']
        cong_dung_khac = row['cong_dung_khac']

        remedy_node = None
        disease_nodes = []

        for ten_benh_item in parse_list_field(ten_benh):
            if ten_benh_item and isinstance(ten_benh_item, str) and ten_benh_item.strip():
                disease_node = get_or_create_node(
                    "BỆNH", "tên_bệnh", ten_benh_item,
                    mã_bệnh=str(ma_benh) if ma_benh else "",
                    mô_tả=mo_ta_benh if isinstance(mo_ta_benh, str) else ""
                )
                disease_nodes.append(disease_node)

        if ten_bai_thuoc and isinstance(ten_bai_thuoc, str) and ten_bai_thuoc.strip():
            remedy_node = get_or_create_node(
                "BÀI_THUỐC", "tên_bài_thuốc", ten_bai_thuoc,
                liều_lượng_cách_dùng=lieu_luong_cach_dung if isinstance(lieu_luong_cach_dung, str) else "",
                chú_ý=chu_y if isinstance(chu_y, str) else "",
                ghi_chú=ghi_chu if isinstance(ghi_chu, str) else "",
                đối_tượng_phù_hợp=doi_tuong_phu_hop if isinstance(doi_tuong_phu_hop, str) else "",
                lưu_ý=luu_y if isinstance(luu_y, str) else "",
                công_dụng_khác=cong_dung_khac if isinstance(cong_dung_khac, str) else ""
            )
            for disease_node in disease_nodes:
                graph.create(Relationship(remedy_node, "ĐIỀU_TRỊ", disease_node))

        trieu_chung_text = row.get('trieu_chung', '')
        symptoms = parse_list_field(trieu_chung_text)
        for symptom in symptoms:
            if symptom:
                symptom_node = get_or_create_node("TRIỆU_CHỨNG", "mô_tả", symptom)
                for disease_node in disease_nodes:
                    graph.create(Relationship(disease_node, "CÓ_TRIỆU_CHỨNG", symptom_node))
                if remedy_node:
                    graph.create(Relationship(remedy_node, "TRỊ_TRIỆU_CHỨNG", symptom_node))

        ingredients = parse_nguyen_lieu(nguyen_lieu)
        for ingredient_info in ingredients:
            ingredient_node = get_or_create_node(
                "NGUYÊN_LIỆU", "tên_nguyên_liệu", ingredient_info['name']
            )
            # KHÔNG liên kết với CÂY_THUỐC
            if remedy_node:
                rel = Relationship(remedy_node, "CHỨA_NGUYÊN_LIỆU", ingredient_node)
                if ingredient_info['quantity']:
                    rel['liều_lượng'] = ingredient_info['quantity']
                graph.create(rel)

        effects = extract_effects(cong_hieu)
        for effect_name in effects:
            if effect_name:
                effect_node = get_or_create_node("CÔNG_HIỆU", "tên_công_hiệu", effect_name)
                if remedy_node:
                    graph.create(Relationship(remedy_node, "CÓ_CÔNG_HIỆU", effect_node))

        print(f"✓ Processed: {ten_bai_thuoc}")

    except Exception as e:
        print(f"❌ Error processing bài thuốc '{row.get('ten_bai_thuoc', 'Unknown')}': {e}")
        import traceback
        traceback.print_exc()

# ============= MAIN =============
if __name__ == "__main__":
    NEO4J_URI = "neo4j://localhost:7687"
    NEO4J_USERNAME = "neo4j"
    NEO4J_PASSWORD = "huy1552004"
    
    graph = Graph(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD), name="dongynotree")
    
    print("=" * 60)
    print("TẠO KNOWLEDGE GRAPH V5 - KHÔNG NODE CÂY THUỐC")
    print("=" * 60)
    
    print("\nClearing existing graph...")
    clear_graph()
    
    print("\nPHẦN 1: LOADING CÂY THUỐC...")
    df_cay_thuoc = pd.read_csv(
        r'D:\Code\Khoaluan\Backend-AI\data\cay_thuoc.csv',
        encoding="utf-8",
        on_bad_lines='skip',
        engine='python'
    ).fillna('')
    print(f"Loaded {len(df_cay_thuoc)} cây thuốc")
    
    print("\nProcessing cây thuốc...")
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(process_cay_thuoc, row) for _, row in df_cay_thuoc.iterrows()]
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as e:
                print(f"Error in thread: {e}")
    
    print("\nPHẦN 2: LOADING BÀI THUỐC...")
    df_bai_thuoc = pd.read_csv(
        r'D:\Code\Khoaluan\Backend-AI\data\bai_thuoc.csv',
        encoding="utf-8",
        on_bad_lines='skip',
        engine='python'
    ).fillna('')
    print(f"Loaded {len(df_bai_thuoc)} bài thuốc")
    
    if 'nguyen_lieu' not in df_bai_thuoc.columns:
        print("\nWARNING: Không tìm thấy cột 'nguyen_lieu' trong CSV!")
        print(f"   Các cột hiện có: {list(df_bai_thuoc.columns)}")
        print("   Vui lòng kiểm tra lại file CSV!")
        exit(1)
    
    print("\nProcessing bài thuốc...")
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(process_bai_thuoc, row) for _, row in df_bai_thuoc.iterrows()]
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as e:
                print(f"Error in thread: {e}")
    
    print("\n" + "=" * 60)
    print("HOÀN THÀNH TẠO KNOWLEDGE GRAPH!")
    print("=" * 60)
    print(f"\nThống kê:")
    print(f"   - Cây thuốc: {len(df_cay_thuoc)}")
    print(f"   - Bài thuốc: {len(df_bai_thuoc)}")
    print(f"\nXem trong Neo4j Browser: http://localhost:7474")
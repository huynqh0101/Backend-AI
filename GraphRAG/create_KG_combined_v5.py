from pathlib import Path
from py2neo import Graph, Node, Relationship
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
import re

from GraphRAG.config import get_settings

def uppercase_first_letter(text):
    if isinstance(text, str) and text.strip():
        return text.strip().capitalize()
    return text

def clear_graph():
    query = "MATCH (n) DETACH DELETE n"
    graph.run(query)
    print("✓ Graph cleared")

def parse_list_field(text):
    """Parse comma-separated or semicolon-separated list (dấu phẩy, dấu chấm phẩy, hoặc ', ')"""
    if not isinstance(text, str) or not text.strip():
        return []
    # Tách theo ', ' trước, sau đó tách tiếp theo ',' hoặc ';'
    items = re.split(r',\s*|;', text)
    return [uppercase_first_letter(item.strip()) for item in items if item.strip()]

def get_or_create_node(label, key, value, **properties):
    node = graph.nodes.match(label, **{key: value}).first()
    if node is None:
        node = Node(label, **{key: value}, **properties)
        graph.create(node)
    return node

def parse_nguyen_lieu(nguyen_lieu_text):
    """
    Parse cột nguyen_lieu - xử lý khoảng trắng thừa
    
    Input examples:
    - "lá tre tươi, thạch cao sống, gạo tẻ"
    - "lá tre tươi,  thạch cao sống  ,gạo tẻ"  ← có khoảng trắng thừa
    - "Cam thảo 30g, Hoàng kỳ 15g"
    - ""
    - None
    """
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
            
            # Chuẩn hóa số (3,5 → 3.5)
            quantity = quantity.replace(',', '.')
            quantity_str = quantity + unit
        else:
            # Không có số lượng → lấy toàn bộ làm tên
            name = item.strip()
            quantity_str = ""
        
        skip_patterns = [
            r'^(và|hoặc|hay|với|cùng|thêm)$',  # Liên từ
            r'^(nấu|sắc|cho\s*vào|rửa\s*sạch|dùng|uống|ăn).*',  # Động từ
            r'^\d+\s*(ml|l|bát|chén|thìa)$',  # Chỉ đơn vị (VD: "500ml")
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
    """Extract individual effects"""
    if not isinstance(cong_hieu, str) or not cong_hieu.strip():
        return []
    
    effects = re.split(r'[,\.\;]', cong_hieu)
    return [uppercase_first_letter(effect.strip()) for effect in effects if effect.strip() and len(effect.strip()) > 2]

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

        # 1. Tạo node BỆNH (nhiều bệnh cách nhau bằng ', ')
        for ten_benh_item in parse_list_field(ten_benh):
            if ten_benh_item and isinstance(ten_benh_item, str) and ten_benh_item.strip():
                disease_node = get_or_create_node(
                    "BỆNH", "tên_bệnh", ten_benh_item,
                    mã_bệnh=str(ma_benh) if ma_benh else "",
                    mô_tả=mo_ta_benh if isinstance(mo_ta_benh, str) else ""
                )
                disease_nodes.append(disease_node)

        # 2. Tạo node BÀI THUỐC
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
            # Liên kết BÀI THUỐC -> từng BỆNH
            for disease_node in disease_nodes:
                graph.create(Relationship(remedy_node, "ĐIỀU_TRỊ", disease_node))

        # 3. Tạo node TRIỆU_CHỨNG từ cột triệu_chứng
        trieu_chung_text = row.get('trieu_chung', '')
        symptoms = parse_list_field(trieu_chung_text)
        for symptom in symptoms:
            if symptom:
                symptom_node = get_or_create_node("TRIỆU_CHỨNG", "mô_tả", symptom)
                for disease_node in disease_nodes:
                    graph.create(Relationship(disease_node, "CÓ_TRIỆU_CHỨNG", symptom_node))
                if remedy_node:
                    graph.create(Relationship(remedy_node, "CẢI_THIỆN_TRIỆU_CHỨNG", symptom_node))

        # 4. NGUYÊN LIỆU
        ingredients = parse_nguyen_lieu(nguyen_lieu)
        for ingredient_info in ingredients:
            ingredient_node = get_or_create_node(
                "NGUYÊN_LIỆU", "tên_nguyên_liệu", ingredient_info['name']
            )
            herb_node = graph.nodes.match("CÂY_THUỐC", tên_chính=ingredient_info['name']).first()
            if herb_node:
                graph.create(Relationship(ingredient_node, "LÀ_DƯỢC_LIỆU_TỪ", herb_node))
            if remedy_node:
                rel = Relationship(remedy_node, "CHỨA_NGUYÊN_LIỆU", ingredient_node)
                if ingredient_info['quantity']:
                    rel['liều_lượng'] = ingredient_info['quantity']
                graph.create(rel)

        # 5. CÔNG HIỆU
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

# ============= PROCESS CÂY THUỐC =============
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

        if not ten_chinh or not isinstance(ten_chinh, str):
            return

        # Tạo node CÂY THUỐC
        herb_node = get_or_create_node(
            "CÂY_THUỐC", "tên_chính", ten_chinh,
            tên_khoa_học=ten_khoa_hoc if isinstance(ten_khoa_hoc, str) else "",
            mô_tả=mo_ta if isinstance(mo_ta, str) else "",
            nơi_sống_thu_hái=noi_song_thu_hai if isinstance(noi_song_thu_hai, str) else "",
            thành_phần_hóa_học=thanh_phan_hoa_hoc if isinstance(thanh_phan_hoa_hoc, str) else "",
            tính_vị_tác_dụng=tinh_vi_tac_dung if isinstance(tinh_vi_tac_dung, str) else "",
            công_dụng=cong_dung if isinstance(cong_dung, str) else "",
            liều_dùng=lieu_dung if isinstance(lieu_dung, str) else "",
            đơn_thuốc=don_thuoc if isinstance(don_thuoc, str) else ""
        )

        # TÊN KHÁC
        ten_khac_list = parse_list_field(ten_khac)
        for alias in ten_khac_list:
            alias_node = get_or_create_node("TÊN_KHÁC", "tên", alias)
            graph.create(Relationship(herb_node, "CÒN_GỌI_LÀ", alias_node))

        # HỌ THỰC VẬT
        if ho and isinstance(ho, str) and ho.strip():
            family_node = get_or_create_node("HỌ_THỰC_VẬT", "tên_họ", uppercase_first_letter(ho))
            graph.create(Relationship(herb_node, "THUỘC_HỌ", family_node))

        # BỘ PHẬN DÙNG
        bo_phan_list = parse_list_field(bo_phan_dung)
        for bo_phan in bo_phan_list:
            if len(bo_phan) > 1:
                part_node = get_or_create_node("BỘ_PHẬN_DÙNG", "tên_bộ_phận", bo_phan)
                graph.create(Relationship(herb_node, "SỬ_DỤNG_BỘ_PHẬN", part_node))

        # BỆNH (mới thêm)
        benh_list = parse_list_field(row.get('Bệnh', ''))
        for ten_benh in benh_list:
            # Loại bỏ tên bệnh quá ngắn hoặc không hợp lệ
            if ten_benh and isinstance(ten_benh, str) and len(ten_benh) > 1 and ten_benh.lower() not in ['ít', 'nhiều', 'và', 'hoặc']:
                benh_node = get_or_create_node(
                    "BỆNH", "tên_bệnh", ten_benh,
                    mô_tả=mo_ta_benh if isinstance(mo_ta_benh, str) else ""
                )
                graph.create(Relationship(herb_node, "ĐIỀU_TRỊ", benh_node))

        # CÔNG DỤNG (mới thêm)
        if cong_dung and len(cong_dung) > 1:
            cong_dung_node = get_or_create_node("CÔNG_DỤNG", "mô_tả", cong_dung.strip())
            graph.create(Relationship(herb_node, "CÓ_CÔNG_DỤNG", cong_dung_node))   

        print(f"✓ Processed herb: {ten_chinh}")

    except Exception as e:
        print(f"Error processing cây thuốc '{row.get('Tên chính', 'Unknown')}': {e}")

# ============= MAIN =============
if __name__ == "__main__":
    settings = get_settings()
    if not settings.neo4j_pass:
        raise SystemExit("Thiếu biến môi trường NEO4J_PASS. Hãy cấu hình file .env trước khi chạy.")

    DATA_DIR = Path(__file__).resolve().parent.parent / "data"
    graph = Graph(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_pass),
        name=settings.neo4j_database,
    )
    
    print("=" * 60)
    print("TẠO KNOWLEDGE GRAPH V5 - CẤU TRÚC MỚI")
    print("   Đọc NGUYÊN LIỆU từ cột riêng")
    print("   Xử lý khoảng trắng thừa")
    print("=" * 60)
    
    print("\nClearing existing graph...")
    clear_graph()
    
    print("\nPHẦN 1: LOADING CÂY THUỐC...")
    df_cay_thuoc = pd.read_csv(
        DATA_DIR / "cay_thuoc.csv",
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
        DATA_DIR / "bai_thuoc.csv",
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
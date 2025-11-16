import json
import csv

# Đọc dữ liệu từ file JSON
with open('data.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

# Định nghĩa các trường cho CSV
fieldnames = [
    'ma_benh',
    'ten_benh',
    'ten_bai_thuoc',
    'mo_ta_benh',
    'lieu_luong_cach_dung',
    'nguyen_lieu',
    'cong_hieu',
    'chu_y',
    'ghi_chu',
    'doi_tuong_phu_hop',
    'luu_y',
    'cong_dung_khac'
]

with open('output.csv', 'w', encoding='utf-8', newline='') as csvfile:
    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
    writer.writeheader()

    # Duyệt qua từng chương và bài thuốc
    for chuong in data['cac_chuong']:
        ma_benh = chuong.get('ma_benh', '')
        ten_benh = chuong.get('tieu_de_chuong', '')
        for bai_thuoc in chuong.get('cac_bai_thuoc', []):
            row = {
                'ma_benh': ma_benh,
                'ten_benh': ten_benh,
                'ten_bai_thuoc': bai_thuoc.get('ten_bai_thuoc', ''),
                'mo_ta_benh': bai_thuoc.get('chua_tri', ''),
                'lieu_luong_cach_dung': bai_thuoc.get('lieu_luong_cach_dung', ''),
                'nguyen_lieu': bai_thuoc.get('nguyen_lieu', ''),
                'cong_hieu': bai_thuoc.get('cong_hieu', ''),
                'chu_y': bai_thuoc.get('chu_y', ''),
                'ghi_chu': bai_thuoc.get('ghi_chu', ''),
                'doi_tuong_phu_hop': bai_thuoc.get('doi_tuong_phu_hop', ''),
                'luu_y': bai_thuoc.get('luu_y', ''),
                'cong_dung_khac': bai_thuoc.get('cong_dung_khac', ''),
            }
            writer.writerow(row)

print("Đã chuyển đổi xong sang file output.csv")
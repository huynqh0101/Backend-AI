import csv
import os
from openai import OpenAI
from dotenv import load_dotenv
import io
import re

load_dotenv()

BASE_URL = "https://mkp-api.fptcloud.jp"
API_KEY = os.getenv("FPT_API_KEY")
MODEL_NAME = "Llama-3.3-70B-Instruct"
MAX_TOKENS = 4096  
TEMPERATURE = 0.2 

client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL,
    timeout=10.0
)

INPUT_TXT_FILE = r"D:\Code\Khoaluan\Backend-AI\data\bai_thuoc.txt"
OUTPUT_CSV_FILE = r"D:\Code\Khoaluan\Backend-AI\data\bai_thuoc_test.csv"

CSV_COLUMNS = [
    "ma_benh", "ten_benh", "ten_bai_thuoc", "mo_ta_benh", "trieu_chung",
    "lieu_luong_cach_dung", "nguyen_lieu", "cong_hieu", "chu_y", "ghi_chu",
    "doi_tuong_phu_hop", "luu_y", "cong_dung_khac",
    "", "", "", "", "", ""
]

PROMPT = (
    "Phân tích kỹ nội dung TXT sau và điền đầy đủ thông tin vào các cột sau, không được bỏ sót bất kỳ chi tiết nào nếu có:\n"
    "ma_benh, ten_benh, ten_bai_thuoc, mo_ta_benh, trieu_chung, lieu_luong_cach_dung, nguyen_lieu, cong_hieu, chu_y, ghi_chu, doi_tuong_phu_hop, luu_y, cong_dung_khac.\n"
    "Mỗi bài thuốc nằm dưới dòng bắt đầu bằng ## <số>. <tên bệnh> thì cột ma_benh điền số đó, cột ten_benh điền đúng tên bệnh đó cho tất cả bài thuốc thuộc chương này.\n"
    "Phải phân tích và điền chi tiết từng trường, ví dụ:\n"
    "1,\"sốt cao, buồn phiền khát nước\",\"cháo lá tre, thạch cao\",\"Sốt cao (nhiệt độ cơ thể trên 39°C).\",\"Thân nhiệt tăng cao trên 39 độ, miệng khô khốc, khát nước liên tục, tâm trạng bồn chồn, bứt rứt khó chịu, mạch nhanh\",\"Dùng 200g lá tre tươi, rửa sạch, 100g thạch cao sống, cho vào 500ml nước sắc kỹ lấy nước bỏ bã. Cho 100g gạo tẻ, dùng nước thuốc vừa sắc, nấu thành cháo. Mỗi ngày ăn 2-3 lần.\",\"lá tre tươi, thạch cao sống, gạo tẻ, nước\",\"Hạ hỏa, giải khát, giải phiền. Bổ phổi.\",\"Khi nào cơn sốt lui thì ngừng uống thuốc.\",,,,,,,,,,,,\n"
    "Chỉ trả về bảng CSV, mỗi trường một cột, không thêm giải thích, không thêm ký hiệu markdown.\n"
    "Nếu không có thông tin thì để trống."
)

def read_chunks(chunk_file):
    with open(chunk_file, "r", encoding="utf-8") as f:
        content = f.read()
    chunks = [chunk.strip() for chunk in content.split('\n\n') if chunk.strip()]
    return chunks

def extract_ma_benh_and_ten_benh(chunk):
    match = re.search(r'^##\s*(\d+)\.\s*(.+)', chunk, re.MULTILINE)
    if match:
        ma_benh = match.group(1).strip()
        ten_benh = match.group(2).strip()
        return ma_benh, ten_benh
    return "", ""

def clean_ten_benh(raw_ten_benh):
    # Loại bỏ "Chữa Trị" ở đầu nếu có
    ten_benh = raw_ten_benh.strip(' .,:;')
    ten_benh = re.sub(r'^Chữa Trị\s*', '', ten_benh, flags=re.IGNORECASE)
    return ten_benh

def convert_txt_to_csv(input_file, output_file, num_test_chunks=2):
    chunks = read_chunks(input_file)[:num_test_chunks]
    all_rows = []
    header_found = False

    last_ma_benh = ""
    last_ten_benh = ""
    for chunk in chunks:
        ma_benh, raw_ten_benh = extract_ma_benh_and_ten_benh(chunk)
        if ma_benh and raw_ten_benh:
            last_ma_benh = ma_benh
            last_ten_benh = clean_ten_benh(raw_ten_benh)
        # Nếu không tìm thấy thì dùng giá trị trước đó
        ma_benh = last_ma_benh
        ten_benh = last_ten_benh
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "user", "content": f"{PROMPT}\n\n{chunk}"}
            ],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS
        )
        csv_data = response.choices[0].message.content
        print(f"Raw output:\n{csv_data}\n{'-'*40}")

        try:
            reader = csv.reader(io.StringIO(csv_data))
            for row in reader:
                # Bỏ qua header
                if row and row[0].strip().lower() == "ma_benh":
                    if not header_found:
                        header_found = True
                        continue
                    else:
                        continue
                # Đảm bảo đủ số cột
                while len(row) < len(CSV_COLUMNS):
                    row.append("")
                # Luôn ghi đè ma_benh và ten_benh
                row[0] = ma_benh
                row[1] = ten_benh
                #print(f"DEBUG: ma_benh={row[0]}, ten_benh={row[1]}, row={row}")
                all_rows.append(row)
        except Exception as e:
            print(f"Lỗi xử lý dữ liệu trả về: {e}")

    if all_rows:
        with open(output_file, "w", encoding="utf-8", newline="") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(CSV_COLUMNS)
            writer.writerows(all_rows)
        print(f"Đã chuyển đổi thành công! File CSV lưu tại: {output_file}")
    else:
        print("Không có dữ liệu nào được ghi vào file CSV.")

if __name__ == "__main__":
    convert_txt_to_csv(INPUT_TXT_FILE, OUTPUT_CSV_FILE, num_test_chunks=14)
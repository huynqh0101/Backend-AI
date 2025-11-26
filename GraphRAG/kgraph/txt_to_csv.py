import requests
import csv
import os

# --- Cấu hình API ---
API_URL = "https://api.aistudio.vn/v1/convert_txt_to_csv"
API_KEY = "your_api_key_here"  # Thay bằng API key của bạn

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(BASE_DIR, "data")
INPUT_TXT_FILE = os.path.join(DATA_DIR, "dong_y.txt")
OUTPUT_CSV_FILE = os.path.join(DATA_DIR, "dong_y.csv")

# --- Các cột cần có trong file CSV ---
CSV_COLUMNS = [
    "Tên chính", "Tên khác", "Tên khoa học", "Họ", "Mô tả", "Bộ phận dùng",
    "Nơi sống và thu hái", "Thành phần hoá học", "Tính vị, tác dụng",
    "Công dụng, chỉ định và phối hợp", "Bệnh", "Liều dùng", "Đơn thuốc",
    "", "", "", "", "", "", "", "", ""
]

PROMPT = (
    "Hãy chuyển đổi nội dung TXT sau thành dữ liệu CSV. "
    "Mỗi dòng là một cây thuốc, điền thông tin vào các cột sau: "
    "Tên chính, Tên khác, Tên khoa học, Họ, Mô tả, Bộ phận dùng, Nơi sống và thu hái, "
    "Thành phần hoá học, Tính vị, tác dụng, Công dụng, chỉ định và phối hợp, Bệnh, Liều dùng, Đơn thuốc. "
    "Nếu không có thông tin thì để trống. Trả về dữ liệu dạng mảng các dòng, mỗi dòng là một cây thuốc."
)

# --- Hàm chia nhỏ văn bản theo dòng ---
def split_text_by_lines(text, chunk_size=1000):
    lines = text.split('\n')
    for i in range(0, len(lines), chunk_size):
        yield '\n'.join(lines[i:i+chunk_size])

# --- Hàm gọi API ---
def convert_txt_to_csv(input_file, output_file, chunk_size=1000):
    with open(input_file, "r", encoding="utf-8") as file:
        txt_content = file.read()

    chunks = list(split_text_by_lines(txt_content, chunk_size))
    all_rows = []

    for idx, chunk in enumerate(chunks):
        # Gửi yêu cầu tới API
        response = requests.post(
            API_URL,
            headers={"Authorization": f"Bearer {API_KEY}"},
            json={
                "text": chunk,
                "columns": CSV_COLUMNS,
                "prompt": PROMPT
            }
        )

        # Kiểm tra phản hồi từ API
        if response.status_code == 200:
            csv_data = response.json().get("csv_data")
            if csv_data:
                all_rows.extend(csv_data)
            else:
                print(f"Chunk {idx+1}: Không nhận được dữ liệu CSV từ API.")
        else:
            print(f"Chunk {idx+1}: Lỗi API: {response.status_code} - {response.text}")

    # Ghi dữ liệu vào file CSV
    if all_rows:
        with open(output_file, "w", encoding="utf-8", newline="") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(CSV_COLUMNS)
            writer.writerows(all_rows)
        print(f"Đã chuyển đổi thành công! File CSV lưu tại: {output_file}")
    else:
        print("Không có dữ liệu nào được ghi vào file CSV.")

# --- Chạy chương trình ---
if __name__ == "__main__":
    convert_txt_to_csv(INPUT_TXT_FILE, OUTPUT_CSV_FILE, chunk_size=100)
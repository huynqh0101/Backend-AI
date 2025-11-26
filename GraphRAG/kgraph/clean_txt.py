import re

def clean_txt(input_file, output_file):
    with open(input_file, "r", encoding="utf-8") as f:
        lines = f.readlines()
    cleaned = []
    for line in lines:
        # Xóa số trang (dòng chỉ chứa số hoặc "Trang ...")
        if re.match(r"^\s*\d+\s*$", line) or re.match(r"^\s*Trang\s*\d+\s*$", line, re.IGNORECASE):
            continue
        # Xóa các ký tự thừa, dòng trống
        line = line.strip()
        if line:
            cleaned.append(line)
    with open(output_file, "w", encoding="utf-8") as f:
        for line in cleaned:
            f.write(line + "\n")
    print(f"✓ Đã làm sạch và lưu vào: {output_file}")

if __name__ == "__main__":
    clean_txt("../data/cay_thuoc.txt", "../data/cay_thuoc.txt")
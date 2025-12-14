import json
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import numpy as np
import re
import os

# Cấu hình đường dẫn 2 file JSON
DATA_FILE_1 = '../../data/benchmark/1hopv2.json'
DATA_FILE_2 = '../../data/benchmark/dongyi_all_questions.json'
OUTPUT_DIR = "charts_all"  # Thư mục lưu ảnh

# MAPPING TIẾNG VIỆT → TIẾNG ANH
QUESTION_TYPE_TRANSLATION = {
    # 2-HOP
    '2hop_disease_remedy_ingredients': '2-Hop: Disease → Remedy → Ingredients',
    '2hop_herb_family_herb': '2-Hop: Herb → Family → Other Herbs',
    '2hop_remedy_effect_remedy': '2-Hop: Remedy → Effect → Similar Remedies',
    '2hop_disease_symptom_remedy': '2-Hop: Disease → Symptom → Remedy',
    '2hop_symptom_disease_remedy': '2-Hop: Symptom → Disease → Remedy',
    '2hop_symptom_disease_herb': '2-Hop: Symptom → Disease → Herb',
    '2hop_disease_symptom_herb': '2-Hop: Disease → Symptom → Herb',
    '2hop_remedy_ingredient_herb': '2-Hop: Remedy → Ingredient → Herb',
    
    # MIXED
    'mixed_herb_scientific_disease': 'Mixed: Herb Scientific Name + Disease',
    'mixed_herb_properties_disease': 'Mixed: Herb Properties + Disease',
    'mixed_herb_scientific_properties': 'Mixed: Herb Scientific Name + Properties',
    'mixed_remedy_ingredients_disease': 'Mixed: Remedy Ingredients + Disease',
    'mixed_remedy_ingredients_usage': 'Mixed: Remedy Ingredients + Usage',
    'mixed_herb_chemical_usage': 'Mixed: Herb Chemical + Usage',
    'mixed_herb_usage_dosage': 'Mixed: Herb Usage + Dosage',
    'mixed_disease_symptoms_herbs': 'Mixed: Disease Symptoms + Herbs',
    
    # 1-HOP (nếu có)
    'herb_to_disease': '1-Hop: Herb → Disease',
    'herb_to_family': '1-Hop: Herb → Family',
    'herb_properties': '1-Hop: Herb Properties',
    'disease_to_remedy': '1-Hop: Disease → Remedy',
    'remedy_to_ingredients': '1-Hop: Remedy → Ingredients',
    
    # TIẾNG VIỆT VIẾT HOA (từ ảnh của bạn)
    'THUỘC_HỌ': 'Family Classification',
    'ĐIỀU_TRỊ': 'Treatment/Disease',
    'NƠI_SỐNG_THU_HÁI': 'Habitat & Harvesting',
    'SỬ_DỤNG_BỘ_PHẬN': 'Used Parts',
    'CÔNG_DỤNG': 'Usage/Function',
    'CÒN_GỌI_LÀ': 'Alternative Names',
    'TÍNH_VỊ_TÁC_DỤNG': 'Properties & Effects',
    'THÀNH_PHẦN_HÓA_HỌC': 'Chemical Composition',
    'LIỀU_DÙNG': 'Dosage',
    'LÀ_DƯỢC_LIỆU_TỪ': 'Medicinal Material From',
    'CHỨA_NGUYÊN_LIỆU': 'Contains Ingredients',
    'CÓ_CÔNG_HIỆU': 'Has Effect',
}

def translate_question_type(qtype):
    """Dịch loại câu hỏi sang tiếng Anh"""
    return QUESTION_TYPE_TRANSLATION.get(qtype, qtype)

def load_data(filepath):
    """Load dữ liệu từ file JSON"""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def tokenize(text):
    """Tách từ từ văn bản"""
    if isinstance(text, list):
        text = " ".join(map(str, text))
    elif not isinstance(text, str):
        text = str(text)
    return re.findall(r'\w+', text.lower())

def merge_datasets(file1, file2):
    """Gộp 2 bộ dữ liệu thành 1"""
    print(f"\n{'='*80}")
    print("ĐANG GỘP DỮ LIỆU...")
    print(f"{'='*80}")
    
    data1 = load_data(file1)
    data2 = load_data(file2)
    
    # Xử lý nếu data là dict (có train/test)
    if isinstance(data1, dict):
        full_data1 = data1.get('train', []) + data1.get('test', [])
    else:
        full_data1 = data1
    
    if isinstance(data2, dict):
        full_data2 = data2.get('train', []) + data2.get('test', [])
    else:
        full_data2 = data2
    
    # Gộp 2 bộ
    merged_data = full_data1 + full_data2
    
    print(f"✅ File 1 ({file1.split('/')[-1]}): {len(full_data1):,} câu")
    print(f"✅ File 2 ({file2.split('/')[-1]}): {len(full_data2):,} câu")
    print(f"✅ TỔNG CỘNG: {len(merged_data):,} câu")
    
    return merged_data

def analyze_dataset(data):
    """Phân tích dataset"""
    print(f"\n{'='*80}")
    print("ĐANG PHÂN TÍCH DỮ LIỆU...")
    print(f"{'='*80}")
    
    # 1. QUESTION DISTRIBUTION
    q_types = [item.get('question_type', 'Unknown') for item in data]
    type_counts = Counter(q_types)
    
    print(f"\n📊 Phân bố loại câu hỏi:")
    for qtype, count in type_counts.most_common():
        translated = translate_question_type(qtype)
        print(f"   {translated:<50} {count:>6,} ({count/len(data)*100:>5.1f}%)")
    
    # 2. LEXICAL STATISTICS (Độ dài câu)
    q_lengths = []
    a_lengths = []
    
    for item in data:
        q_len = len(tokenize(item['question']))
        q_lengths.append(q_len)
        
        if 'answer' in item:
            a_len = len(tokenize(item['answer']))
            a_lengths.append(a_len)
    
    print(f"\n📏 Thống kê độ dài:")
    print(f"   Câu hỏi - Trung bình: {np.mean(q_lengths):.1f} từ, Min: {min(q_lengths)}, Max: {max(q_lengths)}")
    if a_lengths:
        print(f"   Câu trả lời - Trung bình: {np.mean(a_lengths):.1f} từ, Min: {min(a_lengths)}, Max: {max(a_lengths)}")
    
    # 3. TOKEN FREQUENCY
    stopwords = set(['là', 'của', 'những', 'các', 'có', 'gì', 'nào', 'được', 'trong', 'với', 'và', 'cho', 'để', 'như']) 
    
    q_tokens = []
    a_tokens = []
    
    for item in data:
        q_tokens.extend([t for t in tokenize(item['question']) if t not in stopwords])
        if 'answer' in item:
            a_tokens.extend([t for t in tokenize(item['answer']) if t not in stopwords])
    
    q_token_counts = Counter(q_tokens).most_common(20)
    a_token_counts = Counter(a_tokens).most_common(20)
    
    print(f"\n🔤 Top-10 tokens trong câu hỏi:")
    for word, count in q_token_counts[:10]:
        print(f"   {word:<20} {count:>6,}")
    
    if a_token_counts:
        print(f"\n🔤 Top-10 tokens trong câu trả lời:")
        for word, count in a_token_counts[:10]:
            print(f"   {word:<20} {count:>6,}")

    return type_counts, q_lengths, q_token_counts, a_token_counts

def plot_charts(type_counts, q_lengths, q_token_counts, a_token_counts, output_dir):
    """Vẽ các biểu đồ"""
    print(f"\n{'='*80}")
    print("ĐANG VẼ BIỂU ĐỒ...")
    print(f"{'='*80}")
    
    os.makedirs(output_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")
    
    # --- Biểu đồ 1: Question Distribution (DỊCH SANG TIẾNG ANH) ---
    print("\n📊 Biểu đồ 1: Phân bố loại câu hỏi...")
    plt.figure(figsize=(10, 6))
    
    # Dịch sang tiếng Anh
    types_translated = [translate_question_type(t) for t in type_counts.keys()]
    counts = list(type_counts.values())
    
    # Sắp xếp theo số lượng giảm dần
    sorted_data = sorted(zip(types_translated, counts), key=lambda x: x[1], reverse=True)
    types_sorted = [x[0] for x in sorted_data]
    counts_sorted = [x[1] for x in sorted_data]
    
    sns.barplot(x=counts_sorted, y=types_sorted, palette="viridis")
    plt.title("Phân bố loại câu hỏi", fontsize=16, weight='bold')
    plt.xlabel("Số lượng", fontsize=14)
    plt.ylabel("Loại câu hỏi", fontsize=14)
    plt.tight_layout()
    chart1_path = os.path.join(output_dir, "question_distribution.png")
    plt.savefig(chart1_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✅ Đã lưu: {chart1_path}")

    # --- Biểu đồ 2: Lexical Statistics (Histogram độ dài) ---
    print("\n📏 Biểu đồ 2: Phân bố độ dài câu hỏi...")
    plt.figure(figsize=(10, 6))
    sns.histplot(q_lengths, kde=True, bins=30, color="skyblue")
    plt.title("Phân bố độ dài câu hỏi (Số từ mỗi câu)", fontsize=16, weight='bold')
    plt.xlabel("Số từ", fontsize=14)
    plt.ylabel("Số lượng câu hỏi", fontsize=14)
    plt.tight_layout()
    chart2_path = os.path.join(output_dir, "lexical_statistics.png")
    plt.savefig(chart2_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✅ Đã lưu: {chart2_path}")

    # --- Biểu đồ 3a: Token Frequency in Questions ---
    print("\n🔤 Biểu đồ 3a: Top-20 tokens trong câu hỏi...")
    plt.figure(figsize=(8, 10))
    q_words = [x[0] for x in q_token_counts]
    q_freqs = [x[1] for x in q_token_counts]
    sns.barplot(x=q_freqs, y=q_words, color="#34495e")  # Xám xanh đậm
    plt.title("Top-20 từ xuất hiện nhiều nhất trong câu hỏi", fontsize=20, weight='bold')
    plt.xlabel("Tần suất", fontsize=18)
    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)
    plt.tight_layout()
    chart3a_path = os.path.join(output_dir, "token_frequency_questions.png")
    plt.savefig(chart3a_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✅ Đã lưu: {chart3a_path}")

    # --- Biểu đồ 3b: Token Frequency in Answers ---
    if a_token_counts:
        print("\n🔤 Biểu đồ 3b: Top-20 tokens trong câu trả lời...")
        plt.figure(figsize=(8, 10))
        a_words = [x[0] for x in a_token_counts]
        a_freqs = [x[1] for x in a_token_counts]
        sns.barplot(x=a_freqs, y=a_words, color="#0E562C")  # Xanh lá đậm
        plt.title("Top-20 từ xuất hiện nhiều nhất trong câu trả lời", fontsize=20, weight='bold')
        plt.xlabel("Tần suất", fontsize=18)
        plt.xticks(fontsize=16)
        plt.yticks(fontsize=16)
        plt.tight_layout()
        chart3b_path = os.path.join(output_dir, "token_frequency_answers.png")
        plt.savefig(chart3b_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"   ✅ Đã lưu: {chart3b_path}")

def calc_vocab_and_ttr(data):
    """Tính Vocabulary Size và Type-Token Ratio"""
    print(f"\n{'='*80}")
    print("THỐNG KÊ TỪ VỰNG")
    print(f"{'='*80}")
    
    stopwords = set(['là', 'của', 'những', 'các', 'có', 'gì', 'nào', 'được', 'trong', 'với', 'và', 'cho', 'để', 'như'])
    
    q_tokens = []
    a_tokens = []
    
    for item in data:
        q_tokens.extend([t for t in tokenize(item['question']) if t not in stopwords])
        if 'answer' in item:
            a_tokens.extend([t for t in tokenize(item['answer']) if t not in stopwords])
    
    q_vocab = set(q_tokens)
    a_vocab = set(a_tokens)
    
    q_ttr = len(q_vocab) / len(q_tokens) if q_tokens else 0
    a_ttr = len(a_vocab) / len(a_tokens) if a_tokens else 0
    
    print(f"\n📚 Câu hỏi (Questions):")
    print(f"   - Tổng số tokens: {len(q_tokens):,}")
    print(f"   - Vocabulary size: {len(q_vocab):,}")
    print(f"   - Type-Token Ratio (TTR): {q_ttr:.4f}")
    
    if a_tokens:
        print(f"\n📚 Câu trả lời (Answers):")
        print(f"   - Tổng số tokens: {len(a_tokens):,}")
        print(f"   - Vocabulary size: {len(a_vocab):,}")
        print(f"   - Type-Token Ratio (TTR): {a_ttr:.4f}")
    
    # TẠO BẢNG LATEX
    print(f"\n{'='*80}")
    print("📊 BẢNG LATEX - THỐNG KÊ TỪ VỰNG")
    print(f"{'='*80}")
    
    latex_table = f"""
\\begin{{table}}[H]
\\centering
\\begin{{tabular}}{{l c c}}
\\hline
\\textbf{{Chỉ số}} & \\textbf{{Câu hỏi}} & \\textbf{{Câu trả lời}} \\\\
\\hline
Kích thước từ vựng & {len(q_vocab):,} & {len(a_vocab):,} \\\\
Tỷ lệ Type-Token (TTR) & {q_ttr:.4f} & {a_ttr:.4f} \\\\
\\hline
\\end{{tabular}}
\\caption{{Thống kê từ vựng của câu hỏi và câu trả lời}}
\\label{{tab:vocab_stats}}
\\end{{table}}
"""
    
    print(latex_table)
    
    # LƯU VÀO FILE
    latex_file = os.path.join(OUTPUT_DIR, "vocab_statistics.tex")
    with open(latex_file, 'w', encoding='utf-8') as f:
        f.write(latex_table)
    
    print(f"✅ Đã lưu bảng LaTeX: {latex_file}")
    
    # TẠO BẢNG CHI TIẾT HỖN (TẤT CẢ THỐNG KÊ)
    create_detailed_stats_table(data, q_tokens, a_tokens, q_vocab, a_vocab)
    
    return {
        'q_vocab_size': len(q_vocab),
        'a_vocab_size': len(a_vocab),
        'q_ttr': q_ttr,
        'a_ttr': a_ttr,
        'q_total_tokens': len(q_tokens),
        'a_total_tokens': len(a_tokens)
    }

def create_detailed_stats_table(data, q_tokens, a_tokens, q_vocab, a_vocab):
    """Tạo bảng thống kê chi tiết hơn"""
    
    # Tính các chỉ số bổ sung
    q_lengths = [len(tokenize(item['question'])) for item in data]
    
    # SỬA LỖI Ở ĐÂY - THIẾU VÒNG LẶP FOR
    a_lengths = []
    for item in data:
        if 'answer' in item:
            a_len = len(tokenize(item['answer']))
            a_lengths.append(a_len)
    
    avg_q_len = np.mean(q_lengths)
    avg_a_len = np.mean(a_lengths) if a_lengths else 0
    
    q_ttr = len(q_vocab) / len(q_tokens) if q_tokens else 0
    a_ttr = len(a_vocab) / len(a_tokens) if a_tokens else 0
    
    # Đếm số lượng câu hỏi theo loại
    q_types = [item.get('question_type', 'Unknown') for item in data]
    type_counts = Counter(q_types)
    
    hop1_count = sum(count for qtype, count in type_counts.items() 
                     if not qtype.startswith(('2hop', 'mixed')))
    hop2_count = sum(count for qtype, count in type_counts.items() 
                     if qtype.startswith('2hop'))
    mixed_count = sum(count for qtype, count in type_counts.items() 
                      if qtype.startswith('mixed'))
    
    print(f"\n{'='*80}")
    print("📊 BẢNG LATEX - THỐNG KÊ CHI TIẾT DATASET")
    print(f"{'='*80}")
    
    detailed_latex = f"""
\\begin{{table}}[H]
\\centering
\\begin{{tabular}}{{l c}}
\\hline
\\textbf{{Chỉ số}} & \\textbf{{Giá trị}} \\\\
\\hline
\\multicolumn{{2}}{{c}}{{\\textbf{{Tổng quan}}}} \\\\
\\hline
Tổng số câu hỏi & {len(data):,} \\\\
Câu hỏi 1-hop & {hop1_count:,} ({hop1_count/len(data)*100:.1f}\\%) \\\\
Câu hỏi 2-hop & {hop2_count:,} ({hop2_count/len(data)*100:.1f}\\%) \\\\
Câu hỏi Mixed & {mixed_count:,} ({mixed_count/len(data)*100:.1f}\\%) \\\\
\\hline
\\multicolumn{{2}}{{c}}{{\\textbf{{Độ dài (từ/câu)}}}} \\\\
\\hline
Câu hỏi (trung bình) & {avg_q_len:.1f} \\\\
Câu hỏi (min) & {min(q_lengths)} \\\\
Câu hỏi (max) & {max(q_lengths)} \\\\
Câu trả lời (trung bình) & {avg_a_len:.1f} \\\\
Câu trả lời (min) & {min(a_lengths) if a_lengths else 0} \\\\
Câu trả lời (max) & {max(a_lengths) if a_lengths else 0} \\\\
\\hline
\\multicolumn{{2}}{{c}}{{\\textbf{{Từ vựng}}}} \\\\
\\hline
Vocabulary size (Câu hỏi) & {len(q_vocab):,} \\\\
Vocabulary size (Câu trả lời) & {len(a_vocab):,} \\\\
Type-Token Ratio (Câu hỏi) & {q_ttr:.4f} \\\\
Type-Token Ratio (Câu trả lời) & {a_ttr:.4f} \\\\
Tổng số tokens (Câu hỏi) & {len(q_tokens):,} \\\\
Tổng số tokens (Câu trả lời) & {len(a_tokens):,} \\\\
\\hline
\\end{{tabular}}
\\caption{{Thống kê chi tiết dataset câu hỏi Đông y}}
\\label{{tab:dataset_detailed_stats}}
\\end{{table}}
"""
    
    print(detailed_latex)
    
    # LƯU VÀO FILE
    detailed_file = os.path.join(OUTPUT_DIR, "detailed_statistics.tex")
    with open(detailed_file, 'w', encoding='utf-8') as f:
        f.write(detailed_latex)
    
    print(f"✅ Đã lưu bảng chi tiết: {detailed_file}")
    
    # TẠO BẢNG PHÂN BỐ THEO LOẠI CÂU HỎI
    create_question_type_distribution_table(type_counts, len(data))

def create_question_type_distribution_table(type_counts, total):
    """Tạo bảng phân bố loại câu hỏi"""
    
    print(f"\n{'='*80}")
    print("📊 BẢNG LATEX - PHÂN BỐ LOẠI CÂU HỎI")
    print(f"{'='*80}")
    
    # Sắp xếp theo số lượng giảm dần, lấy top 10
    top_types = type_counts.most_common(10)
    
    rows = []
    for qtype, count in top_types:
        translated = translate_question_type(qtype)
        percentage = count / total * 100
        rows.append(f"{translated} & {count:,} & {percentage:.1f}\\% \\\\")
    
    distribution_latex = f"""
\\begin{{table}}[H]
\\centering
\\begin{{tabular}}{{l c c}}
\\hline
\\textbf{{Loại câu hỏi}} & \\textbf{{Số lượng}} & \\textbf{{Tỷ lệ}} \\\\
\\hline
{chr(10).join(rows)}
\\hline
\\textbf{{Tổng cộng}} & \\textbf{{{total:,}}} & \\textbf{{100.0\\%}} \\\\
\\hline
\\end{{tabular}}
\\caption{{Phân bố top-10 loại câu hỏi trong dataset}}
\\label{{tab:question_type_distribution}}
\\end{{table}}
"""
    
    print(distribution_latex)
    
    # LƯU VÀO FILE
    dist_file = os.path.join(OUTPUT_DIR, "question_type_distribution.tex")
    with open(dist_file, 'w', encoding='utf-8') as f:
        f.write(distribution_latex)
    
    print(f"✅ Đã lưu bảng phân bố: {dist_file}")

def main():
    try:
        print("="*80)
        print("PHÂN TÍCH TỔNG HỢP 2 BỘ DỮ LIỆU")
        print("="*80)
        
        # 1. Gộp 2 bộ dữ liệu
        merged_data = merge_datasets(DATA_FILE_1, DATA_FILE_2)
        
        # 2. Phân tích
        stats = analyze_dataset(merged_data)
        
        # 3. Vẽ biểu đồ
        plot_charts(*stats, OUTPUT_DIR)
        
        # 4. Thống kê từ vựng (TRẢ VỀ DICT)
        vocab_stats = calc_vocab_and_ttr(merged_data)
        
        print(f"\n{'='*80}")
        print("✅ HOÀN THÀNH!")
        print(f"{'='*80}")
        print(f"\n📁 Tất cả file đã được lưu trong thư mục: {OUTPUT_DIR}/")
        print(f"\n📊 Biểu đồ:")
        print(f"   - question_distribution.png")
        print(f"   - lexical_statistics.png")
        print(f"   - token_frequency_questions.png")
        print(f"   - token_frequency_answers.png")
        print(f"\n📄 Bảng LaTeX:")
        print(f"   - vocab_statistics.tex")
        print(f"   - detailed_statistics.tex")
        print(f"   - question_type_distribution.tex")
        
    except FileNotFoundError as e:
        print(f"\n❌ Lỗi: Không tìm thấy file - {e}")
    except Exception as e:
        print(f"\n❌ Lỗi: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
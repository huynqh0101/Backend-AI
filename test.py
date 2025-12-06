import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from matplotlib.patches import Patch

# 1. Dữ liệu CHUẨN từ ảnh image_41d3a3.png
# Cấu trúc: [Nhãn Trái, Nhãn Phải, % Thắng, % Hòa, % Thua]
# Lưu ý: Tôi sắp xếp Llama lên trên, Deepseek xuống dưới (hoặc ngược lại tùy bạn thích)
# Ở đây tôi xếp theo nhóm để dễ so sánh.

raw_data = [
    # --- NHÓM DEEPSEEK (Vẽ từ dưới lên) ---
    # 2-hop: Win 52.24, Tie 21.29, Lose 26.47
    ["GraphRAG (Deepseek)\n2-hop", "Deepseek-V3", 52.24, 21.29, 26.47],
    
    # 1-hop: Win 72.53, Tie 23.19, Lose 4.28
    ["GraphRAG (Deepseek)\n1-hop", "Deepseek-V3", 72.53, 23.19, 4.28],
    
    # --- KHOẢNG TRẮNG ---
    ["SPACE", "", 0, 0, 0], 

    # --- NHÓM LLAMA ---
    # 2-hop: Win 59.03, Tie 15.2, Lose 25.77
    ["GraphRAG (Llama)\n2-hop", "Llama-3.3-70B", 59.03, 15.20, 25.77],
    
    # 1-hop: Win 84.23, Tie 13.25, Lose 2.52
    ["GraphRAG (Llama)\n1-hop", "Llama-3.3-70B", 84.23, 13.25, 2.52],
]

# Tạo DataFrame
df = pd.DataFrame(raw_data, columns=['Model_Left', 'Model_Right', 'Win', 'Tie', 'Lose'])

# 2. Thiết lập biểu đồ
fig, ax = plt.subplots(figsize=(10, 5))

# Màu sắc (Xanh Teal - Vàng Nhạt - Đỏ Nhạt)
colors = ['#73C6B6', '#F7DC6F', '#F1948A'] 

# Vẽ các thanh xếp chồng (Stacked Bar)
indices = range(len(df))

# Thanh Win (Xanh)
p1 = ax.barh(indices, df['Win'], color=colors[0], edgecolor='white', height=0.65)

# Thanh Tie (Vàng) - bắt đầu từ điểm kết thúc của Win
p2 = ax.barh(indices, df['Tie'], left=df['Win'], color=colors[1], edgecolor='white', height=0.65)

# Thanh Lose (Đỏ) - bắt đầu từ điểm kết thúc của Win + Tie
p3 = ax.barh(indices, df['Lose'], left=df['Win'] + df['Tie'], color=colors[2], edgecolor='white', height=0.65)

# 3. Thêm nhãn % vào bên trong thanh màu xanh
for i, (win_val, label) in enumerate(zip(df['Win'], df['Model_Left'])):
    if label == "SPACE": continue # Bỏ qua dòng trống
    
    # Hiển thị số liệu với dấu +
    ax.text(3, i, f"+{win_val}%", va='center', ha='left', 
            fontsize=11, fontweight='bold', color='#145A32') # Chữ màu xanh đậm cho dễ đọc

# 4. Tùy chỉnh trục Y bên TRÁI (Tên Model/Phương pháp)
ax.set_yticks(indices)
labels_left = df['Model_Left'].copy()
labels_left[df['Model_Left'] == "SPACE"] = "" # Ẩn chữ SPACE
ax.set_yticklabels(labels_left, fontsize=11, fontweight='bold')

# 5. Tùy chỉnh trục Y bên PHẢI (Tên Model đối chứng)
ax2 = ax.twinx()
ax2.set_ylim(ax.get_ylim())
ax2.set_yticks(indices)
labels_right = df['Model_Right'].copy()
labels_right[df['Model_Left'] == "SPACE"] = "" 
ax2.set_yticklabels(labels_right, fontsize=11, fontweight='normal')

# 6. Trang trí hoàn thiện
ax.set_xlim(0, 100) # Giới hạn trục X từ 0 đến 100%
ax.axvline(x=50, color='gray', linestyle='--', linewidth=1.5, alpha=0.5) # Đường đứt nét ở giữa 50%

# Legend (Chú thích)
legend_elements = [
    Patch(facecolor=colors[0], label='GraphRAG Wins'),
    Patch(facecolor=colors[1], label='Tie'),
    Patch(facecolor=colors[2], label='Base Model Wins')
]
ax.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, 1.15), 
          ncol=3, frameon=False, fontsize=11)

# Ẩn khung viền (Spines) cho thoáng
for spine in ['top', 'right', 'left']:
    ax.spines[spine].set_visible(False)
    ax2.spines[spine].set_visible(False)

# Chỉ hiện trục dưới
ax.spines['bottom'].set_visible(True)
ax2.spines['bottom'].set_visible(False)

plt.tight_layout()
plt.show()
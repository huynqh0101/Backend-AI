import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from matplotlib.patches import Patch

# --- 1. DỮ LIỆU CHUẨN (Nhập từ bảng Excel của bạn) ---
# Format: [Tên Model Trái, Tên Model Phải, %Win, %Tie, %Lose]
raw_data = [
    # NHÓM DEEPSEEK (Vẽ từ dưới lên)
    # 2-hop: Win 52.24 - Lose 26.47 = Net +25.77%
    ["GraphRAG + Deepseek-V3\n2-hop", "Deepseek-V3", 52.24, 21.29, 26.47],
    
    # 1-hop: Win 72.53 - Lose 4.28 = Net +68.25%
    ["GraphRAG + Deepseek-V3\n1-hop", "Deepseek-V3", 72.53, 23.19, 4.28],
    
    # Khoảng trắng để tách nhóm
    ["SPACE", "", 0, 0, 0], 

    # NHÓM LLAMA
    # 2-hop: Win 59.03 - Lose 25.77 = Net +33.26%
    ["GraphRAG + Llama\n2-hop", "Llama-3.3-70B", 59.03, 15.20, 25.77],
    
    # 1-hop: Win 84.23 - Lose 2.52 = Net +81.71%
    ["GraphRAG + Llama\n1-hop", "Llama-3.3-70B", 84.23, 13.25, 2.52],
]

df = pd.DataFrame(raw_data, columns=['Model_Left', 'Model_Right', 'Win', 'Tie', 'Lose'])

# --- 2. TÍNH TOÁN NET WIN (HIỆU SỐ) ---
# Đây là con số sẽ được in lên biểu đồ
df['Net_Win'] = df['Win'] - df['Lose']

# --- 3. THIẾT LẬP BIỂU ĐỒ ---
fig, ax = plt.subplots(figsize=(12, 6)) # Kích thước rộng rãi
colors = ['#69c7be', '#fce08a', '#ff6b6b'] # Xanh Teal - Vàng - Đỏ nhạt
indices = range(len(df))

# VẼ CÁC THANH (Dùng tỷ lệ Win/Tie/Lose thật để vẽ độ dài -> Trực quan)
p1 = ax.barh(indices, df['Win'], color=colors[0], edgecolor='white', height=0.65)
p2 = ax.barh(indices, df['Tie'], left=df['Win'], color=colors[1], edgecolor='white', height=0.65)
p3 = ax.barh(indices, df['Lose'], left=df['Win'] + df['Tie'], color=colors[2], edgecolor='white', height=0.65)

# --- 4. GHI NHÃN NET WIN ---
for i, (win_len, net_win, label) in enumerate(zip(df['Win'], df['Net_Win'], df['Model_Left'])):
    if label == "SPACE": continue
    
    # Tạo chuỗi hiển thị: Ví dụ "+81.7%"
    sign = "+" if net_win > 0 else ""
    label_text = f"{sign}{net_win:.1f}%"
    
    # Đặt nhãn:
    # - Vị trí x = 2 (cách lề trái một chút)
    # - Màu chữ: Xanh đậm (để nổi trên nền xanh nhạt)
    # - Font đậm (bold)
    ax.text(2, i, label_text, va='center', ha='left', 
            fontsize=12, fontweight='bold', color='#145A32')

# --- 5. TÙY CHỈNH GIAO DIỆN (Trục, Legend, Viền) ---
ax.set_yticks(indices)

# Trục Y bên trái (Phương pháp)
labels_left = df['Model_Left'].copy()
labels_left[df['Model_Left'] == "SPACE"] = ""
ax.set_yticklabels(labels_left, fontsize=11, fontweight='bold')

# Trục Y bên phải (Model gốc)
ax2 = ax.twinx()
ax2.set_ylim(ax.get_ylim())
ax2.set_yticks(indices)
labels_right = df['Model_Right'].copy()
labels_right[df['Model_Left'] == "SPACE"] = "" 
ax2.set_yticklabels(labels_right, fontsize=11, fontweight='bold')

# Giới hạn trục X và đường kẻ dọc 50%
ax.set_xlim(0, 100)
ax.axvline(x=50, color='gray', linestyle='--', linewidth=1.5, alpha=0.5)

# Legend (Chú thích)
legend_elements = [
    Patch(facecolor=colors[0], label='GraphRAG Wins'),
    Patch(facecolor=colors[1], label='Tie'),
    Patch(facecolor=colors[2], label='Base Model Wins')
]
ax.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, 1.15), 
          ncol=3, frameon=False, fontsize=11)

# Xóa khung viền thừa cho sạch đẹp
for spine in ['top', 'right', 'left']:
    ax.spines[spine].set_visible(False)
    ax2.spines[spine].set_visible(False)
ax2.spines['bottom'].set_visible(False) # Ẩn luôn trục dưới

plt.tight_layout()
plt.show()
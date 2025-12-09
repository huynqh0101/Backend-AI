import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from matplotlib.patches import Patch

# Tăng toàn bộ cỡ chữ lên 13
plt.rcParams.update({'font.size': 13})

# --- 1. DỮ LIỆU CHUẨN ---
raw_data = [
    # NHÓM DEEPSEEK (Vị trí 0 và 1)
    ["GraphRAG + Deepseek-V3\n2-hop", "Deepseek-V3", 52.24, 21.29, 26.47],
    ["GraphRAG + Deepseek-V3\n1-hop", "Deepseek-V3", 72.53, 23.19, 4.28],
    
    # NHÓM LLAMA (Vị trí 2 và 3)
    ["GraphRAG + Llama\n2-hop", "Llama-3.3-70B", 59.03, 15.20, 25.77],
    ["GraphRAG + Llama\n1-hop", "Llama-3.3-70B", 84.23, 13.25, 2.52],
]

df = pd.DataFrame(raw_data, columns=['Model_Left', 'Model_Right', 'Win', 'Tie', 'Lose'])
df['Net_Win'] = df['Win'] - df['Lose']

# --- 2. THIẾT LẬP VỊ TRỤC Y ---
y_positions = [0, 0.5, 1.0, 1.5]  # Các hàng sát nhau hơn

# --- 3. THIẾT LẬP KÍCH THƯỚC KHUNG HÌNH ---
fig, ax = plt.subplots(figsize=(10, 5)) 

colors = ['#69c7be', '#fce08a', '#ff6b6b'] 

# --- 4. VẼ BIỂU ĐỒ ---
bar_height = 0.27 # Có thể giảm nhẹ chiều cao cột cho phù hợp
p1 = ax.barh(y_positions, df['Win'], color=colors[0], edgecolor='white', height=bar_height)
p2 = ax.barh(y_positions, df['Tie'], left=df['Win'], color=colors[1], edgecolor='white', height=bar_height)
p3 = ax.barh(y_positions, df['Lose'], left=df['Win'] + df['Tie'], color=colors[2], edgecolor='white', height=bar_height)

# --- 5. GHI NHÃN NET WIN ---
for i, (win_len, net_win, label) in enumerate(zip(df['Win'], df['Net_Win'], df['Model_Left'])):
    y_pos = y_positions[i]
    sign = "+" if net_win > 0 else ""
    label_text = f"{sign}{net_win:.1f}%"
    ax.text(2, y_pos, label_text, va='center', ha='left', 
            fontsize=13, fontweight='bold', color='#145A32')

# --- 6. TRANG TRÍ ---
ax.set_yticks(y_positions)
ax.set_yticklabels(df['Model_Left'], fontsize=13, fontweight='bold')

ax2 = ax.twinx()
ax2.set_ylim(ax.get_ylim())
ax2.set_yticks(y_positions)
ax2.set_yticklabels(df['Model_Right'], fontsize=13, fontweight='bold')

ax.set_xlim(0, 100)
ax.axvline(x=50, color='gray', linestyle='--', linewidth=1.5, alpha=0.5)

legend_elements = [
    Patch(facecolor=colors[0], label='Win'),
    Patch(facecolor=colors[1], label='Tie'),
    Patch(facecolor=colors[2], label='Lose')
]

ax.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, 1.15), 
          ncol=3, frameon=True, fontsize=13, framealpha=1, edgecolor='gray')

for spine in ['top', 'right', 'left']:
    ax.spines[spine].set_visible(False)
    ax2.spines[spine].set_visible(False)
ax2.spines['bottom'].set_visible(False)

plt.tight_layout()
plt.show()
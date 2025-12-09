import json

log_file = r"D:\Code\Khoaluan\Backend-AI\GraphRAG\experiments\Result_1hop\deepseek_zero_shot_v2.json"

with open(log_file, "r", encoding="utf-8") as f:
    data = json.load(f)

total_time = 0.0
total_tokens = 0
count = 0

for item in data:
    t = item.get("inference_time")
    tokens = item.get("token_usage")
    if t is not None:
        total_time += float(t)
        count += 1
    if tokens is not None:
        total_tokens += int(tokens)

avg_time = total_time / count if count > 0 else 0
avg_tokens = total_tokens / count if count > 0 else 0

print(f"Tổng thời gian inference_time: {total_time}")
print(f"Tổng số token_usage: {total_tokens}")
print(f"Số lượng bản ghi có inference_time: {count}")
print(f"Thời gian trung bình inference_time: {avg_time}")
print(f"Token trung bình mỗi lần gọi: {avg_tokens}")
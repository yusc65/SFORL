import csv
import os

# 1. list.txt (일반 텍스트 파일로 처리)
with open('./list.yml', 'r') as f:
    log_files = [line.strip() for line in f if line.strip()]

# 2. 로그 파일에서 숫자 읽기
all_rows = []
for file_name in log_files:
    log_path = os.path.join('../logs', file_name)
    with open(log_path, 'r') as f:
        content = f.read().strip()
        numbers = content.split()
        all_rows.append(numbers)

# 3. CSV 저장
with open('output.csv', 'w', newline='') as csv_file:
    writer = csv.writer(csv_file)
    writer.writerows(all_rows)
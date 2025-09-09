import os
import re
import csv

# 각 mix에 대한 정답 유저 번호 리스트
correct_answers = {
    1: [1, 2, 3, 4],
    2: [2, 3, 4],
    3: [3, 4],
    4: [4]
}

# 사용할 환경 리스트
environments = ["halfcheetah", "hopper", "walker2d"]

# 파일이 있는 폴더
log_dir = "abl_logs"

# alpha 값 리스트
alpha_list = ["1p0", "0p5", "0p1", "0p05", "0p01", "0p001", "0p0001", "1e-05"]

# 결과를 저장할 리스트
results = []

# alpha 값별로 루프
for alpha_str in alpha_list:
    for env in environments:
        total_lines = 0   # 전체 줄(시도) 개수
        correct_count = 0 # 정답으로 판정된 줄 개수

        for mix in range(1, 5):
            # 파일 경로 설정
            filename = os.path.join(log_dir, f"{env}_mix_{mix}_medium_{alpha_str}.txt")
            
            if not os.path.exists(filename):
                print(f"파일 없음: {filename} (건너뜀)")
                continue

            with open(filename, 'r') as file:
                lines = file.read().splitlines()

            # 마지막 빈 줄 제거
            if lines and lines[-1] == '':
                lines.pop()

            for line in lines:
                # 라인에서 숫자 추출 → 정수 리스트로 변환
                selected_users = [int(n) for n in re.findall(r'\d+', line)]
                # 정답 리스트와 정확히 일치하는지 체크
                if selected_users == correct_answers[mix]:
                    correct_count += 1
                total_lines += 1

        # 정답률 계산
        accuracy = (correct_count / total_lines) * 100 if total_lines else 0
        print(f"Alpha {alpha_str}, {env}: {accuracy:.2f}%")

        # 결과 리스트에 저장
        results.append({
            "alpha": alpha_str,
            "env": env,
            "accuracy": accuracy
        })

# CSV 파일로 저장
csv_filename = "accuracy_results.csv"
csv_fields = ["alpha", "env", "accuracy"]

with open(csv_filename, 'w', newline='') as csvfile:
    writer = csv.DictWriter(csvfile, fieldnames=csv_fields)
    writer.writeheader()
    for row in results:
        writer.writerow(row)

print(f"결과 CSV 저장 완료: {csv_filename}")
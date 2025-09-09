#!/bin/bash

# 환경 리스트
envs=(halfcheetah hopper walker2d)

# alpha 값 리스트
alphas=(0.05)


# mix_users 리스트
mix_users_list=(1 2 3 4)

# 동시에 실행할 최대 프로세스 수
MAX_JOBS=8

# 현재 실행 중인 프로세스 수 카운터
job_count=0

# 각 env에 대해
for env in "${envs[@]}"
do
    # 각 alpha에 대해
    for alpha in "${alphas[@]}"
    do
        # mix_users 1~4
        for mix_users in "${mix_users_list[@]}"
        do
            # seed 1~1000
            for seed in $(seq 1 100)
            do
                echo "Launching env=${env}, alpha=${alpha}, mix_users=${mix_users}, seed=${seed}"
                
                # 실행: & 붙여서 백그라운드 실행
                python experiment.py \
                    --env $env \
                    --dataset mix \
                    --mix_dataset medium \
                    --mix_users $mix_users \
                    --model_type sfl \
                    --fed_type TTFed \
                    --dataset_count 1000 \
                    --seed $seed \
                    --cs_alpha $alpha \
                    --ablation True &

                # job 수 증가
                ((job_count++))

                # MAX_JOBS 개 돌고 나면 대기
                if [[ $job_count -ge $MAX_JOBS ]]; then
                    wait    # 모든 백그라운드 job 끝날 때까지 기다림
                    job_count=0
                fi
            done
        done
    done
done
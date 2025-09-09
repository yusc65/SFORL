#!/bin/bash
set -e

mkdir -p logs
NOW=$(date +"%Y%m%d_%H%M%S")

EXPERIMENTS=(
  "1 hopper SCAFFOLD 231"
  "2 hopper SCAFFOLD 231"
  "3 hopper SCAFFOLD 231"
  "4 hopper SCAFFOLD 231" 
  "1 halfcheetah SCAFFOLD 231"
  "2 halfcheetah SCAFFOLD 231"
  "3 halfcheetah SCAFFOLD 231"
  "4 halfcheetah SCAFFOLD 231"
  "1 walker2d SCAFFOLD 231"
  "2 walker2d SCAFFOLD 231"
  "3 walker2d SCAFFOLD 231"
  "4 walker2d SCAFFOLD 231"
)
EXPERIMENTSS=(
  "2 walker2d 0.2 0"
  "4 walker2d 0.2 0"
  "6 walker2d 0.2 0"
  "8 walker2d 0.2 0"
  "2 walker2d 0.2 1"
  "4 walker2d 0.2 1"
  "6 walker2d 0.2 1"
  "8 walker2d 0.2 1"
)

GPU_SETS=(
  "0,1,2,3,4"
  "1,2,3,4,5"
  "2,3,4,5,6"
  "3,4,5,6,7"
  "4,5,6,7,0"
  "5,6,7,0,1"
  "6,7,0,1,2"
  "7,0,1,2,3"
)

COUNT=0

for EXP in "${EXPERIMENTS[@]}"; do
  set -- $EXP
  N_MED=$1
  ENV=$2
  FED=$3
  SEED=$4

  # 라운드로빈으로 GPU 세트 선택
  GPU_IDX=$((COUNT % ${#GPU_SETS[@]}))
  GPU_SET=${GPU_SETS[$GPU_IDX]}

  LOG_NAME="out/${NOW}_${ENV}_${N_MED}med_5clients_${FED}_seed${SEED}.out"
  echo "[RUN] ${ENV} | ${N_MED}med | fed_type=${FED} | seed=${SEED} | GPUs=${GPU_SET}"

  nohup bash -c "CUDA_VISIBLE_DEVICES=${GPU_SET} python -u experiment.py \
    --env ${ENV} \
    --dataset mix \
    --mix_users ${N_MED} \
    --model_type sfl \
    --fed_type ${FED} \
    --seed ${SEED}" > "${LOG_NAME}" 2>&1 &

  COUNT=$((COUNT+1))
  sleep 1
done

echo "All experiments launched!"
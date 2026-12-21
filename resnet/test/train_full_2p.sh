#!/bin/bash

################ 基础配置参数 ################
Network="ResNet50_ID0095_for_PyTorch"
batch_size=1028
export RANK_SIZE=2
export RANK_ID_START=0
data_path=""
precision_mode="allow_mix_precision"
train_epochs=90
workers=32

################ 参数解析（同时支持等号/空格写法） ################
# 示例：
#   bash train_full_2p.sh --data_path=/data/imagenet
#   bash train_full_2p.sh --data_path /data/imagenet
while [ $# -gt 0 ]; do
  case "$1" in
    --data_path=*)
      data_path="${1#*=}"; shift ;;
    --data_path)
      data_path="$2"; shift 2 ;;
    --batch_size=*)
      batch_size="${1#*=}"; shift ;;
    --batch_size)
      batch_size="$2"; shift 2 ;;
    --precision_mode=*)
      precision_mode="${1#*=}"; shift ;;
    --precision_mode)
      precision_mode="$2"; shift 2 ;;
    *)
      # 其他参数不影响本脚本（忽略）
      shift ;;
  esac
done

# 必填参数校验
if [[ -z "${data_path}" ]]; then
    echo "[Error] para \"data_path\" must be config"
    exit 1
fi

############### 指定训练脚本执行路径 ###############
cur_path=`pwd`
cur_path_last_dirname=${cur_path##*/}
if [ x"${cur_path_last_dirname}" == x"test" ]; then
    test_path_dir=${cur_path}
    cd ..
    cur_path=`pwd`
else
    test_path_dir=${cur_path}/test
fi

################ 日志输出目录 ################
ASCEND_DEVICE_ID=6
if [ -d ${test_path_dir}/output/${ASCEND_DEVICE_ID} ]; then
    rm -rf ${test_path_dir}/output/${ASCEND_DEVICE_ID}
    mkdir -p ${test_path_dir}/output/${ASCEND_DEVICE_ID}
else
    mkdir -p ${test_path_dir}/output/${ASCEND_DEVICE_ID}
fi

export NODE_RANK=0

################ 启动训练脚本 ################
start_time=$(date +%s)
check_etp_flag=`env | grep etp_running_flag`
etp_flag=`echo ${check_etp_flag#*=}`
if [ x"${etp_flag}" != x"true" ]; then
    source ${test_path_dir}/env_npu.sh
fi

# 固定选择优化器（无需从命令行传参）：sgd / adamw / nadamw
OPTIMIZER="nadamw"
echo "=============================================================== OPTIMIZER: ${OPTIMIZER}"
case "$OPTIMIZER" in
  sgd|adamw|nadamw|nesterov) ;;  # 合法
  *) echo "Unknown OPTIMIZER=$OPTIMIZER, fallback to adamw"; OPTIMIZER="adamw";;
esac

if [ "$OPTIMIZER" = "sgd" ]; then
    nohup python3 ./DistributedResnet50/main_apex_d76_npu.py \
        --data "${data_path}" \
        --addr="$(hostname -I | awk '{print $1}')" \
        --seed=49 \
        --workers=16 \
        --learning-rate=0.1 \
        --warmup=4 \
        --precision_mode=${precision_mode} \
        --label-smoothing=0.1 \
        --mom=0.95 \
        --weight-decay=1.0e-05 \
        --static-loss-scale=256 \
        --print-freq=1 \
        --dist-url='tcp://127.0.0.1:50000' \
        --dist-backend='hccl' \
        --multiprocessing-distributed \
        --world-size=1 \
        --rank=0 \
        --benchmark=0 \
        --device='npu' \
        --device-list='6,5' \
        --epochs=${train_epochs} \
        --batch-size=${batch_size} \
        --optimizer-type sgd \
        --fp16 \
        > ${test_path_dir}/output/${ASCEND_DEVICE_ID}/train_${ASCEND_DEVICE_ID}.log 2>&1 &



elif [ "$OPTIMIZER" = "nesterov" ]; then
    nohup python3 ./DistributedResnet50/main_apex_d76_npu.py \
        --data "${data_path}" \
        --addr="$(hostname -I | awk '{print $1}')" \
        --seed=49 \
        --workers=16 \
        --learning-rate=0.1 \
        --warmup=4 \
        --precision_mode=${precision_mode} \
        --label-smoothing=0.1 \
        --mom=0.95 \
        --weight-decay=1.0e-05 \
        --static-loss-scale=256 \
        --print-freq=1 \
        --dist-url='tcp://127.0.0.1:50000' \
        --dist-backend='hccl' \
        --multiprocessing-distributed \
        --world-size=1 \
        --rank=0 \
        --benchmark=0 \
        --device='npu' \
        --device-list='6,5' \
        --epochs=${train_epochs} \
        --batch-size=${batch_size} \
        --optimizer-type sgd \
        --nesterov \
        --fp16 \
        > ${test_path_dir}/output/${ASCEND_DEVICE_ID}/train_${ASCEND_DEVICE_ID}.log 2>&1 &


elif [ "$OPTIMIZER" = "adamw" ]; then
    nohup python3 ./DistributedResnet50/main_apex_d76_npu.py \
        --data "${data_path}" \
        --addr="$(hostname -I | awk '{print $1}')" \
        --seed=49 \
        --workers=16 \
        --learning-rate=0.0005 \
        --warmup=8 \
        --precision_mode=${precision_mode} \
        --label-smoothing=0.1 \
        --mom=0.9 \
        --weight-decay=1.0e-04 \
        --static-loss-scale=128 \
        --print-freq=1 \
        --dist-url='tcp://127.0.0.1:50000' \
        --dist-backend='hccl' \
        --multiprocessing-distributed \
        --world-size=1 \
        --rank=0 \
        --benchmark=0 \
        --device='npu' \
        --device-list='6,5' \
        --epochs=${train_epochs} \
        --batch-size=${batch_size} \
        --optimizer-type adamw \
        --betas 0.98,0.999 \
        --eps 1e-8 \
        --amsgrad \
        --fp16 \
        > ${test_path_dir}/output/${ASCEND_DEVICE_ID}/train_${ASCEND_DEVICE_ID}.log 2>&1 &


elif [ "$OPTIMIZER" = "nadamw" ]; then
    nohup python3 ./DistributedResnet50/main_apex_d76_npu.py \
        --data "${data_path}" \
        --addr="$(hostname -I | awk '{print $1}')" \
        --seed=49 \
        --workers=16 \
        --learning-rate=0.001 \
        --warmup=8 \
        --precision_mode=${precision_mode} \
        --label-smoothing=0.1 \
        --mom=0.9 \
        --weight-decay=1.0e-04 \
        --static-loss-scale=128 \
        --print-freq=1 \
        --dist-url='tcp://127.0.0.1:50000' \
        --dist-backend='hccl' \
        --multiprocessing-distributed \
        --world-size=1 \
        --rank=0 \
        --benchmark=0 \
        --device='npu' \
        --device-list='6,5' \
        --epochs=${train_epochs} \
        --batch-size=${batch_size} \
        --optimizer-type nadamw \
        --betas 0.98,0.999 \
        --eps 1e-8 \
        --amsgrad \
        --fp16 \
        > ${test_path_dir}/output/${ASCEND_DEVICE_ID}/train_${ASCEND_DEVICE_ID}.log 2>&1 &

fi
wait

################ 获取训练数据 ################
end_time=$(date +%s)
e2e_time=$(( end_time - start_time ))

BatchSize=${batch_size}
DeviceType=`uname -m`
if [[ $precision_mode == "must_keep_origin_dtype" ]]; then
    CaseName=${Network}_bs${BatchSize}_${RANK_SIZE}'p'_'fp32'_'acc'
else
    CaseName=${Network}_bs${BatchSize}_${RANK_SIZE}'p'_'acc'
fi

echo "------------------ Final result ------------------"

# FPS
grep -a "FPS@all" ${test_path_dir}/output/${ASCEND_DEVICE_ID}/train_${ASCEND_DEVICE_ID}.log | awk '{print $11}' \
  >> ${test_path_dir}/output/${ASCEND_DEVICE_ID}/train_${CaseName}_fps.log
FPS=$(awk '{a+=$1} END {if (NR != 0) printf("%.3f",a/NR)}' ${test_path_dir}/output/${ASCEND_DEVICE_ID}/train_${CaseName}_fps.log)
echo "Final Performance images/sec : ${FPS}"

# Train Accuracy
train_accuracy=$(grep -a '* Acc@1' ${test_path_dir}/output/${ASCEND_DEVICE_ID}/train_${ASCEND_DEVICE_ID}.log | awk 'END {print}' | awk -F "Acc@1" '{print $NF}' | awk '{print $1}')
echo "Final Train Accuracy : ${train_accuracy}"
echo "E2E Training Duration sec : ${e2e_time}"

# 单迭代训练时长
if [[ -n "${FPS}" && "${FPS}" != "0" ]]; then
  TrainingTime=$(awk 'BEGIN{printf "%.2f\n", '"${batch_size}"'*1000/'"${FPS}"'}')
else
  TrainingTime=""
fi

# Loss
grep Epoch: ${test_path_dir}/output/${ASCEND_DEVICE_ID}/train_${ASCEND_DEVICE_ID}.log | grep -v Test | awk -F "Loss" '{print $NF}' | awk '{print $1}' \
  >> ${test_path_dir}/output/${ASCEND_DEVICE_ID}/train_${CaseName}_loss.txt
ActualLoss=$(awk 'END {print}' ${test_path_dir}/output/${ASCEND_DEVICE_ID}/train_${CaseName}_loss.txt)

# 汇总
echo "Network = ${Network}" >  ${test_path_dir}/output/${ASCEND_DEVICE_ID}/${CaseName}.log
echo "RankSize = ${RANK_SIZE}" >>  ${test_path_dir}/output/${ASCEND_DEVICE_ID}/${CaseName}.log
echo "BatchSize = ${BatchSize}" >>  ${test_path_dir}/output/${ASCEND_DEVICE_ID}/${CaseName}.log
echo "DeviceType = ${DeviceType}" >>  ${test_path_dir}/output/${ASCEND_DEVICE_ID}/${CaseName}.log
echo "CaseName = ${CaseName}" >>  ${test_path_dir}/output/${ASCEND_DEVICE_ID}/${CaseName}.log
echo "ActualFPS = ${FPS}" >>  ${test_path_dir}/output/${ASCEND_DEVICE_ID}/${CaseName}.log
echo "TrainingTime = ${TrainingTime}" >>  ${test_path_dir}/output/${ASCEND_DEVICE_ID}/${CaseName}.log
echo "TrainAccuracy = ${train_accuracy}" >> ${test_path_dir}/output/${ASCEND_DEVICE_ID}/${CaseName}.log
echo "ActualLoss = ${ActualLoss}" >>  ${test_path_dir}/output/${ASCEND_DEVICE_ID}/${CaseName}.log
echo "E2ETrainingTime = ${e2e_time}" >>  ${test_path_dir}/output/${ASCEND_DEVICE_ID}/${CaseName}.log
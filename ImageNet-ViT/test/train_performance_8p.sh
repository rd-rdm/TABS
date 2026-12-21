#!/bin/bash

################基础配置参数##################
Network="vit_base_patch32_224"
batch_size=4096
export RANK_SIZE=4
data_path="./ImageNet/"
train_epochs=300
learning_rate=0.004

###############安全检查函数###############
function validate_path() {
    local target_dir=$(realpath "$1")
    local safe_root=$(realpath "${cur_path}/test/output")
    
    if [[ ! "${target_dir}" == "${safe_root}"/* ]]; then
        echo "[安全错误] 拒绝操作目录: ${target_dir}" >&2
        echo "合法目录应为: ${safe_root}/[DEVICE_ID]" >&2
        exit 1
    fi
}

###############参数校验###############
for para in $*; do
    if [[ $para == --device_id* ]];then
        device_id=`echo ${para#*=}`
    elif [[ $para == --data_path* ]];then
        data_path=`echo ${para#*=}`
    elif [[ $para == --batch_size* ]];then
        batch_size=`echo ${para#*=}`
    fi
done

# 校验数据集路径
if [[ ! -d ${data_path} ]]; then
    echo "[错误] 数据集路径不存在: ${data_path}" >&2
    exit 1
fi

###############路径设置###############
cur_path=`pwd`
if [[ ${cur_path##*/} == "test" ]]; then
    test_path_dir=${cur_path}
    cd ..
    cur_path=`pwd`
else
    test_path_dir=${cur_path}/test
fi

###############日志目录设置###############
current_time=$(date +"%Y%m%d_%H%M%S")
log_dir="${test_path_dir}/output/${ASCEND_DEVICE_ID:-0}"  # 默认设备ID为0

# 安全检查
validate_path "${log_dir}"
mkdir -p "${log_dir}"

###############启动训练###############
start_time=$(date +%s)

# 环境变量
if ! env | grep -q "etp_running_flag=true"; then
    source ${test_path_dir}/env_npu.sh
fi

# 训练日志（带时间戳）
log_file="${log_dir}/train_${current_time}.log"
echo "训练日志将保存至: ${log_file}"

# 启动训练（不后台运行，不重定向错误输出）
python3 ./vit_train.py \
    --addr=$(hostname -I |awk '{print $1}') \
    --seed=1 \
    --learning-rate=${learning_rate} \
    --weight-decay=0.05 \
    --print-freq=20 \
    --dist-url='tcp://127.0.0.1:41111' \
    --dist-backend='hccl' \
    --multiprocessing-distributed \
    --world-size=1 \
    --rank=0 \
    --device='npu' \
    --epochs=${train_epochs} \
    --amp \
    --opt='AdamW' \
    --warm_up_epochs=40 \
    --batch-size=${batch_size} > "${log_file}"

###############结果处理###############
end_time=$(date +%s)
e2e_time=$(( end_time - start_time ))

# 解析结果
echo "------------------ 最终结果 ------------------"
FPS=$(grep -a 'FPS' "${log_file}" | awk 'END{print $NF}')
train_accuracy=$(grep -a 'Acc@1' "${log_file}" | awk 'END{print $NF}' | sed 's/)//')
echo "最终性能: ${FPS} images/sec"
echo "最终准确率: ${train_accuracy}%"
echo "总训练时长: ${e2e_time}秒"

###############生成报告###############
report_file="${log_dir}/training_report_${current_time}.txt"
cat > "${report_file}" <<EOF
网络模型: ${Network}
Batch大小: ${batch_size}
NPU数量: ${RANK_SIZE}
数据集路径: ${data_path}
---
最终FPS: ${FPS}
测试准确率: ${train_accuracy}%
训练总时长: ${e2e_time}秒
开始时间: $(date -d @${start_time} +"%Y-%m-%d %H:%M:%S")
结束时间: $(date -d @${end_time} +"%Y-%m-%d %H:%M:%S")
EOF

echo "训练报告已保存至: ${report_file}"
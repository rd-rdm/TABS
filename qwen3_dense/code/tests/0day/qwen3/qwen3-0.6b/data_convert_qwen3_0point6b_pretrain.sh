# 修改 ascend-toolkit 路径
source /usr/local/Ascend/ascend-toolkit/8.0.RC2.10/ascend-toolkit/set_env.sh
mkdir ./dataset

for file in /path/to/workspace/c4/c4-train.*.json.gz; do
    filename=$(basename "$file" .json.gz)
    python ./preprocess_data.py \
        --input "$file" \
        --tokenizer-name-or-path /path/to/workspace/qwen3_model \
        --tokenizer-type PretrainedFromHF \
        --handler-name GeneralPretrainHandler \
        --output-prefix "./dataset/${filename}" \
        --json-keys text \
        --workers 8 \
        --dataset-impl mmap \
        --append-eod \
        --log-interval 1000
done
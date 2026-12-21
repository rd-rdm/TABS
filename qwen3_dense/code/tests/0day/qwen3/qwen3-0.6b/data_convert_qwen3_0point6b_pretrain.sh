# 修改 ascend-toolkit 路径
source /ai_test/sqk_file/Ascend/ascend-toolkit/8.0.RC2.10/ascend-toolkit/set_env.sh
mkdir ./dataset

for file in /home/shiqk/sqk_file/c4/c4-train.*.json.gz; do
    filename=$(basename "$file" .json.gz)
    python ./preprocess_data.py \
        --input "$file" \
        --tokenizer-name-or-path /home/shiqk/sqk_file/qwen3_model \
        --tokenizer-type PretrainedFromHF \
        --handler-name GeneralPretrainHandler \
        --output-prefix "./dataset/${filename}" \
        --json-keys text \
        --workers 8 \
        --dataset-impl mmap \
        --append-eod \
        --log-interval 1000
done
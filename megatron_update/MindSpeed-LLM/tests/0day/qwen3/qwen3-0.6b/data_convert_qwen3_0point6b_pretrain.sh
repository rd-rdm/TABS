# 修改 ascend-toolkit 路径
source /usr/local/Ascend/ascend-toolkit/set_env.sh
mkdir -p ./dataset

# python ./preprocess_data.py \
#     --input /home/datasets/c4/c4-train.00000-of-01024.json.gz \
#     --tokenizer-name-or-path /home/model_weights/qwen3-06B-base/ \
#     --tokenizer-type PretrainedFromHF \
#     --handler-name GeneralPretrainHandler \
#     --output-prefix ./dataset/enwiki \
#     --json-keys text \
#     --workers 4 \
#     --log-interval 1000

for file in /home/datasets/c4/c4-train.*.json.gz; do
    filename=$(basename "$file" .json.gz)
    python ./preprocess_data.py \
        --input "$file" \
        --tokenizer-name-or-path /home/model_weights/qwen3-06B-base/ \
        --tokenizer-type PretrainedFromHF \
        --handler-name GeneralPretrainHandler \
        --output-prefix "/home/dataset/${filename}" \
        --json-keys text \
        --workers 8 \
        --dataset-impl mmap \
        --append-eod \
        --log-interval 10000
done

import os
# os.environ['NPU_JIT_COMPILE'] = '0'  # 改为0可能更稳定
os.environ['ASCEND_RT_VISIBLE_DEVICES'] = '0'  # 限制只看到NPU 1

import torch
import torch_npu

seed = 42 

d_model = 512
n_heads = 8
n_layers = 6
d_k = 64
d_v = 64
d_ff = 2048
dropout = 0.1
padding_idx = 0
bos_idx = 2
eos_idx = 3
src_vocab_size = 32000
tgt_vocab_size = 32000
batch_size = 32
epoch_num = 20
early_stop = 5
lr = 1e-4

# greed decode的最大句子长度
max_len = 60
# beam size for bleu
beam_size = 3
# Label Smoothing
use_smoothing = False
# NoamOpt
use_noamopt = False

data_dir = './data'
train_data_path = './data/json/train.json'
dev_data_path = './data/json/dev.json'
test_data_path = './data/json/test.json'
model_path = './experiment/model.pth'
log_path = './experiment/train.log'
output_path = './experiment/output.txt'

# NPU 配置
npu_id = '0'
# 设置环境变量

# 设置设备
if npu_id != '':
    device = torch.device(f"npu:{npu_id}")
    print(f"Using NPU device: {device}")
else:
    device = torch.device('cpu')
    print("Using CPU device")

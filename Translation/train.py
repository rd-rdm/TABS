import torch
import torch.nn as nn
from torch.autograd import Variable
import time
import logging
import sacrebleu
from tqdm import tqdm

import config
from beam_decoder import beam_search
from model import batch_greedy_decode
from utils import chinese_tokenizer_load


import csv, datetime, os
os.makedirs('logs', exist_ok=True)                 # 确保目录存在
csv_path = 'logs/batch-32/98-AdamW1e-4.csv'
if not os.path.exists(csv_path):                   # 只写一次表头
    with open(csv_path, 'w', newline='') as f:
        csv.writer(f).writerow(['epoch', 'train_loss', 'dev_loss', 'bleu', 'total_elapsed_time'])

def run_epoch(data, model, loss_compute):
    total_tokens = 0.
    total_loss = 0.

    for batch in tqdm(data):
        # 将数据移动到设备
        src = batch.src.to(config.device)
        trg = batch.trg.to(config.device)
        src_mask = batch.src_mask.to(config.device)
        trg_mask = batch.trg_mask.to(config.device)
        trg_y = batch.trg_y.to(config.device)
        
        out = model(src, trg, src_mask, trg_mask)
        loss = loss_compute(out, trg_y, batch.ntokens)

        total_loss += loss
        total_tokens += batch.ntokens
    return total_loss / total_tokens


def train(train_data, dev_data, model, criterion, optimizer):
    """训练并保存模型"""
    # 初始化模型在dev集上的最优Loss为一个较大值
    best_dev_bleu = 0.0
    early_stop = config.early_stop
    total_elapsed_time = 0 #总开始时间
    for epoch in range(1, config.epoch_num + 1):
        start_time = time.time() #记录epoch开始时间

        # 模型训练
        model.train()
        train_loss = run_epoch(train_data, model,
                               LossCompute(model.generator, criterion, optimizer))
        # train_bleu = evaluate(train_data, model, mode='train')
        logging.info("Epoch: {}, Train loss: {}".format(epoch, train_loss))

        # 模型验证和测试
        model.eval()
        dev_loss = run_epoch(dev_data, model,
                            LossCompute(model.generator, criterion, None))
        bleu = evaluate(dev_data, model)
        logging.info('Epoch: {}, Dev loss: {}, Dev Bleu Score: {}'.format(epoch, dev_loss, bleu))


        # 追加到 csv
        end_time = time.time()  # 记录epoch结束时间
        elapsed_time = end_time - start_time  # 计算运行时间
        total_elapsed_time += elapsed_time  #计算总运行时间
        with open(csv_path, 'a', newline='') as f:
            csv.writer(f).writerow([epoch, train_loss, dev_loss, bleu, total_elapsed_time])

        # 如果当前epoch的模型在dev集上的loss优于之前记录的最优loss则保存当前模型，并更新最优loss值
        if bleu > best_dev_bleu:
            torch.save(model.state_dict(), config.model_path)
            best_dev_bleu = bleu
            early_stop = config.early_stop
            logging.info("-------- Save Best Model! --------")
        else:
            early_stop -= 1
            logging.info("Early Stop Left: {}".format(early_stop))
        if early_stop == 0:
            logging.info("-------- Early Stop! --------")
            break


class LossCompute:
    """简单的计算损失和进行参数反向传播更新训练的函数"""

    def __init__(self, generator, criterion, opt=None):
        self.generator = generator
        self.criterion = criterion
        self.opt = opt

    def __call__(self, x, y, norm):
        x = self.generator(x)
        loss = self.criterion(x.contiguous().view(-1, x.size(-1)),
                              y.contiguous().view(-1)) / norm
        loss.backward()
        if self.opt is not None:
            self.opt.step()
            if config.use_noamopt:
                self.opt.optimizer.zero_grad()
            else:
                self.opt.zero_grad()
        return loss.data.item() * norm.float()


def evaluate(data, model, mode='dev', use_beam=True):
    """在data上用训练好的模型进行预测，打印模型翻译结果"""
    sp_chn = chinese_tokenizer_load()
    trg = []
    res = []
    with torch.no_grad():
        # 在data的英文数据长度上遍历下标
        for batch in tqdm(data):
            # 对应的中文句子
            cn_sent = batch.trg_text
            src = batch.src
            src_mask = (src != 0).unsqueeze(-2)
            torch.npu.empty_cache()
            if use_beam:
                decode_result, _ = beam_search(model, src, src_mask, config.max_len,
                                               config.padding_idx, config.bos_idx, config.eos_idx,
                                               config.beam_size, config.device)
                decode_result = [h[0] for h in decode_result]
            else:
                decode_result = batch_greedy_decode(model, src, src_mask,
                                                    max_len=config.max_len)
            # 确保解码结果有效
            translation = []
            for _s in decode_result:
                if isinstance(_s, list):
                    # 移除EOS之后的内容
                    if config.eos_idx in _s:
                        eos_pos = _s.index(config.eos_idx)
                        _s = _s[:eos_pos]
                    translation.append(sp_chn.decode_ids(_s))
                else:
                    translation.append("")
            
            trg.extend(cn_sent)
            res.extend(translation)

    # 过滤空结果
        valid_trg = []
        valid_res = []
        for t, r in zip(trg, res):
            if r.strip():  # 只保留非空结果
                valid_trg.append(t)
                valid_res.append(r)
    
        if not valid_res:
            return 0.0
    
    # 计算BLEU分数
        trg = [valid_trg]
        bleu = sacrebleu.corpus_bleu(valid_res, trg, tokenize='zh')
    
    # 记录详细结果用于调试
        logging.debug(f"BLEU计算: {len(valid_res)}个有效样本")
        for i, (t, r) in enumerate(zip(valid_trg, valid_res)):
            if i < 5:  # 只记录前5个样本
                logging.debug(f"参考: {t}")
                logging.debug(f"预测: {r}")
    
    return float(bleu.score)

def test(data, model, criterion):
    with torch.no_grad():
        # 加载模型
        model.load_state_dict(torch.load(config.model_path))
        model = model.to(config.device)
        model.eval()
        # 开始预测
        test_loss = run_epoch(data, model,
                              LossCompute(model.generator, criterion, None))
        bleu_score = evaluate(data, model, 'test')
        logging.info('Final Test - loss: {},  Bleu Score: {}'.format(test_loss, bleu_score))
        return test_loss, bleu_score

def translate(src, model, use_beam=True):
    """用训练好的模型进行预测单句，打印模型翻译结果"""
    sp_chn = chinese_tokenizer_load()
    with torch.no_grad():
        model.load_state_dict(torch.load(config.model_path))
        model = model.to(config.device)
        model.eval()
        src = src.to(config.device)
        src_mask = (src != 0).unsqueeze(-2).to(config.device)
        if use_beam:
            decode_result, _ = beam_search(model, src, src_mask, config.max_len,
                                           config.padding_idx, config.bos_idx, config.eos_idx,
                                           config.beam_size, config.device)
            decode_result = [h[0] for h in decode_result]
        else:
            decode_result = batch_greedy_decode(model, src, src_mask, max_len=config.max_len)
        translation = [sp_chn.decode_ids(_s) for _s in decode_result]
        print(translation[0])

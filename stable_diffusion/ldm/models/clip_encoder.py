import torch
import torch.nn as nn

import open_clip
from PIL import Image

import os 

class CLIPEncoder(nn.Module):
    def __init__(self, clip_version='ViT-B/32', pretrained='', cache_dir=None, device='npu'):
        super().__init__()

        self.clip_version = clip_version
        if not pretrained:
            if self.clip_version == 'ViT-H-14':
                self.pretrained = 'laion2b_s32b_b79k'
            elif self.clip_version == 'ViT-g-14':
                self.pretrained = 'laion2b_s12b_b42k'
            else:
                self.pretrained = 'openai'

        # self.model, _, self.preprocess = open_clip.create_model_and_transforms(self.clip_version,
        #                                                                        pretrained=self.pretrained,
        #                                                                        cache_dir=cache_dir)
        # 定义本地文件路径
        model_path = os.path.join(cache_dir, 'open_clip_pytorch_model.bin')
        # 检查文件是否存在
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at {model_path}")
        # 创建模型并直接从本地文件加载
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            'ViT-H-14',
            pretrained=model_path,  # 直接指定本地权重文件路径
            cache_dir=None
        )
        print(f"Successfully loaded CLIP model from {model_path}")

        self.model.eval()
        self.model.to(device)

        self.device = device

    @torch.no_grad()
    def get_clip_score(self, text, image):
        image = self.preprocess(image).unsqueeze(0).to(self.device)
        image_features = self.model.encode_image(image).float()
        image_features /= image_features.norm(dim=-1, keepdim=True)

        if not isinstance(text, (list, tuple)):
            text = [text]
        text = open_clip.tokenize(text).to(self.device)
        text_features = self.model.encode_text(text).float()
        text_features /= text_features.norm(dim=-1, keepdim=True)
        similarity = image_features @ text_features.T

        return similarity

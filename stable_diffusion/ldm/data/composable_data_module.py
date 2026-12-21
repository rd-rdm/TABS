from functools import partial

import lightning.pytorch as pl
import torch.nn as nn
from ldm.util import instantiate_from_config


class ComposableDataModule(pl.LightningDataModule):


    def __init__(self, train=None, validation=None, test=None, predict=None):
        super().__init__()
        self.dataset_configs = dict()
        if train is not None:
            self.dataset_configs["train"] = train
            self.train_dataloader = partial(self._gen_dataloader, mode="train")
        if validation is not None:
            self.dataset_configs["validation"] = validation
            self.val_dataloader = partial(self._gen_dataloader, mode="validation")
        if test is not None:
            self.dataset_configs["test"] = test
            self.test_dataloader = partial(self._gen_dataloader, mode="test")
        if predict is not None:
            self.dataset_configs["predict"] = predict
            self.predict_dataloader = partial(self._gen_dataloader, mode="predict")

    def setup(self, stage=None):
        self.datasets = dict((k, instantiate_from_config(self.dataset_configs[k])) for k in self.dataset_configs)

    def _gen_dataloader(self, mode):
        return self.datasets[mode]


# import torch
# from torch.utils.data import DataLoader
# from functools import partial
# from ldm.util import instantiate_from_config
# import torch_npu
# from torch.utils.data import IterableDataset
# import yaml

# class ComposableDataModule:

#     def __init__(self, config):
#         self.config = config
#         self.dataset_configs = dict()

#         # 读取 YAML 配置文件中的数据加载参数
#         self.batch_size = self.config['data']['params']['train'].get('batch_size', 32)
#         self.num_workers = self.config['data']['params']['train'].get('num_workers', 4)

#         # 初始化数据加载配置
#         if 'train' in self.config['data']['params']:
#             self.dataset_configs["train"] = self.config['data']['params']['train']
#             self.train_dataloader = partial(self._gen_dataloader, mode="train")
#         if 'validation' in self.config['data']['params']:
#             self.dataset_configs["validation"] = self.config['data']['params']['validation']
#             self.val_dataloader = partial(self._gen_dataloader, mode="validation")
#         if 'test' in self.config['data']['params']:
#             self.dataset_configs["test"] = self.config['data']['params']['test']
#             self.test_dataloader = partial(self._gen_dataloader, mode="test")
#         if 'predict' in self.config['data']['params']:
#             self.dataset_configs["predict"] = self.config['data']['params']['predict']
#             self.predict_dataloader = partial(self._gen_dataloader, mode="predict")

#     def setup(self, stage=None):
#         # 初始化 datasets
#         self.datasets = dict()
#         for k in self.dataset_configs:
#             self.datasets[k] = instantiate_from_config(self.dataset_configs[k])

#     def _gen_dataloader(self, mode):
#         dataset = self.datasets.get(mode)
#         if dataset is None:
#             raise ValueError(f"Dataset for mode {mode} not found.")
        
#         # 获取配置中的 batch_size 和 num_workers
#         batch_size = self.config['data']['params'][mode].get('batch_size', 32)
#         num_workers = self.config['data']['params'][mode].get('num_workers', 4)
        
#         # 如果是 IterableDataset，不允许设置 shuffle=True
#         shuffle = False if isinstance(dataset, IterableDataset) else True
        
#         return DataLoader(
#             dataset,
#             batch_size=batch_size,
#             shuffle=shuffle,
#             num_workers=num_workers,
#             pin_memory=True  # 如果使用 GPU，可以启用 pin_memory
#         )


# import torch
# from torch.utils.data import DataLoader, Dataset, IterableDataset
# from functools import partial
# from ldm.util import instantiate_from_config

# class ComposableDataModule:
#     """
#     数据模块（train、validation、test、predict）
#     """

#     def __init__(self, config):
#         self.config = config
#         self.dataset_configs = dict()

#         # 直接读取 YAML 配置文件中的数据加载参数
#         self.batch_size = self.config['params']['train']['params'].get('batch_size', 32)
#         self.num_workers = self.config['params']['train']['params'].get('num_workers', 4)

#         # 初始化数据加载配置
#         if 'train' in self.config['params']:
#             self.dataset_configs["train"] = self.config['params']['train']
#             self.train_dataloader = partial(self._gen_dataloader, mode="train")
#         if 'validation' in self.config['params']:
#             self.dataset_configs["validation"] = self.config['params']['validation']
#             self.val_dataloader = partial(self._gen_dataloader, mode="validation")
#         if 'test' in self.config['params']:
#             self.dataset_configs["test"] = self.config['params']['test']
#             self.test_dataloader = partial(self._gen_dataloader, mode="test")
#         if 'predict' in self.config['params']:
#             self.dataset_configs["predict"] = self.config['params']['predict']
#             self.predict_dataloader = partial(self._gen_dataloader, mode="predict")

#     def setup(self, stage=None):
#         # 初始化 datasets
#         self.datasets = dict()
#         for k in self.dataset_configs:
#             self.datasets[k] = instantiate_from_config(self.dataset_configs[k])

#     def _gen_dataloader(self, mode):
#         dataset = self.datasets.get(mode)
#         if dataset is None:
#             raise ValueError(f"Dataset for mode {mode} not found.")
        
#         # 获取配置中的 batch_size 和 num_workers
#         batch_size = self.config['params'][mode]['params'].get('batch_size', 32)
#         num_workers = self.config['params'][mode]['params'].get('num_workers', 4)
        
#         # 如果是 IterableDataset，不允许设置 shuffle=True
#         shuffle = False if isinstance(dataset, IterableDataset) else True
        
#         return DataLoader(
#             dataset,
#             batch_size=batch_size,
#             shuffle=shuffle,
#             num_workers=num_workers,
#             pin_memory=True  # 如果使用 GPU，可以启用 pin_memory
#         )


# import torch
# from torch.utils.data import DataLoader, Dataset, IterableDataset
# from functools import partial
# from ldm.util import instantiate_from_config

# class ComposableDataModule:
#     """
#     数据模块（train、validation、test、predict）
#     该模块从配置中读取并初始化训练、验证、测试和预测数据集。
#     """

#     def __init__(self, config):
#         self.config = config
#         self.dataset_configs = dict()

#         # 提取配置文件中的 batch_size 和 num_workers（如果没有指定则使用默认值）
#         self.batch_size = self.config['params'].get('batch_size', 32)
#         self.num_workers = self.config['params'].get('num_workers', 4)

#         # 初始化数据加载配置
#         # 解析并根据 config 中的设置初始化数据加载器
#         if 'train' in self.config['params']:
#             self.dataset_configs["train"] = self.config['params']['train']
#             self.train_dataloader = partial(self._gen_dataloader, mode="train")
#         if 'validation' in self.config['params']:
#             self.dataset_configs["validation"] = self.config['params']['validation']
#             self.val_dataloader = partial(self._gen_dataloader, mode="validation")
#         if 'test' in self.config['params']:
#             self.dataset_configs["test"] = self.config['params']['test']
#             self.test_dataloader = partial(self._gen_dataloader, mode="test")
#         if 'predict' in self.config['params']:
#             self.dataset_configs["predict"] = self.config['params']['predict']
#             self.predict_dataloader = partial(self._gen_dataloader, mode="predict")

#     def setup(self, stage=None):
#         """
#         初始化数据集
#         使用 instantiate_from_config 从配置中实例化数据集（例如 webdataset、tsv 文件等）
#         """
#         self.datasets = dict()
#         for k in self.dataset_configs:
#             self.datasets[k] = instantiate_from_config(self.dataset_configs[k])

#     def _gen_dataloader(self, mode):
#         """
#         根据给定的模式（train/validation/test/predict）返回对应的 DataLoader。
#         """
#         dataset = self.datasets.get(mode)
#         if dataset is None:
#             raise ValueError(f"Dataset for mode {mode} not found.")
        
#         # 从配置文件中读取该模式的 batch_size 和 num_workers
#         batch_size = self.config['params'][mode]['params'].get('batch_size', self.batch_size)
#         num_workers = self.config['params'][mode]['params'].get('num_workers', self.num_workers)
        
#         # 如果是 IterableDataset，不允许设置 shuffle=True
#         shuffle = False if isinstance(dataset, IterableDataset) else True
        
#         return DataLoader(
#             dataset,
#             batch_size=batch_size,
#             shuffle=shuffle,
#             num_workers=num_workers,
#             pin_memory=True  # 如果使用 GPU，可以启用 pin_memory
#         )

from torch_geometric.datasets import ZINC

dataset_dir = '/home/zhanglg/datasets/ZINC'  # 自己有写权限的目录

for split in ['train', 'val', 'test']:
    print(f"Downloading {split} split...")
    ZINC(root=dataset_dir, subset=True, split=split)  # subset=True 下载小数据集

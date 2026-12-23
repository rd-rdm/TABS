from torch.utils.data import default_collate
from torchvision import transforms
import os
import webdataset as wds

from ldm.util import instantiate_from_config
from ldm.data.utils import instantiate_transforms_from_config, identity, keys_filter

from PIL import Image

Image.MAX_IMAGE_PIXELS = None


# def build_dataloader(
#         urls,
#         batch_size,
#         shuffle=-1,
#         partial=False,
#         decode=None,
#         metadata_filters=None,
#         keep_only_keys=None,
#         transformations=None,
#         num_workers=1,
#         cache_size=-1,
#         cache_dir=None,
#         persistent_workers=True):
    
#     # # 手动处理URL分割（针对多节点）
#     # rank = int(os.environ.get('RANK', 0))
#     # world_size = int(os.environ.get('WORLD_SIZE', 1))
    
#     # if world_size > 1 and isinstance(urls, (list, tuple)):
#     #     # 按节点分割URL
#     #     urls = urls[rank::world_size]
#     # TODO(ahmadki): WebDataset supports a "PipeLine" format which is more convenient than the "fluid" format used here
#     # But fluid format results in an error (TypeError: 'FilterFunction' object is not iterable)
#     # which I haven't been able to debug yet.
#     dataset = wds.WebDataset(urls=urls, resampled=True, cache_size=cache_size, cache_dir=cache_dir)


#     ### 添加
#     # # 添加这两行来解决多节点训练问题
#     # dataset = dataset.split_by_node()
#     # dataset = dataset.split_by_worker()
#     # Filter samples based on metadata
#     for filter in metadata_filters or []:
#         dataset = dataset.select(instantiate_from_config(filter))

#     # shuffle
#     dataset = dataset.shuffle(size=shuffle)

#     # decode
#     if isinstance(decode, str):
#         dataset = dataset.decode(decode)
#     else:
#         dataset = dataset.decode()

#     # Filter keys
#     if keep_only_keys:
#         dataset = dataset.map(keys_filter(keep_only_keys))

#     # Apply transformations
#     if transformations is not None:
#         transformations_dict = {k: transforms.Compose([instantiate_transforms_from_config(t) for t in transformations[k]]) for k in transformations.keys()}
#         dataset = dataset.map_dict(**transformations_dict)

#     dataset = dataset.batched(batch_size, partial=partial, collation_fn=default_collate)
#     return wds.WebLoader(dataset, batch_size=None, shuffle=False, num_workers=num_workers, persistent_workers=persistent_workers)



def build_dataloader(
        urls,
        batch_size,
        shuffle=-1,
        partial=False,
        decode=None,
        metadata_filters=None,
        keep_only_keys=None,
        transformations=None,
        num_workers=1,
        cache_size=-1,
        cache_dir=None,
        persistent_workers=True):
    
    import os
    import torch.distributed as dist
    
    # 智能检测训练模式
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    nnodes = int(os.environ.get('NNODES', os.environ.get('NUM_NODES', '1')))
    
    print(f"WebDataset setup: world_size={world_size}, nnodes={nnodes}")
    
    # 根据实际情况设置环境变量
    if nnodes == 1:
        # 单节点多进程
        print('单节点!!!!!')
        os.environ['WDS_NODESPLITTER'] = 'single'
        os.environ['NODE_RANK'] = '0'
    else:
        # 多节点训练
        node_rank = int(os.environ.get('NODE_RANK', '0'))
        os.environ['NODE_RANK'] = str(node_rank)
    
    dataset = wds.WebDataset(urls=urls, resampled=True, cache_size=cache_size, cache_dir=cache_dir,nodesplitter = wds.shardlists.split_by_node)

    # 尝试使用节点分割（如果可用）
    try:
        if nnodes > 1 and hasattr(dataset, 'split_by_node'):
            dataset = dataset.split_by_node()
            print("Applied split_by_node for multi-node training")
    except Exception as e:
        print(f"Warning: Could not apply split_by_node: {e}")
    
    # Worker分割（用于多进程数据加载）
    try:
        if hasattr(dataset, 'split_by_worker') and num_workers > 0:
            dataset = dataset.split_by_worker()
            print("Applied split_by_worker for multi-process data loading")
    except Exception as e:
        print(f"Warning: Could not apply split_by_worker: {e}")

    # 其余代码保持不变...
    for filter in metadata_filters or []:
        dataset = dataset.select(instantiate_from_config(filter))

    dataset = dataset.shuffle(size=shuffle)

    if isinstance(decode, str):
        dataset = dataset.decode(decode)
    else:
        dataset = dataset.decode()

    if keep_only_keys:
        dataset = dataset.map(keys_filter(keep_only_keys))

    if transformations is not None:
        transformations_dict = {k: transforms.Compose([instantiate_transforms_from_config(t) for t in transformations[k]]) for k in transformations.keys()}
        dataset = dataset.map_dict(**transformations_dict)

    dataset = dataset.batched(batch_size, partial=partial, collation_fn=default_collate)
    return wds.WebLoader(dataset, batch_size=None, shuffle=False, num_workers=num_workers, persistent_workers=persistent_workers)

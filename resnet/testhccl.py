import torch
import torch.distributed as dist
import os
import torch.multiprocessing as mp
import torch_npu
import time

# 获取 NPU 总内存
def get_total_npu_memory(device_id):
    # 获取指定设备的总内存（单位：字节）
    total_memory = torch.npu.memory_total(device_id)  # 返回字节数
    return total_memory

# 检查 NPU 内存使用情况
def check_npu_memory(device_id):
    device = torch.device(f'npu:{device_id}')
    
    # 获取总内存
    total_memory = get_total_npu_memory(device_id)
    
    # 获取已分配的内存（已用内存）
    allocated_memory = torch.npu.memory_allocated(device)
    
    # 获取保留的内存（保留内存）
    reserved_memory = torch.npu.memory_reserved(device)
    
    # 计算空余内存
    free_memory = total_memory - (allocated_memory + reserved_memory)
    
    # 输出内存信息
    print(f"NPU{device_id} - Total memory: {total_memory / (1024 ** 3):.2f} GB")
    print(f"NPU{device_id} - Allocated memory: {allocated_memory / (1024 ** 3):.2f} GB")
    print(f"NPU{device_id} - Reserved memory: {reserved_memory / (1024 ** 3):.2f} GB")
    print(f"NPU{device_id} - Free memory: {free_memory / (1024 ** 3):.2f} GB")

# 设备绑定与训练函数
def check_device(gpu):
    device_id = str(gpu + 5)  # NPU5 对应 gpu=0，NPU6 对应 gpu=1
    os.environ['ASCEND_DEVICE_ID'] = device_id
    print(f"Initializing device: NPU{device_id}")
    torch.npu.set_device(gpu)  # 绑定设备

def force_memory_allocation(device_id, tensor_size=(1024, 1024)):
    device = torch.device(f'npu:{device_id}')
    
    # 创建一个较大的张量
    tensor = torch.ones(tensor_size, device=device)
    
    # 执行计算操作以触发内存分配
    tensor = tensor * 2  # 对张量进行操作，强制内存分配

    # 输出当前设备的内存状态
    allocated_memory = torch.npu.memory_allocated(device)
    reserved_memory = torch.npu.memory_reserved(device)
    print(f"NPU{device_id} - Allocated memory: {allocated_memory / (1024 ** 3):.2f} GB")
    print(f"NPU{device_id} - Reserved memory: {reserved_memory / (1024 ** 3):.2f} GB")

def test_hccl(gpu, ngpus_per_node):
    # 设置当前进程所用设备（NPU5 和 NPU6）

    
    # 设置分布式训练的环境变量
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = '50002'
    os.environ['WORLD_SIZE'] = str(ngpus_per_node)  # 总进程数为 2
    os.environ['RANK'] = str(gpu)  # 每个进程的 rank 为 GPU 编号（0 或 1）
    check_device(gpu)  # 确保每个进程都绑定到正确的设备
    # 强制分配内存并检查内存
    force_memory_allocation(gpu + 5)  # 检查 NPU5 或 NPU6 的内存状态

    # 清理缓存并进行训练
    torch.npu.empty_cache()

    # 确保设备资源释放
    time.sleep(10)  # 等待10秒，确保设备资源释放

    # 初始化分布式进程组
    try:
        dist.init_process_group(backend='hccl', world_size=ngpus_per_node, rank=gpu)
        print(f"Rank {gpu}: HCCL initialization successful.")
    except Exception as e:
        print(f"Rank {gpu}: HCCL initialization failed: {e}")
        return

    # 测试通信：每个 rank 生成一个 tensor 并执行 all_reduce
    rank = dist.get_rank()
    tensor = torch.tensor([float(rank)], device='npu')
    print(f"Rank {rank}: Before all_reduce")

    # 执行 all_reduce 操作，所有 rank 的 tensor 会相加
    dist.all_reduce(tensor)

    print(f"Rank {rank}: After all_reduce, result = {tensor.item()}")  # 打印每个 rank 的计算结果

def main():
    # 设备数量：使用 NPU5 和 NPU6，总共 2 个进程
    ngpus_per_node = 2

    # 使用 torch.multiprocessing.spawn 启动多个进程
    mp.spawn(test_hccl, nprocs=ngpus_per_node, args=(ngpus_per_node,))

if __name__ == "__main__":
    main()




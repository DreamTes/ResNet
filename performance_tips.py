# 性能优化技巧和分析方法

import torch
import time
import psutil
import GPUtil

def analyze_performance():
    """分析训练性能的工具函数"""
    
    # 1. 检查GPU使用率
    gpus = GPUtil.getGPUs()
    if gpus:
        gpu = gpus[0]
        print(f"GPU利用率: {gpu.load*100:.1f}%")
        print(f"显存使用: {gpu.memoryUsed}MB / {gpu.memoryTotal}MB")
    
    # 2. 检查CPU和内存
    cpu_percent = psutil.cpu_percent()
    memory = psutil.virtual_memory()
    print(f"CPU使用率: {cpu_percent}%")
    print(f"内存使用率: {memory.percent}%")

def benchmark_dataloader(dataloader, num_batches=10):
    """测试数据加载速度"""
    start_time = time.time()
    
    for i, (data, target) in enumerate(dataloader):
        if i >= num_batches:
            break
        # 模拟将数据移到GPU
        if torch.cuda.is_available():
            data = data.cuda()
            target = target.cuda()
    
    total_time = time.time() - start_time
    avg_time = total_time / num_batches
    print(f"平均每batch加载时间: {avg_time:.3f}秒")
    print(f"预估每epoch时间: {avg_time * len(dataloader) / 60:.1f}分钟")

# 性能优化配置
PERFORMANCE_CONFIG = {
    # DataLoader优化
    'num_workers': 4,  # 根据CPU核心数调整
    'pin_memory': True,  # GPU训练时启用
    'persistent_workers': True,  # PyTorch 1.7+
    
    # 训练优化
    'batch_size': 64,  # 根据显存调整
    'mixed_precision': True,  # 使用自动混合精度
    
    # 数据预处理优化
    'prefetch_factor': 2,  # 预取批次数
}

def get_optimal_batch_size(model, input_shape=(3, 224, 224)):
    """找到最优batch size"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    batch_size = 1
    while True:
        try:
            # 创建测试数据
            test_input = torch.randn(batch_size, *input_shape).to(device)
            
            # 前向传播测试
            _ = model(test_input)
            
            # 清理缓存
            del test_input
            torch.cuda.empty_cache()
            
            print(f"Batch size {batch_size}: OK")
            batch_size *= 2
            
        except RuntimeError as e:
            if "out of memory" in str(e):
                optimal_batch_size = batch_size // 2
                print(f"最优batch size: {optimal_batch_size}")
                return optimal_batch_size
            else:
                raise e

# 常见性能问题和解决方案
COMMON_ISSUES = {
    "数据加载慢": [
        "增加num_workers",
        "启用pin_memory",
        "使用SSD存储数据",
        "预处理数据并缓存"
    ],
    
    "GPU利用率低": [
        "增加batch_size",
        "检查数据传输瓶颈",
        "使用混合精度训练",
        "优化模型架构"
    ],
    
    "内存不足": [
        "减少batch_size",
        "使用梯度累积",
        "启用gradient_checkpointing",
        "减少num_workers"
    ]
}

if __name__ == "__main__":
    print("=== 性能分析工具 ===")
    analyze_performance()

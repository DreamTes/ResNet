#!/usr/bin/env python3
"""
自动寻找最优batch size的工具
"""

import torch
import torch.nn as nn
from model import ResNet18
import time
import gc

def test_batch_size(model, batch_size, input_shape=(3, 224, 224), test_iterations=5):
    """
    测试指定batch size的性能和显存使用
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.train()
    
    # 创建优化器和损失函数
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    try:
        print(f"\n🧪 测试 batch_size = {batch_size}")
        
        # 清理显存
        torch.cuda.empty_cache()
        gc.collect()
        
        # 记录初始显存
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            initial_memory = torch.cuda.memory_allocated() / 1024**3  # GB
        
        total_time = 0
        
        for i in range(test_iterations):
            # 创建随机数据
            data = torch.randn(batch_size, *input_shape).to(device)
            target = torch.randint(0, 53, (batch_size,)).to(device)  # 53个类别
            
            start_time = time.time()
            
            # 前向传播
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            
            # 反向传播
            loss.backward()
            optimizer.step()
            
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            total_time += time.time() - start_time
            
            # 清理
            del data, target, output, loss
        
        # 记录峰值显存
        if torch.cuda.is_available():
            peak_memory = torch.cuda.max_memory_allocated() / 1024**3  # GB
            torch.cuda.reset_peak_memory_stats()
        else:
            peak_memory = 0
        
        avg_time = total_time / test_iterations
        
        print(f"✅ 成功!")
        print(f"   平均训练时间: {avg_time:.3f}秒/batch")
        print(f"   显存使用: {peak_memory:.2f}GB")
        
        # 计算吞吐量
        throughput = batch_size / avg_time
        print(f"   吞吐量: {throughput:.1f} 样本/秒")
        
        return True, avg_time, peak_memory, throughput
        
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print(f"❌ 显存不足!")
            return False, None, None, None
        else:
            print(f"❌ 其他错误: {e}")
            return False, None, None, None
    
    finally:
        # 清理显存
        torch.cuda.empty_cache()
        gc.collect()

def find_optimal_batch_size():
    """
    自动寻找最优的batch size
    """
    print("🔍 开始寻找最优batch size...")
    print("📊 GPU信息:")
    
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name()
        total_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"   设备: {gpu_name}")
        print(f"   总显存: {total_memory:.1f}GB")
    else:
        print("   使用CPU训练")
        return 32  # CPU默认较小batch size
    
    # 创建模型
    model = ResNet18(num_classes=53)
    
    # 测试不同的batch size
    batch_sizes = [32, 64, 128, 256, 512, 768, 1024]
    results = []
    
    max_working_batch_size = 32
    best_throughput = 0
    best_batch_size = 32
    
    for batch_size in batch_sizes:
        success, avg_time, memory, throughput = test_batch_size(model, batch_size)
        
        if success:
            max_working_batch_size = batch_size
            results.append({
                'batch_size': batch_size,
                'time': avg_time,
                'memory': memory,
                'throughput': throughput
            })
            
            # 记录最佳吞吐量
            if throughput > best_throughput:
                best_throughput = throughput
                best_batch_size = batch_size
        else:
            print(f"   达到显存限制，最大可用batch_size: {max_working_batch_size}")
            break
    
    # 输出结果
    print("\n📈 测试结果汇总:")
    print("-" * 70)
    print(f"{'Batch Size':<10} {'时间(秒)':<10} {'显存(GB)':<10} {'吞吐量(样本/秒)':<15}")
    print("-" * 70)
    
    for result in results:
        print(f"{result['batch_size']:<10} {result['time']:<10.3f} {result['memory']:<10.2f} {result['throughput']:<15.1f}")
    
    print("-" * 70)
    print(f"🎯 推荐配置:")
    print(f"   最大可用batch_size: {max_working_batch_size}")
    print(f"   最佳吞吐量batch_size: {best_batch_size} (吞吐量: {best_throughput:.1f} 样本/秒)")
    
    # 给出建议
    if max_working_batch_size >= 512:
        recommended = 512
        print(f"   建议使用: {recommended} (平衡性能和稳定性)")
    elif max_working_batch_size >= 256:
        recommended = 256
        print(f"   建议使用: {recommended} (良好的性能)")
    else:
        recommended = max_working_batch_size
        print(f"   建议使用: {recommended} (显存限制)")
    
    return recommended

if __name__ == "__main__":
    optimal_batch_size = find_optimal_batch_size()
    
    print(f"\n🔧 如何应用结果:")
    print(f"在 dataset_Poker.py 中将 batch_size 改为 {optimal_batch_size}")
    print("\n⚡ 预期效果:")
    
    # 估算训练时间
    total_samples = 7000  # 约7000张训练图片
    batches_per_epoch = total_samples // optimal_batch_size
    print(f"   每epoch batch数: {batches_per_epoch}")
    print(f"   如果每batch 2秒，每epoch约: {batches_per_epoch * 2 / 60:.1f}分钟")


"""
简化版数据集统计工具

快速计算数据集的均值和标准差，用于 transforms.Normalize()

使用示例:
    from utils.calculate_dataset_stats import calculate_stats

    # 基础用法
    stats = calculate_stats('./data/training_set')
    print(f"mean={stats['mean']}, std={stats['std']}")

    # 保存结果
    calculate_stats('./data/training_set', save_path='my_stats.txt')
"""

import os
from pathlib import Path
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from PIL import Image


class SimpleDataset(Dataset):
    """简单的单文件夹数据集"""

    def __init__(self, root_dir, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform

        # 支持的图片格式
        extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp'}

        # 扫描所有图片
        self.image_paths = []
        for ext in extensions:
            self.image_paths.extend(self.root_dir.glob(f"**/*{ext}"))

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, 0


def calculate_stats(data_path,
                   dataset_type='auto',
                   image_size=224,
                   channels=3,
                   batch_size=64,
                   save_path=None,
                   verbose=True):
    """
    计算数据集统计信息

    Args:
        data_path: 数据集路径
        dataset_type: 数据集类型 ('auto', 'imagefolder', 'single_dir')
        image_size: 目标图像尺寸
        channels: 图像通道数 (1=灰度, 3=RGB)
        batch_size: 批处理大小
        save_path: 保存txt文件路径
        verbose: 是否显示进度

    Returns:
        dict: {'mean': [R,G,B], 'std': [R,G,B], 'total_samples': int}
    """

    if verbose:
        print(f"🔍 分析数据集: {data_path}")

    # 自动检测数据集类型
    if dataset_type == 'auto':
        data_dir = Path(data_path)
        subdirs = [d for d in data_dir.iterdir() if d.is_dir()]
        if len(subdirs) > 0:
            dataset_type = 'imagefolder'
        else:
            dataset_type = 'single_dir'
        if verbose:
            print(f"📊 自动检测类型: {dataset_type}")

    # 图像尺寸处理
    if isinstance(image_size, int):
        image_size = (image_size, image_size)

    # 创建变换（不包含标准化）
    transform = transforms.Compose([
        transforms.Resize(max(image_size) + 32),
        transforms.CenterCrop(image_size),
        transforms.ToTensor()
    ])

    # 加载数据集
    if dataset_type == 'imagefolder':
        dataset = datasets.ImageFolder(root=data_path, transform=transform)
        if verbose and hasattr(dataset, 'classes'):
            print(f"🏷️  类别: {dataset.classes}")
    else:
        dataset = SimpleDataset(data_path, transform=transform)

    if verbose:
        print(f"📁 图片数量: {len(dataset)}")

    # 创建数据加载器
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    # 计算统计信息
    mean = torch.zeros(channels)
    var = torch.zeros(channels)
    total_samples = 0
    total_pixels = 0

    # 第一步：计算均值
    if verbose:
        print("📈 计算均值...")

    for images, _ in tqdm(dataloader, desc="均值", disable=not verbose):
        batch_samples = images.size(0)
        images = images.view(batch_samples, channels, -1)
        mean += images.mean(2).sum(0)
        total_samples += batch_samples
        total_pixels += images.size(2) * batch_samples

    mean = mean / total_samples

    # 第二步：计算标准差
    if verbose:
        print("📉 计算标准差...")

    for images, _ in tqdm(dataloader, desc="标准差", disable=not verbose):
        batch_samples = images.size(0)
        images = images.view(batch_samples, channels, -1)
        var += ((images - mean.unsqueeze(1))**2).sum([0, 2])

    std = torch.sqrt(var / total_pixels)

    # 组织结果
    stats = {
        'mean': mean.tolist(),
        'std': std.tolist(),
        'total_samples': total_samples,
        'image_size': list(image_size),
        'channels': channels
    }

    if verbose:
        print("✅ 计算完成!")
        print(f"📊 均值: {[f'{x:.4f}' for x in stats['mean']]}")
        print(f"📊 标准差: {[f'{x:.4f}' for x in stats['std']]}")

    # 保存结果
    if save_path:
        save_results(stats, save_path, data_path)
        if verbose:
            print(f"💾 结果已保存: {save_path}")

    return stats


def save_results(stats, save_path, data_path):
    """保存结果到txt文件"""
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write("数据集统计信息\n")
        f.write("=" * 40 + "\n")
        f.write(f"数据集路径: {data_path}\n")
        f.write(f"图像尺寸: {stats['image_size']}\n")
        f.write(f"样本数量: {stats['total_samples']}\n")
        f.write(f"图像通道: {stats['channels']}\n")
        f.write("\n统计结果:\n")
        f.write(f"均值: {stats['mean']}\n")
        f.write(f"标准差: {stats['std']}\n")
        f.write("\nPyTorch代码:\n")
        f.write("transforms.Normalize(\n")
        f.write(f"    mean={stats['mean']},\n")
        f.write(f"    std={stats['std']}\n")
        f.write(")\n")


# 为了向后兼容，保留旧的函数名
def calculate_dataset_stats(*args, **kwargs):
    """向后兼容的函数名"""
    return calculate_stats(*args, **kwargs)


if __name__ == "__main__":
    # 简单的命令行使用
    import sys

    if len(sys.argv) < 2:
        print("📖 使用方法:")
        print("python calculate_dataset_stats.py <数据集路径>")
        print("\n示例:")
        print("python calculate_dataset_stats.py ./data/training_set")
        sys.exit(1)

    data_path = sys.argv[1]
    save_path = f"dataset_stats.txt"

    print("🚀 数据集统计工具")
    print("=" * 30)

    try:
        stats = calculate_stats(data_path, save_path=save_path)
        print(f"\n🎉 使用方法:")
        print(f"transforms.Normalize(mean={stats['mean']}, std={stats['std']})")
    except Exception as e:
        print(f"❌ 错误: {e}")
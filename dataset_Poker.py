from torchvision import transforms
import torch.utils.data as data
from torchvision.datasets import ImageFolder

def get_dataset_poker(train_dir='./data/Poker/train', val_dir='./data/Poker/valid'):
    # 训练时的数据预处理（带数据增强）
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),  # 稍大一点再裁剪
        transforms.RandomCrop((224, 224)),  # 随机裁剪增强
        transforms.RandomHorizontalFlip(p=0.5),  # 随机水平翻转
        transforms.ToTensor(),
        transforms.Normalize((0.76496422290802, 0.7091764211654663, 0.681950569152832),
                             (0.3046678900718689, 0.3379688858985901, 0.3440209627151489))
    ])
    
    # 验证时的数据预处理（不要数据增强）
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.76496422290802, 0.7091764211654663, 0.681950569152832),
                             (0.3046678900718689, 0.3379688858985901, 0.3440209627151489))
    ])
    train_data = ImageFolder(root=train_dir, transform=train_transform)
    val_data = ImageFolder(root=val_dir, transform=val_transform)

    train_loader = data.DataLoader(dataset=train_data, batch_size=256, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = data.DataLoader(dataset=val_data, batch_size=256, shuffle=False, num_workers=2, pin_memory=True)

    return train_loader, val_loader


def get_test_dataset_Poker(root_dir='./data/Poker/test'):
    # 定义数据预处理
    transform = transforms.Compose([
        transforms.Resize((224, 224)),  # 强制缩放到224x224
        transforms.ToTensor(),  # 将图片转换为PyTorch张量
        transforms.Normalize((0.76496422290802, 0.7091764211654663, 0.681950569152832),
                             (0.3046678900718689, 0.3379688858985901, 0.3440209627151489))  # 标准化
    ])

    test_dataset = ImageFolder(root=root_dir, transform=transform)

    test_loader = data.DataLoader(dataset=test_dataset, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)

    return test_loader
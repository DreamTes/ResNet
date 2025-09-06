from utils.calculate_dataset_stats import calculate_stats


def main():
    # 只计算训练集
    stats = calculate_stats(
        '../data/Poker/train',
        image_size=224,
        save_path='normalize_params.txt'
    )

    print("\n🎉 在 dataset.py 中使用:")
    print("transforms.Normalize(")
    print(f"    mean={stats['mean']},")
    print(f"    std={stats['std']}")
    print(")")


if __name__ == "__main__":
    main()
import os
import yaml
import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from dataset import load_dataloader
from models.mmtgnn import MMTGNN


def evaluate_on_val_set(cfg):
    """
    使用验证集评估训练好的模型
    """

    # 设置 GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg["gpu"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] 使用设备: {device}")

    # 加载验证集 (注意：这里提取的是 val_loader)
    print(f"\n[INFO] 正在加载 {cfg['dataset']} 验证集...")
    _, val_loader, _ = load_dataloader(
        cfg["dataset"],
        batch_size=cfg["batch_size"],
        num_workers=cfg.get("num_workers", 0),
        train_ratio=cfg.get("train_ratio", 0.8),
        val_ratio=cfg.get("val_ratio", 0.1),
        test_ratio=cfg.get("test_ratio", 0.1),
        patch_size=tuple(cfg["patch_size"]),
        window_size=cfg["window_size"],
        rebuild_cache=False  # 使用已有缓存
    )

    # 初始化模型 (已修复 num_attention_heads 参数映射问题)
    print("[INFO] 正在初始化模型...")
    model_cfg = cfg["model"]
    model = MMTGNN(
        num_features=model_cfg["num_features"],
        num_classes=model_cfg["num_classes"],
        back_method=model_cfg["back_method"],
        hidden_dim=model_cfg["hidden_dim"],
        num_frame_layers=model_cfg.get("num_frame_layers", 3),
        num_diff_layers=model_cfg.get("num_diff_layers", 1),
        num_frames=model_cfg["num_frames"],
        num_patches=model_cfg["num_patches"],
        similarity_threshold=model_cfg.get("similarity_threshold", 0.8),
        dropout_rate=model_cfg.get("dropout_rate", 0.1),
        num_attention_heads=model_cfg.get("multi_head", -1),  # 关键修复
        temporal_window=model_cfg["temporal_window"]
    ).to(device)

    # 加载训练好的权重
    checkpoint_path = cfg["checkpoint_path"]
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"找不到模型文件: {checkpoint_path}")

    print(f"[INFO] 正在加载模型权重: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        model.load_state_dict(checkpoint["state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.eval()
    print("[INFO] 模型加载完成，开始在验证集上评估...\n")

    # 开始评估
    criterion = torch.nn.CrossEntropyLoss()
    all_preds = []
    all_labels = []
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for batch_idx, (data, target) in enumerate(val_loader):
            data = data.to(device)
            target = target.to(device)

            # 前向传播
            output = model(data)
            loss = criterion(output, target)

            # 统计
            total_loss += loss.item() * data.size(0)
            total_samples += data.size(0)

            # 预测
            pred = output.argmax(dim=1)
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(target.cpu().numpy())

            # 进度显示
            if (batch_idx + 1) % 20 == 0:
                print(f"  已处理 {batch_idx + 1}/{len(val_loader)} batches")

    # 计算指标
    avg_loss = total_loss / total_samples
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # 【DEBUG】确认标签分布
    print(f"\n[DEBUG] label=1 的样本数: {(all_labels == 1).sum()}, label=0 的样本数: {(all_labels == 0).sum()}")
    print(f"[DEBUG] 前 10 个真实标签: {all_labels[:10].tolist()}")
    print(f"[DEBUG] 前 10 个预测标签: {all_preds[:10].tolist()}\n")

    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='binary', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='binary', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='binary', zero_division=0)
    cm = confusion_matrix(all_labels, all_preds)

    # 打印结果（【已修正】real=1, fake=0）
    print("=" * 70)
    print("验证集 (Validation Set) 评估结果")
    print("=" * 70)
    print(f"验证样本数: {total_samples}")
    print(f"平均 Loss:  {avg_loss:.4f}")
    print(f"准确率 (Accuracy):  {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"精确率 (Precision, Real=1): {precision:.4f} ({precision * 100:.2f}%)")
    print(f"召回率 (Recall, Real=1):    {recall:.4f} ({recall * 100:.2f}%)")
    print(f"F1 分数 (Real=1):           {f1:.4f} ({f1 * 100:.2f}%)")
    print("\n混淆矩阵:")
    print(f"              预测 Fake(0)  预测 Real(1)")
    print(f"实际 Fake(0)  {cm[0][0]:>10}  {cm[0][1]:>10}")
    print(f"实际 Real(1)  {cm[1][0]:>10}  {cm[1][1]:>10}")
    print("\n详细分类报告:")
    print(classification_report(
        all_labels,
        all_preds,
        target_names=['Fake (0)', 'Real (1)'],
        zero_division=0
    ))
    print("=" * 70)

    # 保存结果到文件
    result_file = os.path.join(
        os.path.dirname(checkpoint_path),
        "val_results.txt"
    )
    with open(result_file, 'w', encoding='utf-8') as f:
        f.write(f"验证集 (Validation Set) 评估结果\n")
        f.write(f"模型: {checkpoint_path}\n")
        f.write(f"验证样本数: {total_samples}\n")
        f.write(f"平均 Loss: {avg_loss:.4f}\n")
        f.write(f"准确率: {accuracy:.4f}\n")
        f.write(f"精确率 (Real=1): {precision:.4f}\n")
        f.write(f"召回率 (Real=1): {recall:.4f}\n")
        f.write(f"F1 分数 (Real=1): {f1:.4f}\n\n")
        f.write(f"混淆矩阵:\n{cm}\n\n")
        f.write(f"分类报告:\n{classification_report(all_labels, all_preds, target_names=['Fake (0)', 'Real (1)'], zero_division=0)}")

    print(f"\n[INFO] 验证集测试结果已保存到: {result_file}")

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'loss': avg_loss,
        'confusion_matrix': cm
    }


if __name__ == '__main__':
    # 加载配置
    config_path = "./configs/config.yaml"

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"找不到配置文件: {config_path}")

    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    # 设置模型权重路径 (与 train.py 保持一致)
    cfg["checkpoint_path"] = f"checkpoints/sample/FS/MMTGNN_best.pth"

    # 运行评估
    results = evaluate_on_val_set(cfg)

    print("\n[INFO] 验证集评估完成！")
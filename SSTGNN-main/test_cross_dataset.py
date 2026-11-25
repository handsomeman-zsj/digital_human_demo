"""
跨数据集测试脚本：
用训练好的模型（在数据集 A 上训练），测试新数据集 B 的泛化能力。
【已修正】：标签显示逻辑已对齐 dataset.py (Fake=0, Real=1)
"""

import os
import yaml
import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from dataset import load_dataloader
from models.mmtgnn import MMTGNN


def test_on_new_dataset(cfg, new_dataset_name, checkpoint_path=None, save_result=True):
    """
    用训练好的模型测试新数据集

    参数:
        cfg: config.yaml 的配置字典（包含训练时的模型参数）
        new_dataset_name: 新数据集的名字（必须在 dataloader.py 中已配置）
        checkpoint_path: 模型权重路径，如果为 None 则自动从 config 推导
        save_result: 是否保存结果到文件
    """

    # 设置 GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg["gpu"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] 使用设备: {device}")

    # 加载新数据集（全部作为测试集，不划分 train/val）
    print(f"\n[INFO] 加载新数据集: {new_dataset_name}")
    _, _, test_loader = load_dataloader(
        new_dataset_name,
        batch_size=cfg["batch_size"],
        num_workers=0,  # Windows 下建议 0
        train_ratio=0.0,      # 不分训练集
        val_ratio=0.0,        # 不分验证集
        test_ratio=1.0,       # 全部作为测试集
        patch_size=tuple(cfg["patch_size"]),
        window_size=cfg["window_size"],
        rebuild_cache=False   # 使用已有缓存，首次运行会自动构建
    )

    # 初始化模型（参数必须和训练时完全一致）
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
        num_attention_heads=model_cfg.get("multi_head", -1),
        temporal_window=model_cfg["temporal_window"]
    ).to(device)

    # 加载训练好的权重
    if checkpoint_path is None:
        checkpoint_path = f"checkpoints/sample/FS/MMTGNN_best.pth"

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"找不到训练好的模型: {checkpoint_path}\n"
            f"请确认模型路径是否正确。"
        )

    print(f"[INFO] 加载训练好的模型权重: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        model.load_state_dict(checkpoint["state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.eval()
    print("[INFO] 模型加载完成，开始在新数据集上评估...\n")

    # 开始评估
    criterion = torch.nn.CrossEntropyLoss()
    all_preds = []
    all_labels = []
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for batch_idx, (data, target) in enumerate(test_loader):
            data = data.to(device)
            target = target.to(device)

            output = model(data)
            loss = criterion(output, target)

            total_loss += loss.item() * data.size(0)
            total_samples += data.size(0)

            pred = output.argmax(dim=1)
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(target.cpu().numpy())

            if (batch_idx + 1) % 20 == 0:
                print(f"  已处理 {batch_idx + 1}/{len(test_loader)} batches")

    # 计算指标
    avg_loss = total_loss / total_samples
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    accuracy = accuracy_score(all_labels, all_preds)
    # 注意：由于测试集可能只有单类（如全为0），average='binary' 可能会报警告，zero_division=0 会处理它
    precision = precision_score(all_labels, all_preds, average='binary', pos_label=0, zero_division=0)
    recall = recall_score(all_labels, all_preds, average='binary', pos_label=0, zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='binary', pos_label=0, zero_division=0)
    cm = confusion_matrix(all_labels, all_preds, labels=[0, 1])

    # ================= 核心修改区：对齐 dataset.py 的真实逻辑 (Fake=0, Real=1) =================
    print("=" * 70)
    print(f"跨数据集测试结果: {cfg['dataset']} -> {new_dataset_name}")
    print("=" * 70)
    print(f"测试样本数: {total_samples}")
    print(f"平均 Loss:  {avg_loss:.4f}")
    print(f"准确率 (Accuracy):  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"精确率 (Precision): {precision:.4f} ({precision*100:.2f}%)  <-- 针对 Fake(0)")
    print(f"召回率 (Recall):    {recall:.4f} ({recall*100:.2f}%)  <-- 针对 Fake(0)")
    print(f"F1 分数:            {f1:.4f} ({f1*100:.2f}%)  <-- 针对 Fake(0)")

    print("\n混淆矩阵:")
    print(f"              预测 Fake(0)  预测 Real(1)")
    print(f"实际 Fake(0)  {cm[0][0]:>10}  {cm[0][1]:>10}")
    print(f"实际 Real(1)  {cm[1][0]:>10}  {cm[1][1]:>10}")

    print("\n详细分类报告:")
    print(classification_report(
        all_labels, all_preds,
        labels=[0, 1],
        target_names=['Fake (0)', 'Real (1)'],  # 顺序必须严格对应 0 和 1
        zero_division=0
    ))
    print("=" * 70)

    # 保存结果 (同步修正文字)
    if save_result:
        result_dir = f"checkpoints/sample/{cfg['dataset']}"
        os.makedirs(result_dir, exist_ok=True)
        result_file = os.path.join(result_dir, f"cross_test_{new_dataset_name}.txt")

        with open(result_file, 'w', encoding='utf-8') as f:
            f.write(f"跨数据集测试结果: {cfg['dataset']} -> {new_dataset_name}\n")
            f.write(f"模型: {checkpoint_path}\n")
            f.write(f"测试样本数: {total_samples}\n")
            f.write(f"平均 Loss: {avg_loss:.4f}\n")
            f.write(f"准确率: {accuracy:.4f}\n")
            f.write(f"精确率 (针对Fake): {precision:.4f}\n")
            f.write(f"召回率 (针对Fake): {recall:.4f}\n")
            f.write(f"F1 分数 (针对Fake): {f1:.4f}\n\n")
            f.write(f"混淆矩阵:\n{cm}\n\n")
            f.write(f"分类报告:\n{classification_report(all_labels, all_preds, labels=[0, 1], target_names=['Fake (0)', 'Real (1)'], zero_division=0)}")

        print(f"\n[INFO] 结果已保存到: {result_file}")

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'loss': avg_loss,
        'confusion_matrix': cm
    }


if __name__ == '__main__':
    # ====== 配置区：修改这里 ======
    CONFIG_PATH = "./configs/config.yaml"
    NEW_DATASET_NAME = "dydata"

    # 模型权重路径
    CHECKPOINT_PATH = "checkpoints/sample/FS/MMTGNN_best.pth"
    # ===============================

    if not os.path.exists(CONFIG_PATH):
        raise FileNotFoundError(f"找不到配置文件: {CONFIG_PATH}")

    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    print(f"[INFO] 训练数据集: {cfg['dataset']}")
    print(f"[INFO] 新测试数据集: {NEW_DATASET_NAME}")
    print(f"[INFO] 模型权重: {CHECKPOINT_PATH}")

    results = test_on_new_dataset(cfg, NEW_DATASET_NAME, checkpoint_path=CHECKPOINT_PATH)

    print("\n[INFO] 跨数据集测试完成！")

















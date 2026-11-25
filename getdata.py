#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
自动下载 OpenCV 人脸检测模型文件
"""

import os
import urllib.request
from pathlib import Path


def download_file(url, save_path):
    """下载文件并显示进度"""
    print(f"[INFO] 正在下载: {url}")
    print(f"[INFO] 保存到: {save_path}")

    try:
        # 下载文件
        urllib.request.urlretrieve(url, save_path)
        print(f"[成功] 下载完成: {save_path}")
        return True
    except Exception as e:
        print(f"[错误] 下载失败: {e}")
        return False


def main():
    # 创建 models 目录
    models_dir = Path(r"E:\digital_human_demo\SSTGNN-main\checkpoints\sample\FS")
    models_dir.mkdir(exist_ok=True)

    # 模型文件列表
    files = [
        {
            "url": "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt",
            "filename": "deploy.prototxt"
        },
        {
            "url": "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel",
            "filename": "res10_300x300_ssd_iter_140000.caffemodel"
        }
    ]

    print("=" * 70)
    print("OpenCV 人脸检测模型下载工具")
    print("=" * 70)
    print()

    success_count = 0

    for file_info in files:
        url = file_info["url"]
        filename = file_info["filename"]
        save_path = models_dir / filename

        # 如果文件已存在，跳过
        if save_path.exists():
            print(f"[跳过] 文件已存在: {save_path}")
            success_count += 1
            continue

        # 下载文件
        if download_file(url, save_path):
            success_count += 1

        print()

    print("=" * 70)
    if success_count == len(files):
        print("[完成] 所有模型文件下载成功！")
        print(f"[位置] {models_dir.absolute()}")
    else:
        print(f"[警告] {len(files) - success_count} 个文件下载失败")
        print("[建议] 请手动下载或使用备用链接")
    print("=" * 70)


if __name__ == "__main__":
    main()
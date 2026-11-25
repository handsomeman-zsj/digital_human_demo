import os
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm


# ============================================================
# 配置区
# ============================================================
# 缓存目录：请确保这个盘剩余空间 > 10GB
CACHE_ROOT = Path(r"E:\digital_human_demo\SSTGNN-main\patch_cache")

# 支持的图片后缀
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}

# 帧缩放目标尺寸（作者固定 224，对应 config 的 num_patches=49，千万别改！）
FRAME_SIZE = (512,512)

# 每个视频最多取多少个 clip（和原作者一致）
MAX_WINDOWS = 5


# ============================================================
# 数据集路径配置
# ============================================================
def get_dataset_dirs(dataset):
    if dataset == "DF":
        real_dirs = ["data/FaceForensics++/original_sequences/actors/c23",
                     "data/FaceForensics++/original_sequences/youtube/c23"]
        fake_dirs = ["data/FaceForensics++/manipulated_sequences/Deepfakes/c23"]
    elif dataset == "F2F":
        real_dirs = ["data/FaceForensics++/original_sequences/actors/c23",
                     "data/FaceForensics++/original_sequences/youtube/c23"]
        fake_dirs = ["data/FaceForensics++/manipulated_sequences/Face2Face/c23"]
    elif dataset == "FS":
        real_dirs = ["data/FaceForensics++/original_sequences/actors/c23",
                     "data/FaceForensics++/original_sequences/youtube/c23"]
        fake_dirs = ["data/FaceForensics++/manipulated_sequences/FaceSwap/c23"]
    elif dataset == "dydata":
        real_dirs = [r"E:\digital_human_demo\SSTGNN-main\data\dydata\real"]
        fake_dirs = [r"E:\digital_human_demo\SSTGNN-main\data\dydata\fake"]

    # 你自己的数据集（MyData 和 cropped 都指向这里，按需修改）
    elif dataset in ("MyData", "cropped"):
        real_dirs = [r"E:\digital_human_demo\SSTGNN-main\data\MyData\real"]
        fake_dirs = [r"E:\digital_human_demo\SSTGNN-main\data\MyData\fake"]

    else:
        raise ValueError(
            f"未知 dataset: {dataset}，支持: DF / F2F / FS / NT / MyData / cropped"
        )

    return real_dirs, fake_dirs


# ============================================================
# 目录 / 文件工具
# ============================================================
def has_images(dir_path):
    if not os.path.isdir(dir_path):
        return False
    for f in os.listdir(dir_path):
        if os.path.splitext(f)[1].lower() in IMAGE_EXTS:
            return True
    return False


def count_images(dir_path):
    if not os.path.isdir(dir_path):
        return 0
    return sum(
        1 for f in os.listdir(dir_path)
        if os.path.splitext(f)[1].lower() in IMAGE_EXTS
    )


def resolve_frames_dir(video_dir):
    """
    兼容三种结构：
      A. video_dir/000000.jpg
      B. video_dir/frames/000000.jpg        ← 你现在的结构
      C. video_dir/<任意子目录>/000000.jpg
    """
    if has_images(video_dir):
        return video_dir

    inner = os.path.join(video_dir, "frames")
    if has_images(inner):
        return inner

    try:
        for sub in sorted(os.listdir(video_dir)):
            p = os.path.join(video_dir, sub)
            if has_images(p):
                return p
    except Exception:
        pass

    return None


def safe_name(s):
    return re.sub(r"[^0-9A-Za-z_.-]", "_", s)


# ============================================================
# 核心修复 1：流式读取帧（解决内存爆）
# ============================================================
def read_video_frames_streaming(folder_path, window_len,
                                max_windows=MAX_WINDOWS,
                                frame_size=FRAME_SIZE):
    """
    边读边停：最多只读取 (max_windows-1)*window_len + 8 帧。
    无论视频有多长，内存占用恒定，不会爆。

    行为与原版 read_video_frames 一致：
      - 帧缩放至 frame_size
      - 窗口大小固定 8 帧
      - 步长为 window_len
      - 最多返回 max_windows 个窗口
    """
    frame_names = sorted(
        f for f in os.listdir(folder_path)
        if os.path.splitext(f)[1].lower() in IMAGE_EXTS
    )
    if not frame_names:
        return []

    # 取满 max_windows 个窗口所需的最多帧数
    need = (max_windows - 1) * window_len + 8

    all_frames = []
    for name in frame_names:
        if len(all_frames) >= need:
            break
        img = cv2.imread(os.path.join(folder_path, name))
        if img is None:
            continue
        resized = cv2.resize(img, frame_size)
        all_frames.append(resized)

    if len(all_frames) < 8:
        return []

    windows = []
    for i in range(0, len(all_frames) - 8 + 1, window_len):
        windows.append(np.array(all_frames[i:i + 8], dtype=np.float32))
        if len(windows) >= max_windows:
            break

    return windows


# ============================================================
# 核心修复 2：快速切块（预分配，替代循环 torch.cat）
# ============================================================
def video2patches_fast(V, h, w):
    """
    V: (T, H, W, C) float32 numpy，例如 (8, 224, 224, 3)
    返回: (T, N, C, h, w) float32 tensor，例如 (8, 49, 3, 32, 32)

    前提：H、W 能被 h、w 整除（作者 224/32=7，满足）。
    """
    T, H, W, C = V.shape
    nH = (H - 1) // h + 1
    nW = (W - 1) // w + 1
    N = nH * nW

    out = np.empty((T, N, C, h, w), dtype=V.dtype)
    idx = 0
    for i in range(nH):
        for j in range(nW):
            # (T, h, w, C) -> (T, C, h, w)
            out[:, idx] = V[:, i*h:i*h+h, j*w:j*w+w, :].transpose(0, 3, 1, 2)
            idx += 1

    return torch.from_numpy(out)


# ============================================================
# 缓存：构建 / 读取单个视频的 patch
# ============================================================
def build_video_cache(video_path, tag, cache_dir,
                      window_size, patch_size, rebuild=False):
    """
    对单个视频生成 patch 缓存（uint8 .pt），返回 [文件路径, ...]。
    已完整缓存则直接复用，不重复切图。
    """
    video_name = Path(video_path).name
    parent_name = Path(video_path).parent.name
    key = safe_name(f"{tag}__{parent_name}__{video_name}")

    cache_dir.mkdir(parents=True, exist_ok=True)

    done_flag = cache_dir / f"{key}__done"
    existing = sorted(cache_dir.glob(f"{key}__clip*.pt"))

    # 命中完整缓存，直接复用
    if (not rebuild) and done_flag.exists() and existing:
        return [str(p) for p in existing]

    frames_dir = resolve_frames_dir(video_path)
    if frames_dir is None:
        print(f"[警告] {video_path} 下找不到图片帧，跳过")
        return []

    n_img = count_images(frames_dir)
    if n_img < 8:
        print(f"[警告] {frames_dir} 只有 {n_img} 帧，<8，跳过")
        return []

    # 流式读取，内存恒定
    clips = read_video_frames_streaming(frames_dir, window_size)
    if not clips:
        print(f"[警告] {frames_dir} 没有生成有效 clip，跳过")
        return []

    # 清理可能的旧残留，保证一致性
    for old in existing:
        try:
            old.unlink()
        except Exception:
            pass

    out_files = []
    for i, clip in enumerate(clips):
        patches = video2patches_fast(clip, *patch_size)   # (8, 49, 3, 32, 32) float32
        # float32 -> uint8（无损，因为原图就是 0~255 整数），省 4 倍空间
        patches_u8 = patches.round().clamp_(0, 255).to(torch.uint8)

        fp = cache_dir / f"{key}__clip{i:02d}.pt"
        torch.save(patches_u8, fp)
        out_files.append(str(fp))

    # 写入完成标记
    done_flag.touch()
    return out_files


# ============================================================
# 扫描数据集，构建缓存索引（内存里只存路径字符串）
# ============================================================
def build_index(dataset, window_size, patch_size, rebuild=False):
    real_dirs, fake_dirs = get_dataset_dirs(dataset)
    sig_dir = CACHE_ROOT / f"{dataset}_w{window_size}_p{patch_size[0]}x{patch_size[1]}"

    video_records = []

    def scan(dirs, label_value, tag):
        for one_dir in dirs:
            frame_root = os.path.join(one_dir, "frames")

            print("=" * 70)
            print(f"[DEBUG] 正在扫描 {tag} 目录: {frame_root}")

            if not os.path.isdir(frame_root):
                print(f"[警告] 目录不存在: {frame_root}")
                continue

            sub_items = sorted(os.listdir(frame_root))
            video_dirs = [
                d for d in sub_items
                if os.path.isdir(os.path.join(frame_root, d))
            ]
            print(f"[DEBUG] 找到 {len(video_dirs)} 个视频文件夹")

            cache_dir = sig_dir / tag

            for video_name in tqdm(video_dirs, desc=f"cache/{tag}"):
                video_path = os.path.join(frame_root, video_name)

                clip_files = build_video_cache(
                    video_path, tag, cache_dir,
                    window_size, patch_size, rebuild
                )

                if not clip_files:
                    continue

                video_records.append({
                    "key": f"{tag}/{video_name}",
                    "label": label_value,
                    "clips": clip_files,
                })

    scan(real_dirs, 1, "real")
    scan(fake_dirs, 0, "fake")

    n_clips = sum(len(v["clips"]) for v in video_records)

    print("=" * 70)
    print("[DEBUG] 最终统计:")
    print(f"        视频数 (real) = {sum(1 for v in video_records if v['label'] == 1)}")
    print(f"        视频数 (fake) = {sum(1 for v in video_records if v['label'] == 0)}")
    print(f"        clip 总数     = {n_clips}")
    print(f"        缓存目录      = {sig_dir}")
    print("=" * 70)

    if len(video_records) == 0:
        raise RuntimeError(
            "没有读取到任何有效视频片段。请检查：\n"
            "1. real_dirs / fake_dirs 路径是否正确\n"
            "2. 目录下是否存在 frames 文件夹\n"
            "3. frames 下是否有视频文件夹\n"
            "4. 每个视频是否至少有 8 帧图片"
        )

    return video_records


# ============================================================
# Dataset：每次只读一个 ~1MB 的小文件
# ============================================================
class CachedClipDataset(Dataset):
    def __init__(self, items):
        # items: [(cache_file_path, label), ...]
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        patches = torch.load(path, map_location="cpu")   # uint8，极快
        return patches.float(), int(label)


# ============================================================
# 主入口
# ============================================================
def load_dataloader(dataset_name, batch_size=8, num_workers=0,
                    train_ratio=0.7, val_ratio=0.2, test_ratio=0.1,
                    patch_size=(32, 32), window_size=8,
                    rebuild_cache=False):

    print(f"{dataset_name} data preprocessing (cached + streaming mode)...")

    video_records = build_index(
        dataset_name, window_size, patch_size, rebuild=rebuild_cache
    )

    # 展开到 clip 级
    def expand(records):
        items = []
        for rec in records:
            for clip_path in rec["clips"]:
                items.append((clip_path, rec["label"]))
        return items

    def make_loader(items, shuffle):
        return DataLoader(
            CachedClipDataset(items),
            batch_size=batch_size, shuffle=shuffle,
            num_workers=num_workers,
            persistent_workers=(num_workers > 0)
        )

    # ============================================================
    # 【评估模式】train_ratio<=0 或 test_ratio>=1 时，全部数据当测试集
    # 用于跨数据集测试，不做任何划分
    # ============================================================
    if train_ratio <= 0 or test_ratio >= 1:
        all_items = expand(video_records)

        print("[DEBUG] 评估模式（不划分数据集，全部作为测试集）")
        print("[DEBUG] 视频级标签分布:", Counter(v["label"] for v in video_records))
        print("[DEBUG] clip 级样本总数:", len(all_items))
        print("[DEBUG] clip 级标签分布:", Counter(lbl for _, lbl in all_items))

        if len(all_items) == 0:
            raise RuntimeError("测试集为空。")

        loader = make_loader(all_items, shuffle=False)
        # 三个位置都返回同一个 loader，兼容任意解包方式
        return loader, loader, loader

    # ============================================================
    # 【训练模式】按视频划分，避免同一视频的 clip 泄漏
    # ============================================================
    indices = list(range(len(video_records)))
    video_labels = [v["label"] for v in video_records]

    print("[DEBUG] 视频级标签分布:", Counter(video_labels))

    stratify_1 = video_labels if len(set(video_labels)) > 1 else None

    train_idx, temp_idx, _, temp_labels = train_test_split(
        indices, video_labels,
        test_size=(1 - train_ratio),
        stratify=stratify_1,
        random_state=42
    )

    val_ratio_adjusted = val_ratio / (val_ratio + test_ratio)
    stratify_2 = temp_labels if len(set(temp_labels)) > 1 else None

    val_idx, test_idx, _, _ = train_test_split(
        temp_idx, temp_labels,
        test_size=(1 - val_ratio_adjusted),
        stratify=stratify_2,
        random_state=42
    )

    train_items = expand([video_records[i] for i in train_idx])
    val_items = expand([video_records[i] for i in val_idx])
    test_items = expand([video_records[i] for i in test_idx])

    print("[DEBUG] clip 级样本数量:")
    print("        train:", len(train_items))
    print("        val:  ", len(val_items))
    print("        test: ", len(test_items))

    if len(train_items) == 0:
        raise RuntimeError("训练集为空。")

    train_loader = make_loader(train_items, shuffle=True)
    val_loader = make_loader(val_items, shuffle=False)
    test_loader = make_loader(test_items, shuffle=False)

    return train_loader, val_loader, test_loader


if __name__ == '__main__':
    train_loader, val_loader, test_loader = load_dataloader(
        "MyData",
        batch_size=16,
        num_workers=0,           # Windows 上先设 0，跑通后可尝试 2
        train_ratio=0.8, val_ratio=0.1, test_ratio=0.1,
        patch_size=(32, 32),
        window_size=8,
        rebuild_cache=False,     # 想强制重建缓存就改成 True
    )

    for videos_batch, labels_batch in train_loader:
        print("batch shape:", videos_batch.shape)   # 期望 (16, 8, 49, 3, 32, 32)
        print("label shape:", labels_batch.shape)
        break
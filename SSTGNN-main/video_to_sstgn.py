"""
视频抽帧脚本（MediaPipe 人脸识别裁剪版）：
1. 使用 MediaPipe 检测人脸（精度极高，内置模型无需下载）
2. 以人脸为中心裁剪 512×512（超出边界则移动中心点，不填充黑边）
3. 从第一帧检测到人脸的帧开始计数，之后所有帧都用这个固定的裁剪框（杜绝帧间抖动）
4. 检测到人脸之前的帧全部跳过，不保存、不计数
5. 每个视频默认只取前 100 帧（指检测到人脸后的前 100 帧）
"""
import os
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm
import mediapipe as mp

# ============================================================
# 🎯 配置区：路径已根据你的最新要求填好，直接点运行即可！
# ============================================================
VIDEO_DIR = r"E:\digital_human_demo\data\fake\data_dy\test"
OUT_DIR = r"E:\digital_human_demo\SSTGNN-main\data\dydata\fake"

SIZE = 512  # 输出图片尺寸
MAX_FRAMES = 100  # 每个视频最多抽多少帧（从检测到人脸的那帧开始算）
EXT = ".jpg"  # 输出图片格式
# ============================================================

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".flv", ".wmv"}


def get_fixed_crop_center(img, bbox, size):
    """根据人脸位置计算固定的裁剪中心点（处理边界，不填充）"""
    h, w = img.shape[:2]
    half_size = size // 2

    x, y, face_w, face_h = bbox
    face_center_x = x + face_w / 2
    face_center_y = y + face_h / 2

    center_x = int(face_center_x)
    center_y = int(face_center_y)

    # 边界处理：确保裁剪框不超出图像
    if center_x - half_size < 0:
        center_x = half_size
    if center_x + half_size > w:
        center_x = w - half_size
    if center_y - half_size < 0:
        center_y = half_size
    if center_y + half_size > h:
        center_y = h - half_size

    return center_x, center_y


def crop_with_fixed_center(img, center_x, center_y, size):
    """用固定中心点裁剪图像"""
    half_size = size // 2
    x1 = center_x - half_size
    y1 = center_y - half_size
    x2 = center_x + half_size
    y2 = center_y + half_size

    cropped = img[y1:y2, x1:x2]

    if cropped.shape[0] != size or cropped.shape[1] != size:
        cropped = cv2.resize(cropped, (size, size), interpolation=cv2.INTER_AREA)

    return cropped


def process_video(video_path, out_frames_dir, face_detection, size, max_frames, ext):
    """处理单个视频"""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[警告] 无法打开视频: {video_path}")
        return 0

    out_frames_dir.mkdir(parents=True, exist_ok=True)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    saved_count = 0
    skipped_count = 0  # 检测到人脸之前被跳过的帧数

    fixed_center_x = None
    fixed_center_y = None

    pbar = tqdm(total=total_frames if total_frames > 0 else None,
                desc=video_path.name, unit="frame")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        pbar.update(1)  # 按读取帧数更新进度

        # ---------- 阶段 1：尚未确定裁剪中心，逐帧找人脸 ----------
        if fixed_center_x is None:
            try:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = face_detection.process(rgb_frame)
            except Exception as e:
                print(f"  [错误] {video_path.name} 人脸检测异常: {e}，跳过该帧")
                skipped_count += 1
                continue

            if not results.detections:
                # 没检测到人脸：跳过这一帧，继续下一帧
                skipped_count += 1
                continue

            # 取面积最大的人脸作为主脸
            h_img, w_img = frame.shape[:2]
            max_area = 0
            best_bbox = None
            for detection in results.detections:
                bboxC = detection.location_data.relative_bounding_box
                x = int(bboxC.xmin * w_img)
                y = int(bboxC.ymin * h_img)
                w = int(bboxC.width * w_img)
                h = int(bboxC.height * h_img)
                area = w * h
                if area > max_area:
                    max_area = area
                    best_bbox = (x, y, w, h)

            if best_bbox is None:
                skipped_count += 1
                continue

            # 用这一帧确定固定裁剪中心，从这里开始正式计数
            fixed_center_x, fixed_center_y = get_fixed_crop_center(frame, best_bbox, size)
            print(f"  [INFO] {video_path.name}: 第 {skipped_count + 1} 帧检测到人脸，"
                  f"裁剪中心 = ({fixed_center_x}, {fixed_center_y})")

        # ---------- 阶段 2：用固定中心裁剪并保存 ----------
        cropped = crop_with_fixed_center(frame, fixed_center_x, fixed_center_y, size)

        img_path = out_frames_dir / f"{saved_count:08d}{ext}"
        cv2.imwrite(str(img_path), cropped)

        saved_count += 1
        if max_frames > 0 and saved_count >= max_frames:
            break

    cap.release()
    pbar.close()

    if skipped_count > 0:
        print(f"  [INFO] {video_path.name}: 检测到人脸前共跳过 {skipped_count} 帧")
    if saved_count == 0:
        print(f"  [警告] {video_path.name}: 全片未检测到人脸，未保存任何帧")

    return saved_count


def main():
    video_dir = Path(VIDEO_DIR).expanduser().resolve()
    out_root = Path(OUT_DIR).expanduser().resolve()
    frames_root = out_root / "frames"

    if not video_dir.is_dir():
        raise FileNotFoundError(f"❌ 视频目录不存在，请检查 CONFIG: {video_dir}")

    print("[INFO] 正在加载 MediaPipe 人脸检测模型 (内置模型，无需下载)...")
    mp_face_detection = mp.solutions.face_detection
    # model_selection=1 适合全距离人脸检测，精度更高
    face_detection = mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)
    print("[INFO] 模型加载完成！")

    videos = []
    for ext in VIDEO_EXTS:
        videos.extend(video_dir.rglob(f"*{ext}"))
    videos = sorted(set(videos))

    if not videos:
        print(f"❌ 在 {video_dir} 下没有找到任何视频文件。")
        face_detection.close()
        return

    print(f"\n[INFO] 找到 {len(videos)} 个视频，开始抽帧...")
    print(f"[INFO] 每个视频最多取 {MAX_FRAMES} 帧（从检测到人脸的那帧开始计数）")
    print("-" * 70)

    total_saved = 0
    for video_path in videos:
        video_name = video_path.stem
        out_frames_dir = frames_root / video_name

        saved = process_video(video_path, out_frames_dir, face_detection, SIZE, MAX_FRAMES, EXT)
        total_saved += saved
        print(f"  -> {video_name}: 保存 {saved} 帧")

    face_detection.close()

    print("-" * 70)
    print(f"✅ [完成] 共处理 {len(videos)} 个视频，保存 {total_saved} 帧")
    print(f"📁 [输出目录] {frames_root}")


if __name__ == "__main__":
    main()
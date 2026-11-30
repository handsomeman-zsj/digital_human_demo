
import os
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm
import mediapipe as mp


# ============================================================
# 配置区
# ============================================================

VIDEO_DIR = r"E:\digital_human_demo\data\dydata\fake"
OUT_DIR = r"E:\digital_human_demo\SSTGNN-main\data\dydata\fake"

SIZE = 512
MAX_FRAMES = 96
DETECT_INTERVAL = 8
EXT = ".jpg"

VIDEO_EXTS = {
    ".mp4", ".avi", ".mov", ".mkv",
    ".webm", ".m4v", ".flv", ".wmv"
}


# ============================================================
# 1. 根据人脸位置计算固定裁剪中心
# ============================================================

def get_fixed_crop_center(img, bbox, size):
    """
    根据人脸边界框计算裁剪中心。
    处理图像边界，不改变裁剪区域尺寸。
    """

    h, w = img.shape[:2]
    half_size = size // 2

    x, y, face_w, face_h = bbox

    face_center_x = x + face_w / 2
    face_center_y = y + face_h / 2

    center_x = int(face_center_x)
    center_y = int(face_center_y)

    # 水平方向边界处理
    if w >= size:
        center_x = max(
            half_size,
            min(center_x, w - half_size)
        )
    else:
        center_x = w // 2

    # 垂直方向边界处理
    if h >= size:
        center_y = max(
            half_size,
            min(center_y, h - half_size)
        )
    else:
        center_y = h // 2

    return center_x, center_y


# ============================================================
# 2. 根据固定中心裁剪图像
# ============================================================

def crop_with_fixed_center(img, center_x, center_y, size):
    """
    以固定中心裁剪 size × size 图像。
    如果超出图像边界，使用边缘像素填充。
    """

    h, w = img.shape[:2]
    half_size = size // 2

    x1 = center_x - half_size
    y1 = center_y - half_size

    x2 = x1 + size
    y2 = y1 + size

    # 计算需要填充的边界
    pad_left = max(0, -x1)
    pad_top = max(0, -y1)
    pad_right = max(0, x2 - w)
    pad_bottom = max(0, y2 - h)

    # 超出边界时进行填充
    if pad_left or pad_top or pad_right or pad_bottom:

        img = cv2.copyMakeBorder(
            img,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            cv2.BORDER_REPLICATE
        )

        x1 += pad_left
        x2 += pad_left

        y1 += pad_top
        y2 += pad_top

    cropped = img[y1:y2, x1:x2]

    # 确保输出尺寸正确
    if cropped.shape[:2] != (size, size):

        cropped = cv2.resize(
            cropped,
            (size, size),
            interpolation=cv2.INTER_AREA
        )

    return cropped


# ============================================================
# 3. 检测当前帧中面积最大的人脸
# ============================================================

def detect_largest_face(frame, face_detection):
    """
    使用 MediaPipe 检测人脸。
    如果检测到多张人脸，选择面积最大的一张。
    检测失败返回 None。
    """

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    results = face_detection.process(rgb_frame)

    if not results.detections:
        return None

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

    return best_bbox


# ============================================================
# 4. 视频处理核心函数
# ============================================================

def process_video(
    video_path,
    out_frames_dir,
    face_detection,
    size,
    max_frames,
    ext
):
    """
    视频人脸检测与固定中心裁剪。

    处理逻辑：

    1. 首次检测到人脸之前逐帧检测。
    2. 检测成功后，以当前人脸中心裁剪连续8帧。
    3. 每8个原始视频帧重新检测一次。
    4. 检测成功则更新裁剪中心，重新开始8帧区间。
    5. 检测失败则跳过当前帧，下一帧立即重新检测。
    6. 连续检测失败时持续跳过，直到检测成功。
    """

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():

        print(f"[警告] 无法打开视频: {video_path}")

        return 0

    out_frames_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    saved_count = 0
    skipped_count = 0

    # 当前有效裁剪中心
    fixed_center_x = None
    fixed_center_y = None

    # 是否已经首次检测到人脸
    face_found = False

    # 当前8帧区间已经处理的原始视频帧数
    interval_count = 0

    # 是否进入连续逐帧检测状态
    force_detect = False

    pbar = tqdm(
        total=total_frames if total_frames > 0 else None,
        desc=video_path.name,
        unit="frame"
    )

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        pbar.update(1)

        # ====================================================
        # 阶段1：判断当前帧是否需要进行人脸检测
        # ====================================================

        if not face_found:

            # 首次检测成功之前，逐帧检测
            need_detect = True

        elif force_detect:

            # 上一次检测失败，继续逐帧检测
            need_detect = True

        else:

            # 正常状态下，每隔8个原始视频帧检测一次
            need_detect = (interval_count == 0)

        # ====================================================
        # 阶段2：执行人脸检测
        # ====================================================

        if need_detect:

            try:

                best_bbox = detect_largest_face(
                    frame,
                    face_detection
                )

            except Exception as e:

                print(
                    f"\n[错误] {video_path.name}: "
                    f"人脸检测异常: {e}"
                )

                best_bbox = None

            # ------------------------------------------------
            # 情况A：检测失败
            # ------------------------------------------------

            if best_bbox is None:

                skipped_count += 1

                # 进入逐帧检测状态
                force_detect = True

                # 跳过当前帧，不进行裁剪和保存
                # 下一帧立即重新检测
                continue

            # ------------------------------------------------
            # 情况B：检测成功
            # ------------------------------------------------

            # 根据本次检测到的人脸更新裁剪中心
            fixed_center_x, fixed_center_y = get_fixed_crop_center(
                frame,
                best_bbox,
                size
            )

            if not face_found:

                face_found = True

                print(
                    f"\n[INFO] {video_path.name}: "
                    f"首次检测到人脸，"
                    f"裁剪中心 = "
                    f"({fixed_center_x}, {fixed_center_y})"
                )

            else:

                print(
                    f"\n[INFO] {video_path.name}: "
                    f"重新检测到人脸，"
                    f"已保存 {saved_count} 帧，"
                    f"新裁剪中心 = "
                    f"({fixed_center_x}, {fixed_center_y})"
                )

            # 检测成功，退出连续逐帧检测状态
            force_detect = False

            # 当前检测成功的帧作为新8帧区间的第一帧
            interval_count = 0

        # ====================================================
        # 阶段3：尚未检测到第一张人脸，不保存
        # ====================================================

        if not face_found:
            continue

        # ====================================================
        # 阶段4：使用当前固定中心裁剪图像
        # ====================================================

        cropped = crop_with_fixed_center(
            frame,
            fixed_center_x,
            fixed_center_y,
            size
        )

        # 保存图片
        img_path = out_frames_dir / f"{saved_count:08d}{ext}"

        success = cv2.imwrite(
            str(img_path),
            cropped
        )

        if success:
            saved_count += 1
        else:
            print(
                f"\n[警告] 图片保存失败: {img_path}"
            )

        # ====================================================
        # 阶段5：推进8帧检测区间
        # ====================================================

        interval_count += 1

        if interval_count >= DETECT_INTERVAL:
            interval_count = 0

        # ====================================================
        # 阶段6：达到最大保存帧数，停止处理
        # ====================================================

        if max_frames > 0 and saved_count >= max_frames:
            break

    cap.release()
    pbar.close()

    # ========================================================
    # 处理结果统计
    # ========================================================

    if skipped_count > 0:

        print(
            f"\n[INFO] {video_path.name}: "
            f"共跳过 {skipped_count} 帧"
        )

    if saved_count == 0:

        print(
            f"\n[警告] {video_path.name}: "
            f"全片未检测到人脸，未保存任何帧"
        )

    return saved_count


# ============================================================
# 5. 主函数
# ============================================================

def main():

    video_dir = Path(
        VIDEO_DIR
    ).expanduser().resolve()

    out_root = Path(
        OUT_DIR
    ).expanduser().resolve()

    frames_root = out_root / "frames"

    # 检查输入目录
    if not video_dir.is_dir():

        raise FileNotFoundError(
            f"视频目录不存在，请检查 CONFIG: {video_dir}"
        )

    # ========================================================
    # 加载 MediaPipe 人脸检测模型
    # ========================================================

    print("[INFO] 正在加载 MediaPipe 人脸检测模型...")

    mp_face_detection = mp.solutions.face_detection

    face_detection = mp_face_detection.FaceDetection(
        model_selection=1,
        min_detection_confidence=0.5
    )

    print("[INFO] 模型加载完成！")

    # ========================================================
    # 搜索所有视频
    # ========================================================

    videos = []

    for ext in VIDEO_EXTS:

        videos.extend(
            video_dir.rglob(f"*{ext}")
        )

    videos = sorted(set(videos))

    if not videos:

        print(
            f"在 {video_dir} 下没有找到任何视频文件。"
        )

        face_detection.close()

        return

    # ========================================================
    # 输出处理配置
    # ========================================================

    print(
        f"\n[INFO] 找到 {len(videos)} 个视频，开始处理..."
    )

    print(f"[INFO] 输出尺寸：{SIZE}×{SIZE}")

    print(
        f"[INFO] 正常状态下每隔 "
        f"{DETECT_INTERVAL} 个原始视频帧重新检测人脸"
    )

    print(
        "[INFO] 检测失败后进入逐帧检测状态"
    )

    print(
        "[INFO] 检测成功后更新裁剪中心"
    )

    print(
        f"[INFO] 每个视频最多保存 {MAX_FRAMES} 帧"
    )

    print("-" * 70)

    # ========================================================
    # 逐个处理视频
    # ========================================================

    total_saved = 0

    try:

        for video_path in videos:

            video_name = video_path.stem

            out_frames_dir = (
                frames_root / video_name
            )

            saved = process_video(
                video_path,
                out_frames_dir,
                face_detection,
                SIZE,
                MAX_FRAMES,
                EXT
            )

            total_saved += saved

            print(
                f"  -> {video_name}: 保存 {saved} 帧"
            )

    finally:

        face_detection.close()

    # ========================================================
    # 最终统计
    # ========================================================

    print("-" * 70)

    print(
        f"[完成] 共处理 {len(videos)} 个视频，"
        f"保存 {total_saved} 帧"
    )

    print(
        f"[输出目录] {frames_root}"
    )


# ============================================================
# 程序入口
# ============================================================

if __name__ == "__main__":

    main()

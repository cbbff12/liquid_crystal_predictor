"""将实验照片批量转换为白底黑线的 1 位 PNG。运行 python extract_features.py -h 查看选项。"""

import argparse
import re
import sys
from pathlib import Path

import cv2 as cv
import numpy as np


ROOT = Path(__file__).resolve().parent


def stripe_direction(detail):
    """返回条纹法线角和局部方向一致性。角度按 180° 周期统计。"""
    h, w = detail.shape
    small = cv.resize(detail, ((w + 1) // 2, (h + 1) // 2), interpolation=cv.INTER_AREA)
    dx = cv.Sobel(small, cv.CV_32F, 1, 0, scale=1 / 8)
    dy = cv.Sobel(small, cv.CV_32F, 0, 1, scale=1 / 8)

    # 归一化后计算二倍角，避免少数深色主线主导统计，同时压低平坦区的噪声。
    weight = 1.0 / (dx * dx + dy * dy + 0.45)
    u = cv.blur((dx * dx - dy * dy) * weight, (29, 29))
    v = cv.blur((2 * dx * dy) * weight, (29, 29))
    return 0.5 * np.arctan2(v.mean(), u.mean()), cv.magnitude(u, v)


def smooth_along_stripes(detail, angle):
    """沿条纹方向降噪，横向使用窄核，减少相邻细纹粘连。"""
    y, x = np.mgrid[-5:6, -5:6]
    normal = x * np.cos(angle) + y * np.sin(angle)
    tangent = y * np.cos(angle) - x * np.sin(angle)
    kernel = np.exp(-0.5 * ((normal / 0.65) ** 2 + (tangent / 3.7) ** 2))
    return cv.filter2D(detail, -1, (kernel / kernel.sum()).astype(np.float32))


def dense_response(gray, smooth, detail, angle, coherence):
    """在条纹较强处使用更细的尺度，分开紧靠的暗纹。"""
    contrast = cv.blur(np.abs(detail), (41, 41))
    mix = np.clip((contrast - 3) / 6, 0, 1)
    fine = cv.GaussianBlur(gray.astype(np.float32), (9, 9), 1.25)
    detail += mix * (smooth - fine)
    detail = smooth_along_stripes(detail, angle)
    detail -= 0.8 * mix * cv.GaussianBlur(detail, (21, 21), 3.5)

    # 没有明显方向的空白区需要更强的信号。避免将底色波动当成浅条纹。
    h, w = gray.shape
    flat = np.maximum(0.15 - cv.resize(coherence, (w, h)), 0)
    low = 0.25 + 1.45 * mix + 14 * flat
    high = 1.2 + 2.5 * mix + 20 * flat
    return detail, low, high


def extract_features(gray, *, mode="auto", sensitivity=1.0, min_area=36):
    """输入 8 位灰度图，返回白底黑色特征图和所用模式。参数按原始分辨率调节。"""
    smooth = cv.GaussianBlur(gray.astype(np.float32), (13, 13), 1.85)
    # 三次均值滤波近似大尺度高斯背景。浮点相减保留弱条纹的小数级亮度差。
    background = smooth
    for _ in range(3):
        background = cv.blur(background, (19, 19))
    detail = background - smooth

    if mode != "sparse":
        angle, coherence = stripe_direction(detail)
        if mode == "auto":
            coverage = np.mean(coherence > 0.10)
            mode = "dense" if coverage >= 0.96 else "sparse"

    if mode == "dense":
        detail, low, high = dense_response(gray, smooth, detail, angle, coherence)
    else:
        low, high = 4.0, 8.5

    # 弱像素用于保持连续性，仅保留含有足够强信号的连通区域。
    candidates = (detail >= low / sensitivity).astype(np.uint8)
    if mode == "sparse":
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7))
        candidates = cv.morphologyEx(candidates, cv.MORPH_CLOSE, kernel)
    count, labels, stats, _ = cv.connectedComponentsWithStats(candidates, connectivity=8)
    strong = np.bincount(labels[detail >= high / sensitivity], minlength=count)
    keep = (stats[:, cv.CC_STAT_AREA] >= min_area) & (strong >= min(8, min_area))
    keep[0] = False
    return np.where(keep, np.uint8(0), np.uint8(255))[labels], mode


def process_file(source, target, args):
    # 使用字节流读写，兼容 Windows 中文路径。
    gray = cv.imdecode(np.fromfile(source, dtype=np.uint8), cv.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError("无法解码 JPEG")
    result, mode = extract_features(
        gray, mode=args.mode, sensitivity=args.sensitivity, min_area=args.min_area
    )
    if args.invert:
        result = cv.bitwise_not(result)
    ok, data = cv.imencode(
        ".png", result, [cv.IMWRITE_PNG_COMPRESSION, 5, cv.IMWRITE_PNG_BILEVEL, 1]
    )
    if not ok:
        raise ValueError("PNG 编码失败")
    target.write_bytes(data.tobytes())
    return "密集条纹" if mode == "dense" else "线条斑点"


def voltage_key(path):
    match = re.fullmatch(r"(\d+(?:\.\d+)?)V-(\d+)", path.stem, re.I)
    if match:
        return float(match[1]), int(match[2]), path.name
    return float("inf"), 0, path.name


def main():
    parser = argparse.ArgumentParser(description="去除实验照片底色，提取条纹、主线和斑点。")
    parser.add_argument("source", nargs="?", type=Path, default=ROOT / "图片",
                        help="单张 JPG 或照片目录，默认使用程序旁的“图片”")
    parser.add_argument("-o", "--output", type=Path, default=ROOT / "黑白图片",
                        help="输出目录，默认使用程序旁的“黑白图片”")
    parser.add_argument("--mode", choices=["auto", "dense", "sparse"], default="auto",
                        help="自动判断、密集条纹或稀疏线点，默认自动判断")
    parser.add_argument("--sensitivity", type=float, default=1.0,
                        help="灵敏度，默认 1，越高越容易保留浅纹")
    parser.add_argument("--min-area", type=int, default=36,
                        help="保留区域的最小像素数，默认 36")
    parser.add_argument("--invert", action="store_true", help="改为黑底白色特征")
    args = parser.parse_args()
    if not 0 < args.sensitivity < float("inf") or args.min_area < 1:
        parser.error("灵敏度和最小像素数必须均为正数")

    source = args.source
    paths = source.iterdir() if source.is_dir() else [source]
    photos = sorted((p for p in paths if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"}),
                    key=voltage_key)
    if not photos:
        parser.error(f"找不到 JPG 照片：{source}")
    if len({p.stem.casefold() for p in photos}) != len(photos):
        parser.error("存在同名照片，请先区分文件名，避免输出互相覆盖")
    args.output.mkdir(parents=True, exist_ok=True)
    cv.setNumThreads(3)
    failed = 0
    for index, photo in enumerate(photos, 1):
        try:
            method = process_file(photo, args.output / (photo.stem + ".png"), args)
            print(f"[{index}/{len(photos)}] {photo.name}  {method}", flush=True)
        except (OSError, ValueError, cv.error) as exc:
            failed += 1
            print(f"处理失败 {photo.name}  {exc}", file=sys.stderr)
    print(f"成功 {len(photos) - failed} 张，失败 {failed} 张。输出目录 {args.output.resolve()}")
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())

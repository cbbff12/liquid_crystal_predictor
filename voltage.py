"""液晶显微照片的电压分类。直接运行可选图，命令行参数见 --help。"""

import argparse
import re
import sys
from functools import lru_cache
from pathlib import Path

import cv2 as cv

from diffraction import Gallery
import numpy as np

from extract_features import extract_features


ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "voltage_model.npz"
TRAIN_DIR = ROOT / "img"
VERSION = 1
BLOCKS = {
    "dots": (),
    "dense": ("spectrum", "fine", "spread", "relative", "bend24"),
    "sparse": ("spectrum", "coarse", "relative", "spots", "shape", "width", "bend48"),
}


def read_mask(path):
    """仅从像素生成前景掩膜。兼容 Windows 中文路径、彩色原图和黑白图。"""
    raw = np.fromfile(path, dtype=np.uint8)
    gray = cv.imdecode(raw, cv.IMREAD_GRAYSCALE | cv.IMREAD_IGNORE_ORIENTATION) if raw.size else None
    if gray is None or min(gray.shape) < 128:
        raise ValueError("无法读取图片或图片太小")
    h, w = gray.shape
    if abs(max(h, w) / min(h, w) - 1.5) < 0.005 and max(h, w) != 3072:
        gray = cv.resize(gray, (3072, 2048) if w > h else (2048, 3072))
    sample = gray[::4, ::4]
    if np.mean((sample > 24) & (sample < 231)) > 0.05:
        gray, _ = extract_features(gray)
    mask = (gray < 128).astype(np.uint8)
    if not 0.0001 < mask.mean() < 0.80:
        raise ValueError("缺少可识别的特征，请使用白底黑线的完整显微图或原始照片")
    return mask


@lru_cache(maxsize=3)
def polar_bins(height, width):
    # 横纵轴各用自己的采样数换算成空间频率，横拍和竖拍共用同一物理尺度。
    y = np.fft.fftfreq(height)[:, None] / 2
    x = np.fft.fftfreq(width)[None, :] / 2
    radius = np.rint(512 * np.hypot(x, y)).astype(np.int32)
    sector = np.rint(np.rad2deg(np.arctan2(y, x))).astype(np.int32) % 180
    return (radius * 180 + sector).ravel()


def spectrum_features(image):
    """同心频带内做角向傅里叶变换，只保留振幅和不同尺度之间的相对相位。"""
    fft = cv.dft(image - image.mean(), flags=cv.DFT_COMPLEX_OUTPUT)
    power = cv.magnitude(fft[:, :, 0], fft[:, :, 1]) ** 2
    polar = np.bincount(polar_bins(*image.shape), weights=power.ravel(), minlength=200 * 180)
    harmonics = np.fft.rfft(polar.reshape(-1, 180)[:90], axis=1)[:, :24]

    # 旋转使第 k 阶谐波的相位变化 k 倍。用同图一阶谐波的共轭幂消去共同旋转。
    # 不把原始方位、方向直方图或参考相位输入分类器。
    ref = harmonics[5:50, 1].sum()
    unit = ref.conjugate() / max(abs(ref), 1e-12)
    relative = harmonics[:, :5] * unit ** np.arange(5)

    def band(lo, hi):
        z = harmonics[lo:hi]
        total = max(z[:, 0].real.sum(), 1e-12)
        base = np.abs(z[:, :1]) + 0.002 * total
        ratios = relative[lo:hi] / base
        return (np.sqrt(np.abs(z) / total).ravel(),
                (np.abs(z[:, 1:]) / base).ravel(),
                np.r_[ratios.real, ratios.imag].ravel())

    spectrum, _, relative_mid = band(20, 46)
    fine, spread, _ = band(45, 89)
    _, _, coarse = band(4, 25)
    return dict(spectrum=spectrum, fine=fine, spread=spread, relative=relative_mid,
                coarse=coarse)


def contour_features(mask, dense):
    """用沿轮廓的等弧长采样计算转角，斑点只统计尺寸和形状。"""
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    spots, bends = [], []
    step = 8 if dense else 16
    for contour in contours:
        if len(contour) < 380:
            if dense:
                continue
            small, large = sorted(cv.minAreaRect(contour)[1])
            area = cv.contourArea(contour)
            if small > 0 and large < 64 and area >= 12:
                length = cv.arcLength(contour, True)
                hull = cv.contourArea(cv.convexHull(contour))
                spots.append([area, length, small, large, 4 * np.pi * area / length**2,
                              area / hull, 2 * area / length, small / large])
            continue

        points = contour[:, 0, :].T
        dist = np.r_[0, np.cumsum(np.hypot(*np.diff(points, axis=1)))]
        grid = np.arange(0, dist[-1], 2)
        xy = np.array([np.interp(grid, dist, p) for p in points])
        pad = np.pad(xy, ((0, 0), (12, 12)), mode="wrap")
        smooth = cv.GaussianBlur(pad, (25, 1), 2.5)[:, 12:-12]
        dist = np.r_[0, np.cumsum(np.hypot(*np.diff(smooth, axis=1)))]
        z = np.interp(np.arange(0, dist[-1], 3), dist, smooth[0] + 1j * smooth[1])
        chord = np.roll(z, -step) - z
        bends.append(np.abs(np.angle(chord * np.roll(chord, step).conj(), deg=True)))

    angles = np.concatenate(bends) if bends else np.empty(0)
    bins = np.histogram(np.sqrt(angles), 36, range=(0, 14))[0]
    result = {f"bend{step * 3}": np.sqrt(bins / max(bins.sum(), 1))}
    if not dense:
        shape = np.log(np.array(spots).reshape(-1, 8))
        result["spots"] = (np.percentile(shape, [10, 25, 50, 75, 90], axis=0).T.ravel()
                           if spots else np.zeros(40))
        hist = [np.bincount(np.clip(np.rint((col + 6) / 0.2).astype(int), 0, 104),
                            minlength=105) for col in shape.T]
        result["shape"] = np.sqrt(np.concatenate(hist) / max(len(spots), 1))
    return result


def mostly_dots(mask):
    # 旋转后画布四角可能补白。用前景凸包的面积估计有效视野，忽略这些空白。
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    hull_area = cv.contourArea(cv.convexHull(np.vstack(contours)))
    return cv.countNonZero(mask) / max(hull_area, 1) < 0.02


def describe(mask):
    """按图像纹理选取分类器。返回的描述量不含文件名、编号、拍摄时间或绝对方向。"""
    b = cv.resize(mask.astype(np.float32), None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)
    small = cv.resize(b, None, fx=0.125, fy=0.125, interpolation=cv.INTER_AREA)
    density = float((small * cv.GaussianBlur(small, (0, 0), 4)).sum() / small.sum())
    if density > 1 / 3:
        group = "dense"
    elif density < 0.12 and mostly_dots(mask):
        group = "dots"
    else:
        group = "sparse"
    if group == "dots":
        return group, {}
    features = spectrum_features(b)
    features.update(contour_features(mask, group == "dense"))
    if group == "sparse":
        # 前景像素周围的黑色占比反映线宽和相邻线的疏密。
        local = cv.GaussianBlur(b, (0, 0), 5)
        bins = np.clip(np.rint(local * 50).astype(np.int32), 0, 50)
        hist = np.bincount(bins.ravel(), weights=b.ravel(), minlength=51)
        features["width"] = np.sqrt(hist / hist.sum())
    return group, {name: features[name] for name in BLOCKS[group]}


def distances(a, b):
    sq = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :]
    return np.maximum(0, sq - 2 * (a @ b.T))


def fit(samples):
    """每类纹理内拟合一个多分类高斯核岭回归模型。归一化只使用该轮训练图。"""
    model = {"version": np.array(VERSION)}
    for group, blocks in BLOCKS.items():
        subset = [(label, f) for label, _, (kind, f) in samples if kind == group]
        if not subset:
            continue
        labels, idx = np.unique([row[0] for row in subset], return_inverse=True)
        model[group + "_labels"] = labels
        if len(labels) == 1:
            continue
        if not blocks:
            raise ValueError("纯斑点组出现多个电压档，当前分类器不适用于该数据集")
        parts = []
        for name in blocks:
            values = np.stack([row[1][name] for row in subset])
            scale = np.sqrt(max(np.median(distances(values, values)), 1e-10))
            model[group + "_" + name] = np.array(scale)
            parts.append(values / scale)
        x = np.hstack(parts)
        kernel = np.exp(-0.6 * distances(x, x) / len(blocks))
        targets = np.eye(len(labels))[idx]
        model[group + "_x"] = x
        model[group + "_coef"] = np.linalg.solve(kernel + 0.04 * np.eye(len(x)), targets)
    return model


def rank(model, description):
    group, features = description
    if group + "_labels" not in model:
        raise ValueError("模型缺少该类纹理的训练样本")
    labels = model[group + "_labels"]
    if len(labels) == 1:
        return labels
    blocks = BLOCKS[group]
    x = np.concatenate([features[name] / model[group + "_" + name] for name in blocks])
    dist = distances(x[None, :], model[group + "_x"])
    kernel = np.exp(-0.6 * dist / len(blocks))
    scores = (kernel @ model[group + "_coef"])[0]
    return labels[np.argsort(-scores)]


def load_model():
    if not MODEL.is_file():
        raise ValueError("缺少模型，请先运行 python voltage.py --train")
    with np.load(MODEL, allow_pickle=False) as saved:
        if int(saved["version"]) != VERSION:
            raise ValueError("模型版本不一致，请重新训练")
        return dict(saved)


def predict_voltage(path, model=None):
    """输入图像路径，返回最可能的电压，单位 V。"""
    if model is None:
        model = load_model()
    gallery = Gallery()
    return float(rank(model, describe(read_mask(path)))[0])


def training_files():
    # 只允许 img 中的 01 至 09 号。先筛选文件名，绝不打开其他编号的文件。
    items = []
    for p in TRAIN_DIR.iterdir():
        m = re.fullmatch(r"(\d+(?:\.\d+)?)V-0([1-9])\.png", p.name, re.I)
        if m and p.is_file():
            items.append((float(m[1]), int(m[2]), p))
    items.sort()
    if not items:
        raise ValueError("img 中未找到符合 电压V-01.png 至 电压V-09.png 的训练图")
    for voltage in sorted({v for v, _, _ in items}):
        if [i for v, i, _ in items if v == voltage] != list(range(1, 10)):
            raise ValueError(f"{voltage:g}V 组必须恰好包含 01 至 09 各一张")
    return items


def rotate(mask, degrees):
    """验证用。扩大白色画布以免旋转裁去边缘，不改变显微图的像素尺度。"""
    if degrees == 90:
        return cv.rotate(mask, cv.ROTATE_90_CLOCKWISE)
    h, w = mask.shape
    matrix = cv.getRotationMatrix2D((w / 2, h / 2), degrees, 1)
    size = 2 * np.ceil(np.abs(matrix[:, :2]) @ np.array([w, h]) / 2).astype(int)
    matrix[:, 2] += (size - [w, h]) / 2
    return cv.warpAffine(mask, matrix, tuple(size), flags=cv.INTER_LINEAR)


def validate(samples, rotated):
    print("按照片编号分 9 折，每折每个电压留出 1 张。")
    predictions = []
    for number in range(1, 10):
        model = fit([s for s in samples if s[1] != number])
        for label, i, desc in samples:
            if i == number:
                top = rank(model, desc)
                others = [rank(model, views[label, i])[0] for views in rotated.values()]
                predictions.append((label, top[0], label in top[:2], *others))
    y, pred, top2, *views = np.array(predictions).T
    for v in np.unique(y):
        sel = y == v
        print(f"{v:g} V    {np.sum(pred[sel] == v)}/{sel.sum()}")
    print(f"首选命中 {sum(y == pred)}/{len(y)} ({np.mean(y == pred):.1%})，"
          f"前两名命中 {int(top2.sum())}/{len(y)}")
    for angle, view in zip(rotated, views):
        print(f"旋转 {angle}° 后命中 {sum(y == view)}/{len(y)}，"
              f"与原预测相同 {sum(pred == view)}/{len(y)}")


def train(save, check):
    files = training_files()
    samples = []
    rotated = {90: {}, 33: {}} if check else {}
    for j, (v, i, p) in enumerate(files, 1):
        mask = read_mask(p)
        samples.append((v, i, describe(mask)))
        for angle, views in rotated.items():
            views[v, i] = describe(rotate(mask, angle))
        if j % 9 == 0:
            print(f"已处理 {j}/{len(files)} 张训练图", flush=True)
    if check:
        validate(samples, rotated)
    if save:
        np.savez_compressed(MODEL, **fit(samples))
        print(f"模型已保存到 {MODEL}")


def main():
    parser = argparse.ArgumentParser(description="根据液晶显微图预测最可能的电压。")
    parser.add_argument("photos", nargs="*", type=Path, help="一张或多张照片的路径")
    parser.add_argument("--train", action="store_true", help="重新训练并保存模型")
    parser.add_argument("--validate", action="store_true", help="按编号交叉验证并做旋转测试")
    parser.add_argument("--show", action="store_true", help="打开图文报告")
    args = parser.parse_args()
    cv.setNumThreads(3)
    if args.train or args.validate:
        train(args.train, args.validate)
        if not args.photos:
            return 0
    paths = args.photos
    if not paths:
        from tkinter import Tk, filedialog
        root = Tk()
        root.withdraw()
        paths = [Path(p) for p in filedialog.askopenfilenames(
            title="选择要预测的显微照片（可多选）", initialdir=ROOT,
            filetypes=[("显微照片", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"), ("所有文件", "*.*")]
        )]
        root.destroy()
        if not paths:
            return 0
    model = load_model()
    gallery = Gallery()
    failed = False
    for path in paths:
        try:
            labels = rank(model, describe(read_mask(path)))
            pattern = gallery.add(str(path), labels)
            alt = f"    次选 {labels[1]:g} V" if len(labels) > 1 else ""
            print(f"{path.name}    最可能电压 {labels[0]:g} V{alt}    衍射图案 {pattern}", flush=True)
        except (ValueError, OSError, cv.error) as exc:
            print(f"{path.name}  处理失败  {exc}", file=sys.stderr)
            failed = True
    if gallery.cards:
        gallery.save("电压预测结果", args.show)
    return int(failed)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, cv.error) as error:
        sys.exit(str(error))

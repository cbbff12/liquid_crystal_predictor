"""读取 test 及其子目录的显微照片，逐张预测电压并导出 CSV。"""

import csv
import re
import sys

import cv2 as cv

from diffraction import Gallery

from extract_features import voltage_key
from voltage import ROOT, describe, load_model, rank, read_mask


TEST_DIR = ROOT / "test"
REPORT = ROOT / "test预测结果.csv"
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def main():
    if not TEST_DIR.is_dir():
        raise ValueError(f"找不到测试目录 {TEST_DIR}")
    photos = sorted(
        (p for p in TEST_DIR.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS),
        key=lambda p: (voltage_key(p), str(p)),
    )
    if not photos:
        raise ValueError(f"{TEST_DIR} 中没有找到图片")

    cv.setNumThreads(3)
    model = load_model()
    gallery = Gallery()
    rows = []
    failed = scored = correct = 0
    for i, path in enumerate(photos, 1):
        name = str(path.relative_to(TEST_DIR))
        print(f"[{i:2}/{len(photos)}] {name:<20}", end=" ", flush=True)
        try:
            labels = rank(model, describe(read_mask(path)))
            pattern = gallery.add(name, labels).relative_to(ROOT)
        except (ValueError, OSError, cv.error) as exc:
            failed += 1
            rows.append([name, "", "", "", "", str(exc), ""])
            print(f"处理失败  {exc}")
            continue

        first = f"{labels[0]:g}"
        second = f"{labels[1]:g}" if len(labels) > 1 else ""
        # 完成独立预测后，才用符合命名规则的电压标签核对结果。
        match = re.fullmatch(r"(\d+(?:\.\d+)?)V-\d+", path.stem, re.I)
        expected = verdict = ""
        if match:
            expected = match[1]
            hit = float(expected) == labels[0]
            verdict = "正确" if hit else "错误"
            scored += 1
            correct += int(hit)
        rows.append([name, first, second, expected, verdict, "", str(pattern)])
        alt = f"{second} V" if second else "—"
        print(f"预测 {first:>4} V    次选 {alt:>6}    {verdict}  {pattern}")

    gallery.save("批量预测结果", "--show" in sys.argv[1:])
    with REPORT.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["图片路径", "预测电压(V)", "次选电压(V)", "文件名标注电压(V)", "首选是否正确", "错误信息", "衍射图案路径"])
        writer.writerows(rows)
    print(f"\n成功 {len(photos) - failed} 张，失败 {failed} 张。")
    if scored:
        print(f"按文件名标注核对，首选命中 {correct}/{scored}，准确率 {correct / scored:.1%}。")
    print(f"结果已保存到 {REPORT}")
    return int(failed > 0)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except PermissionError as exc:
        sys.exit(f"文件无法访问，请检查权限并关闭已打开的结果表。{exc}")
    except (OSError, ValueError, cv.error) as exc:
        sys.exit(str(exc))

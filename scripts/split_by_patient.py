"""按患者重新划分数据集，消除患者级泄漏（subject-level leakage）。

背景：Kaggle Chest X-Ray 自带的划分是按图片随机分的。同一个患者的多张片子会
同时出现在 train 和 test 里，模型可以靠"认出这个人的肺"拿到虚高的分数。
实测这份数据里，val 有 70%、test 有 59% 的图片，其患者也出现在 train 中。

本脚本把 train/val/test 全部合并，按患者分组后重新划分，保证同一个患者的
所有图片只落在一个集合里。结果写到 data/split_patient/，原来的 data/split/
保持不动，方便对比两种划分下的成绩差异。

用法：
    .\.venv\Scripts\python.exe scripts\split_by_patient.py          预览
    .\.venv\Scripts\python.exe scripts\split_by_patient.py --run    执行
"""

import argparse
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
RANDOM_SEED = 42
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "data" / "split"
DST_ROOT = PROJECT_ROOT / "data" / "split_patient"
SRC_SETS = ("train", "val", "test")


def list_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def patient_id(name: str) -> str:
    """从文件名提取患者编号。

    PNEUMONIA: person1946_bacteria_4874.jpeg -> person1946
    NORMAL:    IM-0115-0001.jpeg            -> IM-0115
               NORMAL2-IM-1427-0001.jpeg    -> IM-1427

    两种 NORMAL 前缀可能来自不同命名体系，这里统一按数字归并是有意的：
    把两个不同患者误判成同一患者，只会让它们进入同一个集合，保守、无害；
    反过来把同一患者拆成两个，才是泄漏的根源。
    """
    m = re.match(r"(person\d+)", name)
    if m:
        return m.group(1)
    m = re.search(r"IM-(\d+)", name)
    if m:
        return f"IM-{m.group(1)}"
    return ""


def main() -> None:
    parser = argparse.ArgumentParser(description="按患者重新划分数据集")
    parser.add_argument("--run", action="store_true", help="真正复制文件；不加只预览")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()
    dry_run = not args.run

    print("=== 预览模式：只打印计划，不复制任何文件 ===\n" if dry_run else "=== 执行模式 ===\n")

    # 1. 收集全部图片并按患者分组。分组键只用患者编号、不含类别，
    #    这样万一同一编号出现在两个类别里，也不会被拆到不同集合。
    by_patient: dict[str, list[Path]] = defaultdict(list)
    unknown: list[Path] = []
    for set_name in SRC_SETS:
        set_dir = SRC_ROOT / set_name
        if not set_dir.is_dir():
            raise SystemExit(f"找不到目录: {set_dir}")
        for cls_dir in sorted(d for d in set_dir.iterdir() if d.is_dir()):
            for f in list_images(cls_dir):
                pid = patient_id(f.name)
                if pid:
                    by_patient[pid].append(f)
                else:
                    unknown.append(f)
                    by_patient[f"__{f.name}"].append(f)

    if unknown:
        print(f"[警告] {len(unknown)} 个文件无法解析患者编号，各自当成独立患者")

    total = sum(len(v) for v in by_patient.values())
    print(f"合并后共 {total} 张图片，{len(by_patient)} 个患者\n")

    # 2. 打乱患者顺序，按累计图片数切分。
    #    按图片数而不是患者数切，是因为每个患者的片子数不同（1-3 张），
    #    只看患者数会让三个集合的图片数偏离 7:1.5:1.5。
    rng = random.Random(args.seed)
    patients = sorted(by_patient)
    rng.shuffle(patients)

    assign: dict[str, str] = {}
    counts = {"train": 0, "val": 0, "test": 0}
    for pid in patients:
        n = len(by_patient[pid])
        if counts["train"] < total * TRAIN_RATIO:
            split = "train"
        elif counts["val"] < total * VAL_RATIO:
            split = "val"
        else:
            split = "test"
        assign[pid] = split
        counts[split] += n

    # 3. 统计 + 自检。自检不通过就不许执行，避免又产出一份带泄漏的数据。
    stats: dict[tuple[str, str], int] = defaultdict(int)
    patient_sets: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for pid, files in by_patient.items():
        split = assign[pid]
        patient_sets[split].add(pid)
        for f in files:
            stats[(split, f.parent.name)] += 1

    print(f"{'集合':8s}{'NORMAL':>9s}{'PNEUMONIA':>11s}{'合计':>8s}{'患者数':>8s}")
    for split in ("train", "val", "test"):
        n_norm = stats[(split, "NORMAL")]
        n_pneu = stats[(split, "PNEUMONIA")]
        print(f"{split:8s}{n_norm:9d}{n_pneu:11d}{n_norm + n_pneu:8d}{len(patient_sets[split]):8d}")

    leak_val = patient_sets["train"] & patient_sets["val"]
    leak_test = patient_sets["train"] & patient_sets["test"]
    leak_vt = patient_sets["val"] & patient_sets["test"]
    print(f"\n自检  train ∩ val  重叠患者: {len(leak_val)}")
    print(f"自检  train ∩ test 重叠患者: {len(leak_test)}")
    print(f"自检  val   ∩ test 重叠患者: {len(leak_vt)}")
    if leak_val or leak_test or leak_vt:
        raise SystemExit("自检失败：仍存在患者重叠，请检查分组逻辑")

    # 4. 复制而非移动。原 data/split/ 要留着跑对比实验。
    if dry_run:
        print("\n预览结束，没有复制任何文件。确认上面数字合理后执行：")
        print(r"    .\.venv\Scripts\python.exe scripts\split_by_patient.py --run")
        return

    if DST_ROOT.exists():
        raise SystemExit(f"目标目录已存在，先删掉或改名再执行: {DST_ROOT}")
    for pid, files in by_patient.items():
        split = assign[pid]
        for f in files:
            dst_dir = DST_ROOT / split / f.parent.name
            dst_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst_dir / f.name)
    print(f"\n已复制 {total} 张图片到 {DST_ROOT}")


if __name__ == "__main__":
    main()

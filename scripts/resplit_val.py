"""把官方那份只有 16 张图的 val 集，换成从 train 分层抽样得到的大验证集。

背景：Kaggle Chest X-Ray 数据集自带的 val 只有 16 张（NORMAL 8 + PNEUMONIA 8）。
在 16 张上算准确率，错一张就掉 6 个百分点，用它挑 best_model 等于碰运气。
标准做法是从 train 里按类别等比例切出验证集，test 保持不动只做最终评测。

用法（在项目根目录的终端里执行）：
    .\.venv\Scripts\python.exe scripts\resplit_val.py          预览，不移动任何文件
    .\.venv\Scripts\python.exe scripts\resplit_val.py --run    确认无误后真正执行
"""

import argparse
import random
import shutil
from pathlib import Path

# 抽多少比例的 train 作验证集。15% 时约 780 张，验证准确率的标准误从约 7.5% 降到约 1.3%。
VAL_RATIO = 0.15
# 固定随机种子，保证这次划分能被别人（和未来的你）复现；写论文时要报告这个数字。
RANDOM_SEED = 42

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLIT_DIR = PROJECT_ROOT / "data" / "split"
TRAIN_DIR = SPLIT_DIR / "train"
VAL_DIR = SPLIT_DIR / "val"


def list_images(folder: Path) -> list[Path]:
    """列出目录下的图片文件。ImageFolder 会自动忽略非图片，这里手动对齐同样的行为。"""
    if not folder.is_dir():
        return []
    return sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="重新划分验证集")
    parser.add_argument("--run", action="store_true", help="真正移动文件；不加这个参数只预览")
    parser.add_argument("--ratio", type=float, default=VAL_RATIO, help=f"验证集比例，默认 {VAL_RATIO}")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help=f"随机种子，默认 {RANDOM_SEED}")
    args = parser.parse_args()

    dry_run = not args.run
    if dry_run:
        print("=== 预览模式：只打印计划，不移动任何文件 ===")
        print("=== 确认数字合理后，加 --run 重新执行 ===\n")
    else:
        print("=== 执行模式：正在移动文件 ===\n")

    if not TRAIN_DIR.is_dir():
        raise SystemExit(f"找不到训练目录：{TRAIN_DIR}")

    class_names = sorted(d.name for d in TRAIN_DIR.iterdir() if d.is_dir())
    print(f"类别：{class_names}\n")

    # 全部移动计划先在内存里算完，再统一执行。
    # 这样预览模式看到的数字和真正执行的结果完全一致，不会出现"预览说 780 实际移了 796"。
    train_files: dict[str, list[Path]] = {}
    old_val_moves: list[tuple[Path, str]] = []

    # 第 1 步：旧 val 的 16 张属于可用训练数据，并回 train，不要浪费。
    # 抽样池只放 train 原有的文件。旧 val 的 16 张稍后并回 train，但不参与抽样，
    # 否则会抽中一张本来就在 val 里的图，预览模式和真正执行的结果就对不上了。
    for name in class_names:
        train_files[name] = list_images(TRAIN_DIR / name)
        for f in list_images(VAL_DIR / name):
            old_val_moves.append((f, name))

    # 第 2 步：分层抽样。必须按类别等比例抽，否则正负样本比例会变，
    # 而 train.py 里的 class_weights 是按训练集比例算出来的，比例一变权重就错。
    rng = random.Random(args.seed)
    split_moves: list[tuple[Path, str]] = []
    plan_rows: list[tuple[str, int, int]] = []
    for name in class_names:
        files = sorted(train_files[name])  # 排序后 sample，保证同一种子结果稳定
        k = round(len(files) * args.ratio)
        plan_rows.append((name, len(files), k))
        for f in rng.sample(files, k):
            split_moves.append((f, name))

    def apply_moves(moves: list[tuple[Path, str]], dest_root: Path) -> int:
        moved = 0
        skipped = 0
        for src, class_name in moves:
            dest_dir = dest_root / class_name
            dest = dest_dir / src.name
            if dest.exists():
                skipped += 1
                continue
            if not dry_run:
                dest_dir.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dest))
            moved += 1
        if skipped:
            print(f"    （跳过 {skipped} 张目标处已存在的同名文件）")
        return moved

    print(f"[第 1 步] 旧 val（{len(old_val_moves)} 张）并回 train")
    n1 = apply_moves(old_val_moves, TRAIN_DIR)
    print(f"    {'将' if dry_run else '已'}移动 {n1} 张\n")

    print(f"[第 2 步] 从 train 按类别抽 {args.ratio:.0%} 到 val（种子 {args.seed}）")
    for name, total, k in plan_rows:
        print(f"    {name}: train 共 {total} 张，抽 {k} 张")
    n2 = apply_moves(split_moves, VAL_DIR)
    print(f"    {'将' if dry_run else '已'}移动 {n2} 张\n")

    print(f"{'计划' if dry_run else '已'}移动合计 {n1 + n2} 张")
    if dry_run:
        print("\n没有移动任何文件。确认上面的数字合理后，执行：")
        print(r"    .\.venv\Scripts\python.exe scripts\resplit_val.py --run")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
archive.py — RMUC 战场重建交付归档工具（COPY ONLY，只复制，不删除 / 不移动原文件）

归档范围（source_root 下）：
  spec/  modules/  tools/  reports/  ref_images/  docs/  CONTRACT.md

产出目录：archive/<YYYYMMDD_HHMMSS>/
  - 按相对路径原样复制的文件（shutil.copy2，保留修改时间）
  - MANIFEST.json  机读清单：相对路径 / 绝对路径 / 字节数 / sha256 / 所属子任务 / 修改时间
  - MANIFEST.md    可读版清单（按子任务分组）

用法：
  python archive.py
  python archive.py --root "D:\\robomaster project\\train_runs\\rmuc_rebuild"
  python archive.py --out "D:\\robomaster project\\train_runs\\rmuc_rebuild\\archive\\20261222_190000"

约束（CONTRACT §0 / 本子任务红线）：
  * 只复制，不删除、不移动、不覆盖 source_root 内既有文件；
  * 不扫描 archive/ 输出目录本身（避免自递归）；
  * 跳过 __pycache__ 目录与 *.pyc 文件；
  * 不打开任何可视化窗口，不做渲染，不安装新软件包。
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import shutil
import sys
from pathlib import Path

# ---- 子任务归类规则 ----------------------------------------------------------
# 规则：tools/<子目录>、modules/<子目录>、reports/<前缀>_*.md 按下表归属；
# 未命中的归入兜底标签，便于事后人工核对。

TOOL_SUBS = {
    "01_rules_params": "01_rules_params",
    "phys_params": "02_contact_params",
    "contact_probe": "03_contact_probe",
    "ground_paint": "04_ground_paint",
    "integrate": "05_integrate",
    "verify": "verify",
    "archive": "06_archive",
}

MODULE_SUBS = {
    "ground_paint": "04_ground_paint",
}

REPORT_PREFIX_SUBS = {
    "00": "00_report_skeleton",
    "01": "01_rules_params",
    "02": "02_contact_params",
    "03": "03_contact_probe",
    "04": "04_ground_paint",
    "05": "05_integrate",
    "06": "06_archive",
}

INCLUDE_DIRS = ["spec", "modules", "tools", "reports", "ref_images", "docs"]
INCLUDE_FILES = ["CONTRACT.md"]
EXCLUDE_DIR_NAMES = {"archive", "__pycache__"}
EXCLUDE_SUFFIXES = {".pyc"}


def sha256_of(path: Path) -> str:
    """计算文件 sha256（分块读取，避免大文件占内存）。"""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def classify(rel: Path) -> str:
    """按相对路径（相对 source_root）判断所属子任务。"""
    parts = rel.parts
    top = parts[0]
    if top == "CONTRACT.md":
        return "contract"
    if top == "spec":
        return "organizer_spec"
    if top == "docs":
        return "01_rules_params"
    if top == "ref_images":
        return "01_rules_params"
    if top == "tools" and len(parts) >= 2:
        return TOOL_SUBS.get(parts[1], f"tools/{parts[1]}")
    if top == "modules" and len(parts) >= 2:
        return MODULE_SUBS.get(parts[1], f"modules/{parts[1]}")
    if top == "reports":
        name = parts[1] if len(parts) >= 2 else ""
        return REPORT_PREFIX_SUBS.get(name[:2], "reports")
    return "unclassified"


def iter_source_files(root: Path):
    """遍历归档范围内的文件，yield (绝对路径 Path, 相对路径 Path)。"""
    for dirname in INCLUDE_DIRS:
        base = root / dirname
        if not base.exists():
            continue
        for path in base.rglob("*"):
            if not path.is_file():
                continue
            rel = path.relative_to(root)
            if rel.parts[0] in EXCLUDE_DIR_NAMES:
                continue
            if path.suffix.lower() in EXCLUDE_SUFFIXES:
                continue
            yield path, rel
    for fname in INCLUDE_FILES:
        f = root / fname
        if f.is_file():
            yield f, Path(fname)


def build_manifest(root: Path, out_dir: Path) -> dict:
    entries = []
    for src, rel in iter_source_files(root):
        dst = out_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        # 只复制：copy2 保留字节内容与修改时间；不删除源文件，不移动源文件。
        shutil.copy2(src, dst)

        stat = src.stat()
        entries.append(
            {
                "rel_path": rel.as_posix(),
                "abs_path": str(src.resolve()),
                "bytes": stat.st_size,
                "sha256": sha256_of(src),
                "subtask": classify(rel),
                "mtime": _dt.datetime.fromtimestamp(stat.st_mtime).isoformat(
                    timespec="seconds"
                ),
            }
        )

    entries.sort(key=lambda e: e["rel_path"])
    total_bytes = sum(e["bytes"] for e in entries)
    manifest = {
        "source_root": str(root.resolve()),
        "archive_root": str(out_dir.resolve()),
        "created_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "file_count": len(entries),
        "total_bytes": total_bytes,
        "entries": entries,
    }
    return manifest


def write_manifest_json(manifest: dict, out_dir: Path) -> Path:
    p = out_dir / "MANIFEST.json"
    with p.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return p


def write_manifest_md(manifest: dict, out_dir: Path) -> Path:
    p = out_dir / "MANIFEST.md"
    lines = []
    lines.append("# RMUC Rebuild 归档清单（可读版）")
    lines.append("")
    lines.append(f"- 源根目录：`{manifest['source_root']}`")
    lines.append(f"- 归档目录：`{manifest['archive_root']}`")
    lines.append(f"- 归档时间：{manifest['created_at']}")
    lines.append(f"- 文件数：{manifest['file_count']}")
    lines.append(f"- 总字节数：{manifest['total_bytes']}")
    lines.append("")

    by_subtask: dict[str, list[dict]] = {}
    for e in manifest["entries"]:
        by_subtask.setdefault(e["subtask"], []).append(e)

    for subtask in sorted(by_subtask):
        lines.append(f"## {subtask}")
        lines.append("")
        lines.append("| 相对路径 | 字节数 | sha256（前16位） | 修改时间 |")
        lines.append("|---|---:|---|---|")
        for e in sorted(by_subtask[subtask], key=lambda x: x["rel_path"]):
            lines.append(
                f"| `{e['rel_path']}` | {e['bytes']} | "
                f"`{e['sha256'][:16]}` | {e['mtime']} |"
            )
        lines.append("")

    with p.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return p


def main(argv: list[str] | None = None) -> int:
    default_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="RMUC rebuild 交付归档（只复制）")
    parser.add_argument("--root", type=Path, default=default_root,
                        help="rmuc_rebuild 仓库根目录")
    parser.add_argument("--out", type=Path, default=None,
                        help="归档输出目录（默认 root/archive/<时间戳>）")
    args = parser.parse_args(argv)

    root = args.root.resolve()
    if not root.is_dir():
        print(f"[ERROR] 源根目录不存在：{root}", file=sys.stderr)
        return 2

    if args.out is not None:
        out_dir = args.out.resolve()
    else:
        stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = (root / "archive" / stamp).resolve()

    # 安全护栏：归档目录必须位于 root/archive 之下，避免写到项目外。
    archive_base = (root / "archive").resolve()
    if not str(out_dir).startswith(str(archive_base)):
        print(f"[ERROR] 归档目录必须位于 {archive_base} 之下：{out_dir}", file=sys.stderr)
        return 2

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest(root, out_dir)
    json_path = write_manifest_json(manifest, out_dir)
    md_path = write_manifest_md(manifest, out_dir)

    print(f"[OK] 归档完成：{out_dir}")
    print(f"[OK] 文件数：{manifest['file_count']}，总字节：{manifest['total_bytes']}")
    print(f"[OK] MANIFEST.json：{json_path}")
    print(f"[OK] MANIFEST.md  ：{md_path}")
    print("[NOTE] 仅复制原文件，未删除 / 未移动 source_root 内任何既有文件。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

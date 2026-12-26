# -*- coding: utf-8 -*-
"""
spec/field_spec_sources.json 刷新器（2026-12-22 新增）。

作用：把合并版 spec/field_spec.json 的**每一个叶子键**与来源登记表
spec/field_spec_sources.json 对齐：
  * 已登记且值一致          -> 保持不变；
  * 已登记但值已变          -> 保留原条目，追加 stale=true / current_value /
                               stale_note（**不自动改 source/ref**，避免把
                               新数值伪装成已核实的官方值）；
  * 未登记                  -> 新增条目，source="assumption"，
                               ref="未登记来源（spec 改动后新增），待人工补出处"。

不改写 spec 本身，不删除任何既有条目。
"""
import json
import os
from typing import Any

ROOT = r"D:\robomaster project\train_runs\rmuc_rebuild"
SPEC = os.path.join(ROOT, "spec", "field_spec.json")
SOURCES = os.path.join(ROOT, "spec", "field_spec_sources.json")
BACKUP = SOURCES + ".bak_before_refresh"


def leaves(node: Any, prefix: str = ""):
    """产出 (key_path, value)；标量与标量列表算叶子。"""
    if isinstance(node, dict):
        for k, v in node.items():
            yield from leaves(v, f"{prefix}/{k}" if prefix else str(k))
    elif isinstance(node, list):
        if all(not isinstance(x, (dict, list)) for x in node):
            for i, v in enumerate(node):
                yield f"{prefix}[{i}]", v
        else:
            for i, v in enumerate(node):
                yield from leaves(v, f"{prefix}[{i}]")
    else:
        yield prefix, node


def main() -> int:
    with open(SPEC, encoding="utf-8") as f:
        spec = json.load(f)
    if not os.path.exists(SOURCES):
        print("sources file missing:", SOURCES)
        return 2
    if not os.path.exists(BACKUP):
        with open(SOURCES, encoding="utf-8") as f:
            raw = f.read()
        with open(BACKUP, "w", encoding="utf-8") as f:
            f.write(raw)

    with open(SOURCES, encoding="utf-8") as f:
        src = json.load(f)

    stale, added, unchanged, missing_in_spec = [], [], 0, []

    for key, value in leaves(spec):
        entry = src.get(key)
        if entry is None:
            src[key] = {
                "value": value,
                "source": "assumption",
                "ref": "未登记来源（spec 改动后新增），待人工补出处",
            }
            added.append(key)
            continue
        if entry.get("value") != value:
            entry["stale"] = True
            entry["current_value"] = value
            entry["stale_note"] = (
                "spec 值已变更，原来源条目未同步；需人工确认新值出处后再改 source/ref"
            )
            stale.append(key)
        else:
            unchanged += 1

    spec_keys = {k for k, _ in leaves(spec)}
    for key in list(src.keys()):
        if key not in spec_keys:
            missing_in_spec.append(key)

    with open(SOURCES, "w", encoding="utf-8") as f:
        json.dump(src, f, ensure_ascii=False, indent=2)

    print(json.dumps({
        "spec_leaves": len(spec_keys),
        "sources_entries": len(src),
        "unchanged": unchanged,
        "stale": stale,
        "added": added,
        "sources_keys_not_in_spec": missing_in_spec,
        "backup": BACKUP,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

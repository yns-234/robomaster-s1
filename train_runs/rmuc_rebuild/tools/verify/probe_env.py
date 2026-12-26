# -*- coding: utf-8 -*-
"""Probe sim venv libraries + offscreen renderer availability (temporary, own file).

Run with the contract interpreter:
  D:\\robomaster project\\jumper-main\\jumper-main\\.venv-sim\\Scripts\\python.exe
  probe_env.py --out env_probe.json
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import mujoco  # noqa: E402  (checked below)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).with_name("env_probe.json")))
    args = ap.parse_args()

    report = {"python": sys.version, "executable": sys.executable}
    for mod in ["numpy", "mujoco", "PIL"]:
        try:
            m = importlib.import_module(mod)
            report[mod] = {"ok": True, "version": getattr(m, "__version__", "?")}
        except Exception as e:  # noqa: BLE001
            report[mod] = {"ok": False, "error": f"{type(e).__name__}: {e}"}

    # Offscreen renderer smoke test: no viewer, no desktop window.
    try:
        model = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><geom type="plane" size="1 1 0.01"/></worldbody></mujoco>'
        )
        data = mujoco.MjData(model)
        mujoco.mj_step(model, data)
        renderer = mujoco.Renderer(model, 64, 64)
        renderer.update_scene(data)
        img = renderer.render()
        report["renderer"] = {"ok": True, "shape": list(img.shape)}
    except Exception as e:  # noqa: BLE001
        report["renderer"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}

    Path(args.out).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

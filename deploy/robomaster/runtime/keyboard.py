"""键盘输入层：Windows 全局按键状态轮询（按下/松开/边沿事件）。

旧 ``s1_bridge.py`` 用 ``msvcrt.getwch()`` 把按键加入集合后从不删除，按一次 W
就永久前进且没有松开检测。本模块改用 ``GetAsyncKeyState`` 轮询真实按下状态，
并在同一进程内对单次动作键（Space/C/Enter/X）做上升沿触发。

键位（与 README 同步）：
  W/S 前进/后退   A/D 左移/右移   Q/E 左转/右转
  I/K 云台抬头/低头   J/L 云台左转/右转
  Space 软急停（锁存）   C 清除急停（清除后仍需 Enter 重新 ARM）
  Enter ARM/失能切换     X 退出（或终端 Ctrl+C）
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from typing import Protocol

HELD_KEYS: dict[str, int] = {
    "W": 0x57, "S": 0x53, "A": 0x41, "D": 0x44,
    "Q": 0x51, "E": 0x45,
    "I": 0x49, "K": 0x4B, "J": 0x4A, "L": 0x4C,
}
EDGE_KEYS: dict[str, int] = {
    "SPACE": 0x20, "C": 0x43, "ENTER": 0x0D, "X": 0x58,
}
ALL_VK: dict[str, int] = {**HELD_KEYS, **EDGE_KEYS}


@dataclass(frozen=True)
class KeyEvents:
    held: frozenset[str] = field(default_factory=frozenset)
    arm_toggle: bool = False
    estop: bool = False
    clear_estop: bool = False
    quit: bool = False
    supported: bool = True


class KeyboardSource(Protocol):
    def poll(self) -> KeyEvents: ...
    def close(self) -> None: ...


class NullKeyboard:
    """不读取任何按键（dry-run 自动步进 / 非交互环境用）。"""

    def poll(self) -> KeyEvents:
        return KeyEvents(held=frozenset(), supported=False)

    def close(self) -> None:
        pass


class WindowsAsyncKeyboard:
    """Windows 全局键盘轮询；非 Windows 平台安全退化为无输入。"""

    def __init__(self, poll_interval_s: float = 0.01, down_fn: object | None = None):
        self._down_fn = down_fn
        self._supported = bool(down_fn is not None or sys.platform == "win32")
        self._poll_interval_s = float(poll_interval_s)
        self._prev: dict[str, bool] = {k: False for k in ALL_VK}
        self._last_poll = 0.0
        self._cached = KeyEvents(held=frozenset(), supported=self._supported)
        self._user32 = None
        if self._supported and down_fn is None:
            import ctypes

            self._user32 = ctypes.windll.user32
            try:
                self._user32.GetAsyncKeyState.restype = ctypes.c_short
            except Exception:
                pass

    def _down(self, vk: int) -> bool:
        if self._down_fn is not None:
            return bool(self._down_fn(int(vk)))
        if self._user32 is None:
            return False
        return bool(self._user32.GetAsyncKeyState(int(vk)) & 0x8000)

    def poll(self) -> KeyEvents:
        if not self._supported:
            return self._cached
        now = time.monotonic()
        if now - self._last_poll < self._poll_interval_s:
            ev = self._cached
            # 边沿事件只消费一次，避免同一边沿在缓存窗口内重复触发 ARM/急停
            self._cached = KeyEvents(held=ev.held, supported=ev.supported)
            return ev
        self._last_poll = now
        held = frozenset(name for name, vk in HELD_KEYS.items() if self._down(vk))
        edges: dict[str, bool] = {}
        for name, vk in EDGE_KEYS.items():
            down = self._down(vk)
            edges[name] = bool(down and not self._prev[name])
            self._prev[name] = down
        self._cached = KeyEvents(
            held=held,
            arm_toggle=edges["ENTER"],
            estop=edges["SPACE"],
            clear_estop=edges["C"],
            quit=edges["X"],
            supported=True,
        )
        return self._cached

    def close(self) -> None:
        pass


class ScriptedKeyboard:
    """确定性按键序列（离线测试/自检用）。每项是 (held_set, edge_kind)。"""

    def __init__(self, script: list[KeyEvents]):
        self._script = list(script)
        self._i = 0

    def poll(self) -> KeyEvents:
        if self._i >= len(self._script):
            return KeyEvents(held=frozenset(), supported=True)
        ev = self._script[self._i]
        self._i += 1
        return ev

    def close(self) -> None:
        pass
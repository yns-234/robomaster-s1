"""RoboMaster S1 真机部署运行时（路线 A 明文 SDK / 路线 B SBus+ESP32 统一接口）。"""

from .protocols import RobotAction, SafetyOutput, Telemetry

__all__ = ["RobotAction", "SafetyOutput", "Telemetry"]
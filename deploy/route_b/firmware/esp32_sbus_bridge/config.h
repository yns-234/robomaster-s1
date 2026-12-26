/*
 * config.h — 路线B（ESP32 SBus 兜底工程）集中配置
 *
 * 警告（未经真机验证）：
 *   - 本文件中的通道映射、速度档/模式/使能阈值均来自既有资料，属【占位默认值】，
 *     必须在真机上电、架空状态下逐项校准后才能使用。
 *   - S1 的 SBus 口仅使用 7 个通道；ch8..ch16 在固件中固定为中位 1024。
 *   - 本固件硬性禁止任何开火通道/指令；S1 SBus 无回传。
 */

#ifndef ROUTE_B_CONFIG_H
#define ROUTE_B_CONFIG_H

/* ---------- 串口 / SBus 输出参数 ---------- */
#define SBUS_OUTPUT_HZ          100     /* SBus 帧输出频率，可配 */
#define SBUS_BAUD               100000   /* SBus 标准波特率 */
#define SBUS_TX_PIN             17      /* ESP32 接 SBus 信号脚的 TX 引脚，可改 */
#define SBUS_TX_INVERT          true    /* true = 启用 UART 输出反相；false = 外接反相电路 */

/* USB 串口（电脑端适配器 ↔ ESP32）参数 */
#define PC_SERIAL_BAUD          115200

/* ---------- 看门狗 / FAILSAFE ---------- */
/* 超过该时长未收到有效电脑端命令帧，自动进入 FAILSAFE */
#define SERIAL_TIMEOUT_MS       150

/* FAILSAFE 通道值（ch1..ch4 中位，ch7 底盘失能）。
 * 注意：ch5=最低速档、ch6=默认模式 的具体通道数值为占位，待真机校准。 */
#define FS_CH1_STRAFE          1024
#define FS_CH2_FWD             1024
#define FS_CH3_PITCH           1024
#define FS_CH4_YAW             1024
#define FS_CH5_SPEED_LEVEL     368     /* 占位：最低速度档对应通道值，待校准 */
#define FS_CH6_MODE            1024    /* 占位：默认模式对应通道值，待校准 */
#define FS_CH7_ENABLE          0       /* 0 = 底盘失能（FAILSAFE 强制失能） */

/* ---------- 通道映射（来自既有资料，待真机校准） ----------
 * ch1 底盘左右（strafe）
 * ch2 底盘前后（forward/back）
 * ch3 云台上下（pitch）
 * ch4 云台左右（yaw）
 * ch5 速度档
 * ch6 模式
 * ch7 底盘使能
 */

/* 允许的使能通道值（占位，待校准）：失能 0，使能默认 1024 */
#define ENABLE_DISABLED        0
#define ENABLE_ENABLED         1024

/* SBus 常量 */
#define SBUS_CHANNEL_MIN       0
#define SBUS_CHANNEL_MAX       2047
#define SBUS_CHANNEL_CENTER    1024
#define SBUS_NUM_CHANNELS      16
#define SBUS_FRAME_LEN         25
#define SBUS_HEADER            0x0F
#define SBUS_FOOTER            0x00
#define SBUS_FLAG_FRAME_LOST   0x20
#define SBUS_FLAG_FAILSAFE     0x10

/* 离散通道阈值（占位，待真机校准） */
#define SBUS_SPEED_LEVELS      {368, 1024, 1680}  /* ch5: 慢/中/快 */
#define SBUS_MODE_CHASSIS      1024                /* ch6: 云台+底盘模式 */
#define SBUS_MODE_FREE         368                 /* ch6: 自由模式 */
#define SBUS_DISABLED          0                    /* ch7: 底盘失能 */
#define SBUS_ENABLED           1024                 /* ch7: 底盘使能 */

#endif /* ROUTE_B_CONFIG_H */

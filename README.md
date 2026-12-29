# FPV Audio Mux

**纯 Rust 原生的 FPV 穿越机物理配音工具：双击 exe 即用、零外部依赖，从 Betaflight 黑匣子 / EdgeTX 日志本地合成电机声，3D 陀螺仪对齐后无损注入 DJI O3/O4 原片（ALAC），直进 Gyroflow。**

不用装 Python、FFmpeg、Gyroflow，也不用开浏览器——下载一个约 13 MB 的 `FPVAudioMux.exe`，双击就能给无声的 O4 素材配上逼真的电机声。视频流与大疆 `djmd` 陀螺仪数据逐字节保留，**零重编码、零画质损失**。

---

## 下载与使用

1. 到 [Releases](https://github.com/LBocai666/FPVAudioMux/releases) 下载最新的 `FPVAudioMux.exe`（Windows 10 / 11 x64）。
2. 双击运行。
3. 三步出片：
   1. **拖入素材**：把飞行文件夹，或「视频 + 黑匣子 `.bbl` / 遥控器 `.log`」直接拖进窗口，软件自动识别单条或批量、自动配对、自动合并大疆 4 GB 分段；视频与日志分开放置时，单视频页可点「从目录自动找」或直接拖入纯日志目录用 3D 陀螺仪自动寻源，批量页支持分别指定视频与日志目录（也可一次拖入两个目录自动分填）。
   2. **选机型与风格并试听**：选择机型（2–3.5 寸涵道机 / 65–75 mm 小圈机 / 4–5 寸花飞机）和风格（电影引擎 / BGM 氛围打底 / 真实机载 / 极简纯净），点「试听 20s 活跃段」或「试听整片」约 0.1 秒即出声，支持拖动 80px 声波条（含 20 秒活跃段全局定位条）定位与 `Space` 快捷播放/暂停。
   3. **一键生成**：成片写入原素材同级的 `output_video\` 目录，原片永远不会被改动。完成后可一键打开所在文件夹，若本机装有 Gyroflow 还会出现「用 Gyroflow 打开」按钮。

配音路线（黑匣子 / 遥控器 / 双轨）已前置到左栏素材区，右栏下方默认折叠为独立的「专业调音」（9 项滑块、悬停大白话说明、双击单项复位与自定义预设）和「高级选项」（保留旧成片 `_v02 / _v03`、手动偏移微调、遥控响应补偿默认 `12.0 ms`、外部 WAV、自定义输出目录），底栏可随时展开实时等宽日志。配置与自定义预设保存在 `%APPDATA%\FPVAudioMux\config.json`。

> 输出音轨为无损 ALAC：Gyroflow、达芬奇、Premiere、剪映、VLC、PotPlayer 均可正常使用；Windows 自带老播放器可能无声，经 Gyroflow 导出为 AAC 或 PCM 后全平台通用。

---

## 核心特性

- **物理声学合成（v4.5「电影引擎」）**：四电机空气共振梳状模型 + 克制的叶片脉冲，切风、洗桨可拉到 0% 归零；20 秒试听与整片共享同一母带基准，响度差在 0.1 dB 量级；输出 48 kHz / 16-bit 立体声。
- **两条合成路线**：Betaflight 黑匣子（`.bbl` / `.bfl`，原生二进制解码，识别停录缺口与 Q15 四元数）；EdgeTX 遥控器日志（`.log`，可叠加 O4 2000 Hz 陀螺仪融合并自动校正安装方向）。
- **3D 陀螺仪互相关对齐**：零相位抗混叠 + 停录缺口掩码，毫秒级精度，并有相关系数、边界峰、有效覆盖率等多重质量门槛，杜绝错配静默出片。
- **MP4 盒级无损注音**：纯 Rust ALAC 编码，原片逐字节拷贝；超过 4 GB 的多段原片一次直出合并（自动升级 `co64`）；原子写入、可选保留旧版本（`_v02`）、支持中途取消且不留残渣。
- **整目录批量处理与 3D 陀螺仪寻源**：支持跨目录分离视频与 `.bbl` / `.log`（向下扫描 2 层可达 `DCIM\DJI_001`），匈牙利算法全局最优配对并防无时间戳同长误配，顶部支持一键「陀螺仪精配未确定项」与「全量陀螺仪核验」，单视频亦支持 50 Hz 3D 陀螺仪指纹跨目录自动找对应日志；自动忽略空日志、眼镜 DVR、已含音轨的视频。
- **飞控黑匣子一键导出与清理**：仅放行只读查询、进入 U 盘模式、擦除闪存三类指令（编译期白名单，不可能发出改参命令）；强制校验 `BTFL` 身份与未解锁；导出带双 SHA-256 校验与去重；支持安全弹出 U 盘与二次确认擦除。
- **轻量高效**：单文件约 13 MB，冷启动约 0.23 秒，空闲内存约 98 MB；88 秒飞行合成约 0.5 秒（旧 Python 版约 7.6 秒），20 秒试听约 0.12 秒。

---

## 从源码构建

需要 Rust（edition 2024）与 MSVC C++ 生成工具（Windows）。

```powershell
git clone https://github.com/LBocai666/FPVAudioMux.git
cd FPVAudioMux
cargo build --release
# 产物：target\release\FPVAudioMux.exe（图形界面）、target\release\fpv-cli.exe（命令行验证工具）
```

质量检查：

```powershell
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

## 项目结构

```text
FPVAudioMux/
├── crates/
│   ├── fpv-core/   # 核心引擎：BBL/日志解析、O4 陀螺仪读取、DSP 与 3D 对齐、陀螺仪指纹匹配、v4.5 声学合成、ALAC 与 MP4 合并、配对、管线、配置
│   ├── fpv-fc/     # 飞控黑匣子：MSP 白名单、串口、U 盘导出、擦除状态机（全 Mock 可测）
│   ├── fpv-gui/    # 原生桌面界面（eframe/egui 暖炭橙三段式工作台 + rodio 试听，含自绘控件与飞控弹窗），产物 FPVAudioMux.exe
│   └── fpv-cli/    # 命令行验证工具（解析、对齐、合成、注音）
├── edgetx/
│   └── fpvmux.lua  # 通用开源 EdgeTX 飞行日志脚本
└── Cargo.toml
```

`fpv-core` 不含任何界面依赖，日后更换界面外壳无需改动核心算法。

---

## （可选）安装 EdgeTX 飞行日志脚本

飞行器没有黑匣子（如 1S 小圈机）或想留遥控器端日志时：

1. 将 [`edgetx/fpvmux.lua`](edgetx/fpvmux.lua) 复制到遥控器 SD 卡 `/SCRIPTS/FUNCTIONS/fpvmux.lua`（文件名需 ≤ 6 字符，符合 EdgeTX 规范）。
2. 按需编辑脚本顶部的 `ARM_SOURCE`（默认 `"ch5"`）与 `ARM_THRESHOLD`（默认 `200`）。
3. 在 **Model → Special Functions** 新增一条：`Switch = ON`（或你的解锁开关）→ `Action = Lua Script` → `Param = fpvmux` → 勾选启用。
4. 每次解锁飞行会在 `/LOGS/YYYYMMDD_HHMMSS_FPV.log` 生成日志（同秒重开自动追加 `_01` 防覆盖）。

## Gyroflow 裁切（Trim）导出建议

| 使用场景 | 推荐导出设置 | 说明 |
| :--- | :--- | :--- |
| 进剪辑软件二次精剪（全程无损） | `.mov` + `PCM (s16le)` | 选段裁切音画精度可达 0.01 ms |
| 直接发布 / 手机播放 | `.mp4` + `AAC` | 全平台兼容 |
| 整段不裁切快速导出 | `.mp4` + `Copy` | 整段零误差；局部裁切时避免用 `Copy` |

## 常见问题

- **为什么自带老播放器没声音？** 为保持容器内完全无损并兼容 Gyroflow，使用 ALAC 编码，见上文说明。
- **飞控黑匣子弹窗提示串口被占用？** 先关闭 Betaflight 地面站（含「自动连接」），再点重新检测。
- **弹出 U 盘后飞控没有自动恢复串口？** 部分板型不会软件切回，物理拔插一次 USB 线即可。
- **想用旧的 Python + 浏览器版本？** 已归档在标签 [`v1-python-final`](https://github.com/LBocai666/FPVAudioMux/tree/v1-python-final)，不再维护。

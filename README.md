# FPV Audio Mux

面向 **DJI O3 / O4** 等无声穿越机机载素材的 **100% 纯离线本地物理配音与无损注音工作台**。  
内置原生 Betaflight 黑匣子二进制解码器与 **六层纯 NumPy 物理声学合成引擎**，无需访问任何外部配音网站、无需无头浏览器，直接从飞控黑匣子（`.bbl`）或 EdgeTX 遥控器日志（`.log`）本地生成 **48 kHz / 16-bit 立体声** 穿越机音效，经 **3D 陀螺仪互相关** 毫秒级精准对齐后，以 **MP4 盒级无损注入（ALAC）** 写入原片——**零视频重编码、零画质损失，完整保留大疆 `djmd` 陀螺仪元数据与镜头预设，直进 Gyroflow 即可正常增稳**。

---

## 核心特性

- **纯本地六层物理穿越机声学引擎（48 kHz 立体声，零外网依赖）**
  - **真实四电机独立声学建模**：4 路独立相位积分，融合 1×/2× 轴频机械肉感、非对称叶片-机臂气动压力脉冲（1×~6× BPF）与周期级气动相位微抖动（FM/AM Jitter），彻底告别电子合成器塑料味与高频刺耳啸叫。
  - **动态宽带切风与双频段物理洗桨**：分帧 OLA 实时追踪叶尖切风噪声，并由真实 4 电机高频差速震荡、角加速度突变与猛拉瞬态驱动低中频涡环拍打与气动洗桨撕裂。
  - **涵道/机身声学共振腔与自然近场立体声**：内置涵道机（`2–3.5 in`）、小圈机（`65–75 mm`）、花飞机（`4–5 in`）物理共振曲线，并预留真机声学指纹校准扩展口；四轴近场立体声场保持健康相关度与单声道兼容性，经电影级软饱和与动态母带链输出。
  - **3 种听感风格 + 可折叠 6 项微调 + 网页端秒级试听**：默认「电影耐听」兼顾真实感与叠 BGM 友好度，支持切换「真实机载（GoPro 感）」「狂暴花飞冲击」与微调滑块；单条模式支持先花几秒在线试听、拖动进度条核对细节，满意后再无损注入大视频。
- **三条纯本地合成路线**
  - **黑匣子本地合成（`.bbl` / `.bfl`，`±2 ms`）**：内置纯 Python Betaflight Blackbox v2 原生解码器，直接读取 500 Hz 真实 4 路电机指令（兼容 `eRPM`、`imuQuaternion`、`vbat`、`curr` 等扩展字段），**彻底解除 10 MB 文件限制**。
  - **遥控器日志本地合成（`.log`，`~1 帧` + O4 2000 Hz 跨源融合）**：兼容新版开源通用脚本 `edgetx/fpvmux_log.lua`（`*_FPV.log`）与旧版 `flylog.lua`（`*_FLY.log`），并在 3D 对齐后自动将 **DJI O4 2000 Hz 机载陀螺仪高频抖动与姿态变化** 跨源融合进物理合成器，补齐低帧率摇杆日志缺失的高频洗桨与机身呼吸感。
  - **双路线对比生成**：同一段原片分别本地生成 `*_bbl_audio.mp4` 与 `*_log_audio.mp4`，互不覆盖。
- **MP4 盒级无损注音与 DJI O4 >4 GB 自动分段直出合并**
  - 逐字节流式拷贝原片视频与 `djmd` / `dbgi` / `udta` 元数据轨道，仅追加无损 **ALAC** 音轨并自动升级 `co64` 索引表；支持将大疆长飞行自动切分的多个 ~4 GB 分段一次直出合并为单文件带声母版，接缝零掉帧。
- **通用开源 EdgeTX 日志脚本（`edgetx/fpvmux_log.lua`）**
  - 面向全体 EdgeTX 2.8+~2.11+ 黑白屏与彩屏遥控器，按标准摇杆源名（`thr/rud/ele/ail`）读取兼容任意通道顺序（AETR/TAER），自动探测可选电压（`RxBt`/`Cell`）、电流（`Curr`）与飞行模式遥测，33 Hz 内存缓冲写盘防卡顿。
- **本地 Web 工作台（单条 / 整目录批量）与素材保护**
  - 仅监听本机 `127.0.0.1`，通过 Windows 原生文件框选取路径，大视频绝不经浏览器上传；整目录扫描自动忽略空 `.bbl` 与眼镜 DVR、自动合并 4 GB 分段并全局最优配对；绝不覆盖原片，仅在原素材目录的 `output_video/` 输出最终无损带声 MP4（不产生多余中间音频目录）。

---

## 环境要求

当前主要面向 **Windows 10 / 11**：

1. **Python 3**（建议 3.10+，需包含标准库 `tkinter`）
2. **唯一 Python 依赖**：`numpy`（已彻底移除 Playwright 与浏览器依赖）
3. **FFmpeg / ffprobe**：已加入系统 `PATH`，或通过 WinGet 安装（程序会自动检索 WinGet 安装目录）
4. **Gyroflow**：已安装桌面版 `Gyroflow.exe`（用于提取大疆 O4 `djmd` 陀螺仪并支持完成后一键打开；默认自动查找 `PATH`、`D:\Gyroflow\`、`C:\Program Files\Gyroflow\`、`%LOCALAPPDATA%\Gyroflow\` 等路径）

---

## 快速开始

### 1. 克隆仓库并安装唯一依赖

```powershell
git clone https://github.com/LBocai666/FPVAudioMux.git
cd FPVAudioMux
pip install numpy
```

### 2. 启动本地工作台

**方式一：使用 PowerShell 启动器（推荐）**  
自动检测运行中实例、寻找可用端口（默认 `18765` 起），就绪后自动打开浏览器：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\launch.ps1
```

**方式二：直接运行 Python 服务**

```powershell
python server.py
# 或指定端口：
python server.py 18765
```

### 3. （可选）在任意 EdgeTX 遥控器安装通用飞行日志脚本

若飞行器无黑匣子（如 1S 小圈机）或希望保留遥控器端备份日志：

1. 将仓库中的 [`edgetx/fpvmux_log.lua`](edgetx/fpvmux_log.lua) 复制到遥控器 SD 卡的 `/SCRIPTS/FUNCTIONS/fpvmux_log.lua`。
2. （可选）按需编辑脚本顶部的 `ARM_SOURCE`（默认 `"ch5"`）与 `ARM_THRESHOLD`（默认 `200`，兼容主流 ELRS `+1000` 及半偏置 `+512`；也可设为 `nil` 直接随 Special Function 开关启停）。
3. 在遥控器 **Model → Special Functions** 新增一条：`Switch = ON`（或你的解锁开关）→ `Action = Lua Script` → `Param = fpvmux_log` → 勾选启用。
4. 每次解锁飞行会自动在 SD 卡 `/LOGS/YYYYMMDD_HHMMSS_FPV.log` 生成增强飞行日志，停桨后自动保存关闭。

---

## 使用说明

1. **选择机型预设与听感风格**：在顶部选择对应机型（`2–3.5 寸涵道机`、`65–75 mm 小圈机`、`4–5 寸花飞机`）和听感风格（默认 `电影耐听`，可选 `真实机载` / `狂暴花飞`）；需要精细调色时可展开「高级调音微调」调节 6 项物理声学参数。
2. **在线秒级试听（单条模式）**：选好日志（及可选 O4 原片，`.log` 路线选中原片后自动开启 O4 2000 Hz 融合）后，点击 **「在线试听音效」**，几秒即可直接在网页播放器中拖动试听 48 kHz 立体声效果，调满意后再点击 **「开始无损对齐合并」**。
3. **整目录批量处理**：切换至「文件夹批量配对」选中外场素材目录，自动完成分段分组与全局配对，勾选确认后一键批量生成。
4. **查看输出文件**：新生成的无损带声母版统一写入原素材同级的 `output_video/` 目录（`*_bbl_audio.mp4` / `*_log_audio.mp4`），原片零改动。

### Gyroflow 裁切（Trim）导出建议

| 使用场景 | 推荐导出设置 | 说明 |
| :--- | :--- | :--- |
| 进剪辑软件二次精剪（全程无损） | `.mov` + `PCM (s16le)` | 选段裁切音画精度可达 `0.01 ms` |
| 直接发布 / 微信手机播放 | `.mp4` + `AAC` | 全平台兼容，选段精度 `0.01 ms` |
| 整段不裁切快速导出 | `.mp4` + `Copy` | 整段零误差；**局部裁切（Trim）时避免用 `Copy`**，ALAC 帧打包粒度会造成数十毫秒边界偏差 |

---

## 项目结构

```text
FPVAudioMux/
├── bbl_parser.py          # 原生纯 Python Betaflight Blackbox v2 二进制解码器
├── audio_synth.py         # 六层纯 NumPy 物理穿越机声学合成引擎（48kHz 立体声 + O4 融合 + 指纹扩展口）
├── align_and_mux.py       # 3D 互相关对齐、MP4 盒级 ALAC 无损注入与 >4GB 多段直出合并
├── server.py              # 本机 HTTP 服务（127.0.0.1）、在线试听 Range 流接口、目录扫描配对与任务调度
├── launch.ps1             # Windows PowerShell 启动脚本（端口检测、去重并自动拉起浏览器）
├── edgetx/
│   └── fpvmux_log.lua     # 通用开源 EdgeTX 飞行日志脚本（支持 AETR/TAER 与可选电压/电流遥测）
└── web/
    └── index.html         # 本地 Web 工作台前端（风格选择、折叠调音面板、秒级在线试听条）
```

---

## 常见问题

- **为什么 Windows 自带老播放器打开输出视频没声音？**  
  为了在 MP4 容器内保持完全无损且兼容 Gyroflow，注音采用 **ALAC**（Apple Lossless）编码。在 Gyroflow、达芬奇、Premiere、剪映、VLC、PotPlayer 中均可正常播放与处理；经 Gyroflow 导出为 AAC 或 PCM 后全平台通吃。
- **提示找不到 Gyroflow 或 FFmpeg？**  
  请确认已安装对应软件；可将 `Gyroflow.exe`、`ffmpeg.exe`、`ffprobe.exe` 所在目录加入系统环境变量 `PATH`（或将 Gyroflow 放在默认检测目录之一）。

# FPV Audio Mux

面向 **DJI O3 / O4** 等无声穿越机机载素材的 **100% 纯离线本地物理配音与无损注音工作台**。  
内置原生 Betaflight 黑匣子二进制解码器与 **六层纯 NumPy 物理声学合成引擎**，无需访问任何外部配音网站、无需无头浏览器，直接从飞控黑匣子（`.bbl`）或 EdgeTX 遥控器日志（`.log`）本地生成 **48 kHz / 16-bit 立体声** 穿越机音效，经 **3D 陀螺仪互相关** 毫秒级精准对齐后，以 **MP4 盒级无损注入（ALAC）** 写入原片——**零视频重编码、零画质损失，完整保留大疆 `djmd` 陀螺仪元数据与镜头预设，直进 Gyroflow 即可正常增稳**。

---

## 核心特性

- **纯本地 v4.5「电影引擎」物理声学合成器（48 kHz 立体声，零外网依赖）**
  - **四电机实时空气共振梳状模型（Aero-Resonant Comb）**：4 路独立气动湍流实时通过跟踪每只电机真实轴频（`1/叶片数 × BPF`）+ `1×~6× BPF` 的标准 `-3 dB` 高 Q 共振梳状滤波器，并与经分层能量标定的克制叶片脉冲融合——彻底消除稳态电子笛声，音高跟手度与真实螺旋桨切空气质感兼得。
  - **全日志共享母带上下文（所听即所得）**：20 秒试听与完整成片共享同一份全日志活跃飞行参考基准（响度差 `< 0.5 dB`、纯怠速保持真实安静不被抬升），搭配 2 ms 立体声联动平滑前瞻峰值保护，兼顾电影呼吸感与真峰值安全余量。
  - **高通透明切风与连续平滑门限洗桨（均可拉到 0% 归零）**：切风层严格高通 `> 720–1050 Hz` 杜绝浑浊底噪，洗桨撕裂内置物理噪声门且从 `0%` 连续单调起效——平飞悬停绝对干净，急转弯、俯冲拉起或急拉油门时干脆利落触发涡环冲击。
  - **专为视频创作与叠 BGM 设计的 4 套风格 + 9 项自定义滑块 + 个人命名预设**：
    - 内置 **「电影引擎（默认）」「BGM 氛围打底（含 720 Hz 柔和中频让位）」「真实机载（GoPro 感）」「极简纯净跟手」** 4 套精选风格；
    - 展开可调节 **9 项立竿见影的核心参数**，支持共享动态防裁切大白话悬停/点击浮卡、双击滑块单项复位、切换风格自动记忆微调，以及保存/应用/删除你命名的**个人自定义预设**（本地 `localStorage` 持久化）；
    - 单条页支持 **极速 20 秒自动活跃段试听**（约 1.6 秒出声，相同参数命中缓存秒出，双路线下支持自由切换试听 BBL / LOG）。
- **三条纯本地合成路线**
  - **黑匣子本地合成（`.bbl` / `.bfl`，`±2 ms`）**：内置纯 Python Betaflight Blackbox v2 原生解码器（支持截断/损坏帧防御、固件版本自动识别 Q15 四元数、`EVT_LOGGING_RESUME` 停录缺口掩码对齐/有效覆盖率校验/静音、eRPM 掉数尖峰平滑回退及纯 eRPM 负载反推），**彻底解除 10 MB 文件限制**。
  - **遥控器日志本地合成（`.log`，`~1–2 ms` + O4 2000 Hz 抗混叠融合）**：兼容新版开源通用脚本 `edgetx/fpvmux.lua`（`*_FPV.log`）与旧版 `flylog.lua`（`*_FLY.log`），支持中途停录缺口检测静音与覆盖率校验；在 3D 对齐后对 **DJI O4 2000 Hz 机载陀螺仪** 执行零相位抗混叠降采样与正交坐标系旋转校正（自动适配任意镜头仰角/安装方向），精准补齐高频洗桨与左右声像。
  - **双路线对比生成**：同一段原片分别本地生成 `*_bbl_audio.mp4` 与 `*_log_audio.mp4`，互不覆盖；试听阶段显式指定来源时严格锁定，不串播另一份日志。
- **MP4 盒级无损注音与 DJI O4 >4 GB 自动分段直出合并**
  - 逐字节流式拷贝原片视频与 `djmd` / `dbgi` / `udta` 元数据轨道，合并前自动完成样本表与 chunk 字节越界/编辑表校验；追加无损 **ALAC** 音轨并自动升级 `co64` 索引表；默认直接原子覆盖 `output_video/` 下同名旧成片（省硬盘），勾选 **「保留旧成片（追加 _v02）」** 可保留多版本对比。
- **通用开源 EdgeTX 日志脚本（`edgetx/fpvmux.lua`）**
  - 主文件名仅 6 字符，严格满足 EdgeTX 2.8+~2.11+ Function Scripts 文件名长度限制；按标准摇杆源名（`thr/rud/ele/ail`）兼容任意通道顺序（AETR/TAER），自动探测可选电压（`RxBt`/`Cell`）、电流（`Curr`）与遥控侧飞行模式（`getFlightMode()`，非飞控姿态模式），同秒重开自动追加 `_01/_02` 序号防覆盖，33 Hz 内存缓冲写盘。
- **本地 Web 工作台（单条 / 整目录批量）与素材保护**
  - 仅监听本机 `127.0.0.1`，通过 Windows 原生文件框选取路径，大视频绝不经浏览器上传；整目录扫描采用纯 Python **匈牙利算法**真全局最优配对，内置切换目录即失效旧数据与扫描防乱序机制，自动忽略空 `.bbl`、异常 `.log` 与眼镜 DVR，自动合并 4 GB 分段；绝不覆盖原片，仅在原素材目录的 `output_video/` 输出最终无损带声 MP4。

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

1. 将仓库中的 [`edgetx/fpvmux.lua`](edgetx/fpvmux.lua) 复制到遥控器 SD 卡的 `/SCRIPTS/FUNCTIONS/fpvmux.lua`（主文件名 ≤ 6 字符，符合 EdgeTX Function Scripts 规范）。
2. （可选）按需编辑脚本顶部的 `ARM_SOURCE`（默认 `"ch5"`）与 `ARM_THRESHOLD`（默认 `200`，兼容主流 ELRS `+1000` 及半偏置 `+512`；也可设为 `nil` 直接随 Special Function 开关启停）。
3. 在遥控器 **Model → Special Functions** 新增一条：`Switch = ON`（或你的解锁开关）→ `Action = Lua Script` → `Param = fpvmux` → 勾选启用。
4. 每次解锁飞行会自动在 SD 卡 `/LOGS/YYYYMMDD_HHMMSS_FPV.log`（同秒重开自动追加 `_01` 序号防覆盖）生成增强飞行日志，停桨后自动保存关闭。*注：日志中 `fm` 列来自 EdgeTX `getFlightMode()`（遥控器模型飞行模式索引），不等同于飞控 `ANGLE/ACRO` 实际姿态模式。*

---

## 使用说明

1. **选择机型预设与听感风格**：在顶部选择对应机型（`2–3.5 寸涵道机`、`65–75 mm 小圈机`、`4–5 寸花飞机`）和听感风格（默认 `电影引擎`，可选 `BGM 氛围打底` / `真实机载` / `极简纯净跟手`）；需要精细调色时可展开「自定义调音台（9 项核心参数）」，鼠标悬停任意滑块即可看到大白话作用说明与创作建议。
2. **极速活跃段试听（单条模式）**：选好日志（及可选 O4 原片，`.log` 路线选中原片后自动开启 O4 2000 Hz 融合）后，点击 **「极速试听 (20s)」**，默认自动避开怠速与停录缺口、跳到起飞后最活跃的 20 秒精华段（首次约 1.6 秒出声，相同参数命中缓存秒出，也可手动输入起点秒数或勾选全段试听），边调滑块边对比，满意后再点击 **「开始无损对齐合并」**。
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
├── bbl_parser.py          # 原生纯 Python Betaflight Blackbox v2 二进制解码器（严格校验/暂停缺口/Q15）
├── audio_synth.py         # v4.5 纯 NumPy 空气共振梳状物理声学引擎（共享母带 + 抗混叠 + 坐标系校正）
├── align_and_mux.py       # 3D 互相关对齐（含停录掩码）、MP4 盒级 ALAC 无损注入与 >4GB 多段直出合并
├── server.py              # 本机 HTTP 服务（127.0.0.1）、缓存试听 Range 流、匈牙利配对与单锁原子互斥
├── launch.ps1             # Windows PowerShell 启动脚本（端口检测、去重并自动拉起浏览器）
├── edgetx/
│   └── fpvmux.lua         # 通用开源 EdgeTX 飞行日志脚本（6 字符合规、AETR/TAER、防重名覆盖）
├── tests/
│   └── test_regression.py # 纯标准库 unittest + NumPy 自动化回归测试套件（14 项）
└── web/
    └── index.html         # 本地 Web 工作台前端（共享单浮卡、个人命名预设、极速 20s 活跃段试听）
```

运行自动化回归测试：

```powershell
python -W default -m unittest tests/test_regression.py -v
```

---

## 常见问题

- **为什么 Windows 自带老播放器打开输出视频没声音？**  
  为了在 MP4 容器内保持完全无损且兼容 Gyroflow，注音采用 **ALAC**（Apple Lossless）编码。在 Gyroflow、达芬奇、Premiere、剪映、VLC、PotPlayer 中均可正常播放与处理；经 Gyroflow 导出为 AAC 或 PCM 后全平台通吃。
- **提示找不到 Gyroflow 或 FFmpeg？**  
  请确认已安装对应软件；可将 `Gyroflow.exe`、`ffmpeg.exe`、`ffprobe.exe` 所在目录加入系统环境变量 `PATH`（或将 Gyroflow 放在默认检测目录之一）。

# FPV Audio Mux

面向 **DJI O4** 等无声穿越机机载素材的本地无损配音工作台。  
自动从飞控黑匣子（`.bbl`）或遥控器飞行日志（`.log`）合成电机声、通过 **3D 陀螺仪互相关** 实现毫秒级精准对齐，并以 **MP4 盒级无损注入（ALAC）** 写入原片——**零视频重编码、零画质损失，完整保留大疆 `djmd` 陀螺仪元数据与镜头预设，直进 Gyroflow 即可正常增稳**。

---

## 核心特性

- **MP4 盒级无损注音（保留 Gyroflow 数据）**  
  常规 `ffmpeg -c copy` 重封装 DJI O4 素材会报错或破坏私有 `djmd` / `udta` 元数据，导致 Gyroflow 丢失陀螺仪和镜头预设。本项目逐字节流式拷贝原片视频与元数据轨道，仅追加无损 **ALAC** 音轨并修正索引表（超 4 GB 自动升级 `co64`），原画与 2000 Hz 陀螺仪完整保留。
- **DJI O4 4 GB 分段自动合并直出**  
  支持大疆单次长飞行产生的 4 GB 自动分段素材：自动拼接各段陀螺仪完成整体对齐，采用多 `mdat` + 全轨 `co64` 一次流式合并输出完整带声视频，接缝零掉帧，无需中间临时大文件。
- **四种配音路线**
  - **黑匣子模式（`.bbl`）**：无头调用 [FPV Lap Timer Audio Studio](https://fpvlaptimer.com/audio-studio)（单 `.bbl` ≤ 10 MB，产出 44.1 kHz / 16-bit 单声道 WAV），利用 Gyroflow 导出的 O4 四元数与黑匣子 3 轴陀螺仪做 3D 互相关对齐。
  - **遥控器日志模式（`.log`）**：无头调用 [FPVSound](https://www.fpvsound.com/)（适配 EdgeTX `flylog.lua` 导出的 20 Hz 日志，产出 48 kHz / 16-bit 立体声 WAV），基于 3 轴角速度与摇杆数据做 3D 互相关对齐（内置 `+20 ms` 响应补偿）。
  - **双模式对比**：同时生成黑匣子版与遥控日志版，方便直接对比音色与同步效果。
  - **手动 WAV 兜底**：当离线使用或第三方配音网站触发人机验证时，可直接选本地 WAV 文件完成自动对齐或手动偏移无损注音。
- **抗错配与漂移校验**  
  动态搜索对齐区间（无 30 秒硬封顶），结合相关系数门槛、贴边检测、粗精一致性、分段漂移离群剔除与有效音频覆盖率校验，避免错配静默产出。
- **本地 Web 工作台（单条 / 整目录批量）**  
  仅监听本机 `127.0.0.1`，通过 Windows 原生文件框选取本地路径，**大体积视频绝不经浏览器上传**；整目录扫描支持大疆分段自动分组（可一键拆分）与视频/日志全局最优配对；支持完成后一键在 Gyroflow 中打开或定位至资源管理器。
- **素材安全保护**  
  绝不覆盖原始素材；解析后的 IMU 数据按文件指纹缓存于本地 `.cache/`，同一视频反复调试秒级读取。

---

## 环境要求

当前主要面向 **Windows 10 / 11**：

1. **Python 3**（建议 3.10+，需包含标准库 `tkinter`）
2. **Python 依赖**：`numpy`、`playwright`
3. **本机浏览器**：已安装 **Microsoft Edge** 或 **Google Chrome**（代码直接调用本机浏览器，无需额外执行 `playwright install` 下载内核）
4. **FFmpeg / ffprobe**：已加入系统 `PATH`，或通过 WinGet 安装（程序会自动检索 WinGet 安装目录）
5. **Gyroflow**：已安装桌面版 `Gyroflow.exe`（默认自动查找 `PATH`、`D:\Gyroflow\`、`C:\Program Files\Gyroflow\`、`%LOCALAPPDATA%\Gyroflow\` 等路径）

---

## 快速开始

### 1. 克隆仓库并安装依赖

```powershell
git clone https://github.com/LBocai666/FPVAudioMux.git
cd FPVAudioMux
pip install numpy playwright
```

### 2. 启动本地工作台

**方式一：使用 PowerShell 启动器（推荐）**  
自动检测是否已有运行中的实例、寻找可用端口（默认 `18765` 起），就绪后自动打开浏览器：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\launch.ps1
```

**方式二：直接运行 Python 服务**

```powershell
python server.py
# 或指定端口：
python server.py 18765
```

启动后在浏览器访问终端打印的 `http://127.0.0.1:<port>` 即可。关闭控制台窗口即可停止服务。

---

## 使用说明

1. **选择机型音效预设**：在工作台顶部选择对应的穿越机尺寸（`2–3.5 寸涵道机`、`65–75 mm 小圈机`、`4–5 寸花飞机`）。
2. **单条处理 / 整目录批量**：
   - **单条模式**：选择单个或多个连续分段的大疆原片 + 对应的 `.bbl` / `.log`（或本地 `.wav`），选择配音路线后启动。
   - **整目录批量**：选中存放原片与日志的文件夹，自动忽略空 `.bbl`、眼镜 DVR 和已含音轨的视频，自动聚合 4 GB 分段并完成全局最优配对，勾选确认后批量执行。
3. **查看输出文件**（生成在原素材同级子目录下，绝不改动原片）：
   - `output_video/`
     - `*_bbl_audio.mp4` — 黑匣子模式输出
     - `*_log_audio.mp4` — 遥控日志模式输出
     - `*_wav_audio.mp4` — 手动 WAV 兜底模式输出
   - `output_audio/` — 自动抓回的原始未裁切 WAV（便于离线复查或二次合成；手动 WAV 模式不会重复拷贝、也不创建空目录）

### Gyroflow 裁切（Trim）导出建议

生成的无损带声母版可直接拖入（或在完成后点击按钮一键唤起）**Gyroflow** 做防抖与导出：

| 使用场景 | 推荐导出设置 | 说明 |
| :--- | :--- | :--- |
| 进剪辑软件二次精剪（全程无损） | `.mov` + `PCM (s16le)` | 选段裁切音画精度可达 `0.01 ms` |
| 直接发布 / 微信手机播放 | `.mp4` + `AAC` | 全平台兼容，选段精度 `0.01 ms` |
| 整段不裁切快速导出 | `.mp4` + `Copy` | 整段零误差；**局部裁切（Trim）时避免用 `Copy`**，ALAC 帧打包粒度会造成数十毫秒边界偏差 |

---

## 项目结构

```text
FPVAudioMux/
├── align_and_mux.py   # 核心引擎：Gyroflow IMU 导出与缓存、3D 互相关对齐、MP4 盒级 ALAC 注入与 >4GB 分段合并
├── web_fetcher.py     # Playwright 无头抓音模块（Audio Studio / FPVSound）及 WAV 体检校验
├── server.py          # 本机 HTTP 服务（127.0.0.1）、原生文件框、目录扫描分组配对与任务调度
├── launch.ps1         # Windows PowerShell 启动脚本（端口检测、去重并自动拉起浏览器）
└── web/
    └── index.html     # 本地 Web 控制台前端
```

---

## 常见问题

- **为什么 Windows 自带老播放器打开输出视频没声音？**  
  为了在 MP4 容器内保持完全无损且兼容 Gyroflow，注音采用 **ALAC**（Apple Lossless）编码。在 Gyroflow、达芬奇、Premiere、剪映、VLC、PotPlayer 中均可正常播放与处理；经 Gyroflow 导出为 AAC 或 PCM 后全平台通吃。
- **抓音时提示触发人机验证 / 安全校验怎么办？**  
  本工具严格遵循合规边界，不会绕过任何网站的人机验证。遇到验证时会自动中止并提示，请手动在浏览器打开对应网站下载 WAV，再切换到工作台的 **「手动 WAV」** 模式完成本地自动对齐与无损合并。
- **提示找不到 Gyroflow 或 FFmpeg？**  
  请确认已安装对应软件；可将 `Gyroflow.exe`、`ffmpeg.exe`、`ffprobe.exe` 所在目录加入系统环境变量 `PATH`（或将 Gyroflow 放在默认检测目录之一）。

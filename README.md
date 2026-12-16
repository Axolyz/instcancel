# InstCancel

[English](https://github.com/Axolyz/instcancel/blob/main/README.en.md) · [下载发行版](https://github.com/Axolyz/instcancel/releases) · [PyPI](https://pypi.org/project/instcancel/) · [MIT](LICENSE)

**InstCancel 用同一首歌的伴奏版抵消原唱里的伴奏，提取以人声为主的音轨。** 它在本机 CPU 上运行，无需显卡或模型权重。

假设你有一张单曲里的两条音轨，第一条是带人声的正式版，第二条是同一编曲的 Instrumental 或 Off Vocal 版。把这两条交给 InstCancel，就能得到一条与原唱等长、时间轴不变的立体声 WAV。已有的字幕和剪辑点可以继续沿用。

## 为什么不直接把伴奏反相叠加？

哪怕两版只差半个采样点，或副歌中伴奏被压低了一点，直接相减也可能留下明显的鼓声和乐器声。InstCancel 先对齐两版，再从前奏、间奏等相似片段学习伴奏的音量和频响差异，跟踪这些差异随时间的变化，最后减去估计出的伴奏。

| 你手上的素材 | 建议 |
| --- | --- |
| 原唱和同版官方伴奏 | 直接运行，打开试听报告检查副歌和换气处 |
| TV 短版原唱和完整版伴奏 | 先把伴奏剪成相同的段落和时长 |
| 只有一条混音，或只有翻奏、现场版伴奏 | 缺少匹配参考，建议先用人声分离模型 |

**输出保留的是两版的差异。** 只在原唱里出现的和声、混响、乐器都可能留下，两版共有的和声也可能被消掉。如果目标是干净的独唱，可以把结果交给 PyMSS 等工具继续分离主唱、去混响和去和声。

## 快速开始

### Windows x64 免 Python 安装

下载 [instcancel-windows-x86_64.exe](https://github.com/Axolyz/instcancel/releases/download/v0.1.2/instcancel-windows-x86_64.exe)。程序未签名，运行前可用 `Get-FileHash .\instcancel-windows-x86_64.exe` 对照发行页的 SHA256SUMS。已安装 FFmpeg 且能在终端调用 ffmpeg 和 ffprobe 时可跳过第一行。

```powershell
winget install --id Gyan.FFmpeg -e
```

在 EXE 所在目录重新打开 PowerShell。把下面的文件名换成自己的路径，带空格的路径保留引号。

```powershell
ffmpeg -version
ffprobe -version
.\instcancel-windows-x86_64.exe "原唱.flac" "伴奏.flac" -o lead.wav --review
Start-Process .\lead.review\index.html
```

EXE 内置 Gum，优先使用 PATH 中的版本。用 `--gum-version` 查看版本。直接在终端运行 `.\instcancel-windows-x86_64.exe` 进入菜单。

### 各平台 Python 安装

需要 Python 3.11+、FFmpeg 和 ffprobe。macOS 可用 `brew install ffmpeg gum` 安装音频工具和可选的交互菜单。已安装 uv 时执行以下命令。也可在项目目录的 Python 虚拟环境中运行 `python -m pip install .`。

```sh
uv tool install instcancel
instcancel --version
instcancel mix.flac instrumental.flac -o residual.wav --review
```

打开 `residual.review/index.html` 试听。Python 版只在使用交互菜单时需要另装 Gum。

## 命令

```sh
instcancel mix.mp3 inst.mp3 --analyze --json
instcancel mix.mp3 inst.mp3 -o phase.wav
instcancel mix.mp3 inst.mp3 --side-guide 1 -o guided.wav --json
instcancel mix.mp3 inst.mp3 --profile-strength 0 -o local-only.wav
instcancel mix.mp3 inst.mp3 --max-offset-ms 50 --local-samples 4 --anchor-correlation 0.8 --analyze
instcancel mix.mp3 inst.mp3 -o suppressed.wav --mode aggressive --json
instcancel --batch pairs.json --json > report.json
```

- 默认 standard 输出保守反相，推荐作为后续 PyMSS 输入。aggressive 再压低伴奏主导的频段并收窄侧声道，可能损失气声、偏侧独唱或叠唱。两种模式都不会调用神经网络。
- 输出双声道 32 位浮点 WAV，峰值超过 0.97 时整体衰减。输出目录可自动创建，已有文件拒绝覆盖。Windows 在同一卷内重命名临时文件，Linux 和 macOS 需要支持硬链接的文件系统。
- 批次清单使用 JSON 数组，路径相对清单所在目录。每项顺序执行，音频读取或匹配失败时继续下一项。仅分析时不要求 output。

```json
[
  {"mix":"A.mp3","instrumental":"inst/A.mp3","output":"out/A.wav"},
  {"mix":"B.wav","instrumental":"inst/B.wav","output":"out/B.wav"}
]
```

## 拟合与复用

```sh
instcancel mix.wav inst.wav --config experiment.toml --save-fit fitted.json -o trial.wav
instcancel mix.wav inst.wav --load-fit fitted.json -o repeat.wav
instcancel mix.wav inst.wav --load-fit fitted.json --mode aggressive -o enhanced.wav
```

- [experiment.toml](experiment.toml) 是多时间尺度、分频和受限修正全开的对照配置。日常默认值保持不变。TOML 只接受示例中的顶层键，可只写需要修改的项。命令行优先，可用 `--no-multiscale`、`--no-multiband` 关闭配置项。配置可用于批次。
- 单曲导出可用 `--save-fit` 另存 `instcancel.fit/1` JSON。已有文件拒绝覆盖。文件包含设置、采样率、解码后两轨的 SHA-256、全局与局部对齐、M/S 复频响与可信度、动态增益。音频另存。无可用参考时 profile 为空，不产生增益曲线。
- `--load-fit` 对相同解码内容复用对齐、参考频响和增益曲线。可单独切换后处理或追加 `--review`，其余设置随拟合文件载入。改换歌曲或重编码后建议重新拟合。局部复系数、置信度和侧声道约束根据两轨重新计算，避免存储全曲每个时频点的复矩阵。
- 调参时复制 JSON 再编辑。`envelopes.broadband` 是每帧全频线性增益，`band_ratio` 仅在启用分频并建立参考时出现。第 i 帧中心时间为 i × 512 / 采样率秒。每行按低到高排列各频段相对全频的倍率。绝对增益为两者之积，须在 0.45–1.4 内。改动应平滑过渡。拟合描述两份音频之间的等效关系，无法唯一还原原始母带链。

## 常见问题

**两份母带音量不同，要先归一化吗？** 建议保留原始电平。程序从最多 48 个高相似窗口中选取频谱相似度 ≥0.97 的窗口，估计伴奏投影增益。至少 3 个窗口且占入选窗口的 75% 以上，在中位数 ±0.5 dB 内一致时，才考虑整轨校正。中位数偏离 0 dB 至少 1 dB、线性值在 0.25–4 之间且参考频响有效时，按中位数预标定伴奏。之后复频响和动态增益均相对于校正后的伴奏估计。关闭参考频响也会关闭基础标定。

**为什么副歌仍有伴奏？** 整轨标定处理持续的电平差。随人声变化的衰减由动态增益处理。建议依次对比默认、分频和侧声道引导的试听片段。削波和不同的母带处理可能留下无法完全抵消的成分。

**为什么拒绝处理？** 检查是否为同一录音、相同剪辑。确定只有固定微移时再调整上限。局部剪接、变速和长短版差异请先在上游解决。

**报告能直接分享吗？** JSON 和网页可能包含本机绝对路径，试听包还包含音频片段。分享前请移除私人信息，确认音频可以分发。

## 统一传递模型

[对齐与渲染](src/instcancel/engine.py) 把对齐后的原唱 X 和经过基础标定的伴奏 Y 交给 [系数估计](src/instcancel/transfer.py)。每个时频点与声道只有一个最终复系数 H。局部复估计、全频、分频和侧声道观测共享总和为 1 的非负权重。先固定全频增益 G，再表示分频偏差，避免增益尺度在两个参数间任意转移。侧声道观测仅约束 Mid。缺失证据的权重留给局部估计，参考频响接近零时仍可使用局部系数。

若开启受限修正，估计器用暂定系数的残差求 ΔH，再把修正合并到 H。渲染器只应用一次 `X − Y × H`。[aggressive](src/instcancel/enhance.py) 在相消后的频谱上单独处理。旧 `--second-pass` 仍可作为 `--refinement` 的兼容别名，JSON 保留旧字段。

## 诊断与试听

`--review` 在 WAV 旁新建同名的 `.review/` 目录。已有输出或诊断目录时会拒绝覆盖。Gum 选 custom，按空格勾选 review 和需要的算法，回车确认。也能在批处理时加 `--review`。仅对齐的 `--analyze` 没有分离结果，不能生成诊断包。

```sh
instcancel mix.wav inst.wav --multiband --review -o bands.wav
instcancel mix.wav inst.wav --multiscale --multiband --refinement 0.5 --review -o trial.wav
instcancel mix.wav inst.wav --review --lead-reference lead.wav -o measured.wav --json
```

打开 `index.html`。B 是本次设置，A 使用同一对齐结果和默认 standard。若本次就是默认算法，A 改用不带参考频响的局部估计。报告会额外跑一次对照。离线页面可切换原唱、整数对齐伴奏、A、B 和 A → B 连播。单轨切换保留时间位置，连播中间静音半秒。每组试听 WAV 使用同一安全增益，不单独归一化。保留同目录音频文件才能播放。

- 以一秒为单位在输出上独立计算非重叠 1024 点 FFT。对齐伴奏作为参考，按频点计算线性相关能量，减去独立信号下的随机相关期望并截断为非负。分频和瞬态指标分别按频段和伴奏频谱正向变化最大的约 20% 分析帧统计。每秒的数字保存在 `report.json` 的 `seconds`，总表使用有效窗口的中位数。
- 依据估计的相关残留绝对能量和瞬态残留选出最多五个互不重叠的 8 秒片段，每组有 `N-ab.wav` 和四条单独音轨。优先级用于安排复听，不能直接判断损伤。谱图和曲线共用时间轴，下拉框切换瞬态与分频曲线。
- `clean_depth_db` 只统计高相似窗口中频谱实部相关系数至少 0.97 的片段。它是近纯伴奏段整体电平降幅的估计。`anchor_depth_db` 范围更宽，可能含明显人声。`other_related_db` 仅统计其余可信片段，含间奏或人声。相关残留相对伴奏计量，数值越低通常代表共同信号越少，同音高的人声也可能被计入。
- `anchor_gain_iqr_db` 为高相似窗口各频段电平比的四分位距。移除增益按原唱减输出与伴奏的能量比估计。无有效数据时指标留空。所有输出分析先撤销峰值保护的整体增益。
- `other_change_db` 描述非相关分量变化。没有干声时只能据此提示风险。已知原始人声时使用 `--lead-reference`，批次项可单独填写 `lead_reference`。目标应与混音严格同轴、等长，且电平与混音中的人声一致。程序仅检查长度和非静音，不另作对齐或调音量。查看 `lead_sdr_db` 和 `lead_projection` 检查整体误差及人声投影系数。

## 三项可选修正

全部默认关闭，可单独使用或叠加。使用者决定启用哪些步骤。Gum 的 custom 对拟合修正和侧声道引导使用强度 1，其他强度用命令行指定。

| 选项 | 适合试用的情况 | 方法与限制 |
|---|---|---|
| `--multiscale` | 瞬态或快速响度起伏造成局部漏音 | 在 19 帧局部估计的基础上增加 5 帧、39 帧。44.1 kHz 下按帧步长约为 58、221、453 ms，共用 4096 点分析窗。相干性高才增加短窗或长窗权重，不能逆转毫秒级削波。 |
| `--multiband` | 副歌低、中、高频的衰减不同 | 基于参考频响，按约 130、350、900、2300、6000、12000 Hz 分界，可靠频点共同估算动态增益，限制为 0.45–1.4，按时间平滑并在频段中心间插值。局部复增益已有更低误差时减少替换。需要正的 `--profile-strength`，没有可靠参考时跳过，查 `multiband_used`。 |
| `--refinement 0.5` | 初始拟合仍有稳定、可重复的相关残留 | 强度 0–1。先算暂定系数的时频残差，再从前后各相隔 11 帧的独立 7 帧窗口估计残留，要求相位和当前帧支持相减。最多修正参考幅度的 12% 和预测方向残留的 50%，只做一次。曲首尾缺少双侧依据时跳过。不建议仅为降低电平而开启。 |

受控测试运行 `uv run python tests/benchmark_refine.py`，需要下方友蔵素材。比较三对分轨在 5 Hz 快速增益调制、中频独立衰减、参考不足（伴奏增益升至 1.26）与恒定增益条件下的已知人声重建误差，输出逐项 JSON Lines。

与 Git 基线 `8fb3069` 比较，12 组受控混音 × 5 种设置的 SDR（3 位小数）和人声投影（5 位小数）一致。《ぷりんアラモード》和《12345》默认输出逐采样一致，实验配置最大绝对采样差分别约 2.38×10⁻⁷ 与 1.79×10⁻⁷。两首实验版载入拟合文件重渲染均逐采样一致。目标是保持已有结果，以上数据不代表分离质量提升。

## 读诊断

`--json` 单首返回对象，批量返回同序数组。退出码 0 成功、1 文件或运行错误、2 参数或清单错误、3 时间轴或内容失配、130 用户取消。批量存在失配时优先返回 3，逐项看 status 和 error。

| 字段 | 含义 |
|---|---|
| offset_samples / offset_ms | 整数粗偏移，正值表示原曲 n 对应伴奏 n + offset_samples |
| fine_offset_samples | 加上分数采样修正后的偏移中位数，单位为采样点 |
| anchor_seconds | 高相似且频谱匹配可靠的窗口中心秒数，可能包含人声 |
| pooled_offset | 为真时使用高相似窗口估出的统一精偏移，为假时沿时间轴插值 |
| polarity | −1 表示伴奏在对齐后需先翻转极性 |
| drift_samples | 平滑后的局部延迟修正最大值与最小值之差，单位为采样点 |
| correlation / coverage | 按全局整数偏移对齐后，可信窗口绝对相关系数中位数、可信窗口占非静音分析窗口的比例 |
| weak_seconds | 匹配不可靠的窗口中心秒数，优先试听这些位置 |
| profile_strength / profile_used / profile_windows | 导出时的参考强度上限、是否建立了可用频响、参与频响估计的窗口数。仅分析时不计算 |
| side_guide / side_guided_frames / side_coverage | 侧声道引导强度上限、引导权重大于零的短时帧数及其占比。只在导出时报告，极弱的影响也计数 |
| reference_gain | 对伴奏应用的固定线性增益。1 表示未调整。旧版拟合文件缺少 profile.reference_gain 时按 1 重放 |
| level_change_db / peak_gain | 峰值保护前的整体 RMS 电平变化、写出时的线性增益。电平变化不能当作纯伴奏消除量 |

## 边界和处理方法

输入至少 2 秒。全局微移默认 ±50 ms，通过 `--max-offset-ms` 可设 0–1000 ms（含两端），设为 0 锁定整数粗偏移。既不自动剪辑也不变速。长短版、乐段重排、不同录音需先在上游处理。按秒检查非静音窗口的互相关、极性、分数采样延迟和突变。置信度不足时拒绝导出。重复段、稀疏或窄带信号仍可能误判。整首解码进内存，适合单曲，不建议直接处理长视频。

1. 每秒估计一次候选偏移，以相关性加权的中位数确定全局基准。额外 25 ms 搜索余量用于识别越界，越界结果不参与导出。
2. 锁定基准后，每秒按跨帧频谱相干性加权，四倍过采样定位相关峰，再拟合分数采样延迟。`--local-samples` 限制相对全局基准的偏移，默认 ±4 个采样点，允许 1–20。竞争峰落在范围外时，该窗口不会带动时间轴。
3. `--anchor-correlation` 默认 0.8，可设 0.5–1。通过相关与频谱检查的窗口常见于前奏、间奏和尾奏，无须手工标注。至少有三个这样的窗口且局部延迟稳定时，使用它们的加权中位数。检测到漂移或没有足够高相似窗口时，对可靠估计做中值平滑和插值。持续内部失配、强冲突或明显延迟突变会中止导出。建议先检查弱匹配时间点，再决定是否在上游修剪。

4. 粗对齐投票不足四分之一时，要求至少九成窗口在同一偏移附近通过更严格的宽带频谱复核，且峰值中位数达到 0.2。局部冲突、极性和跳变保护继续生效。
5. 在全曲高相似窗口中均匀选最多 48 个，按中央和侧声道分别估计复频响。有至少 6 个频谱相关性达到 0.95 的窗口时优先用这些窗口。每个频段至少要有 3 个一致性足够高的估计，再按离散度和有效覆盖率降权。无可靠参考时自动回退到原有局部算法。
6. 在每个短时帧，从仍能可靠匹配的频段估计宽带增益，跟踪人声进入时伴奏电平的变化。对局部估计不确定的频段，用参考频响补充。共同信号弱、预期伴奏比混音响或参考片段本身不够相似时减少补偿。此方法不能还原母带压缩器的全部非线性处理。

`--profile-strength` 控制参考频响的最大权重。默认 1 仍受上述置信度限制，0 关闭参考频响、保留相同的对齐流程。比较时使用同一段 WAV、相同模式和不同输出文件名。若声像或音色在段间变化，可比较 0、0.5 和 1。勿用整体电平降低量判断主唱损伤。

见 [算法实现](src/instcancel/engine.py)。工具只覆盖预处理步骤。验证时六首同版歌曲自动检出的整数偏移与实验记录一致，TV 版原唱配完整版伴奏被拒绝，外部剪接并校正后可处理。

## 可选的侧声道引导

`--side-guide` 范围 0–1，默认 0。Gum 的 standard 保留原算法，guided 对应 standard 加 `--side-guide 1`，local 对应 standard 加 `--profile-strength 0`。这两个快捷选项只在交互菜单中使用。命令行可以将侧声道引导与 standard 或 aggressive 组合。引导依赖参考频响，显式将参考强度设为 0 时须同时关闭引导。找不到稳定频响时自动回退。

适合主唱居中、伴奏有足够立体声信息、左右同步压低的歌曲。用侧声道与参考伴奏的短时投影估计衰减，再检查侧声道误差、中央声道泄漏以及中央声道中可匹配频段的衰减。仅在多帧证据支持联动时修正中央声道的伴奏估计。独立左右压缩、偏侧和声、立体声宽度变化都可能破坏假设。建议先用 standard，起音或换气处仍有伴奏起伏时再用 guided 对比。引导只估计相对衰减，无法复原真实压缩器参数。

`uv run python tests/benchmark_side.py` 需要下方友蔵素材。用三组分轨各构造八种条件，比较默认值与引导强度 1。按中间 12 秒已知目标人声计算重建 SDR。人声电平驱动的联动衰减提高 3.86–6.53 dB，平滑联动提高 8.33–9.32 dB。固定增益、窄声场和仅改变侧声道的样本均未触发。其余条件包含人声偏侧、单侧延迟叠唱模拟和左右独立增益。测试是受控混音，无法据此推断发行版提升幅度。

## 本机回归样本

音乐来自魔王魂（森田交一）。从各曲页面取完整版通常版与カラオケ版，保留原始 MP3 文件名。音频和生成报告仅存于被 Git 忽略的 `local/`，从其他机器复现时将六个文件放在该目录。运行 `instcancel --batch tests/maou.json --analyze --json`，逐项检查结果，预期批次退出码为 0。

| 来源 | 44.1 kHz 双声道 | 当前默认参数实测 |
|---|---|---|
| [Burning Heart](https://maou.audio/08_burning_heart/) | 160 kbps | 0 ms，可信窗口占 97.44%。旧版在约 56 秒起出现相邻拍竞争峰并拒绝处理 |
| [シャイニングスター](https://maou.audio/14_shining_star/) | 160 kbps | 0 ms，可信窗口占 99.64% |
| [12345](https://maou.audio/19_12345/) | 192 kbps | 0 ms，可信窗口占 99.16% |

`tests/test_audio.py` 在素材齐备时自动运行。另取后两首的 40–60 秒，人为将伴奏偏移 +441.34、−120.25 和 +0.48 个采样点，检查 25 和 500 ms 两档。按窗口计算相对注入量的绝对误差，包含原始版本差异。+441.34 的误差中位数分别约 0.0068 和 0.0013 个采样点。

以上是时间轴匹配结果。两版均为有损编码，没有独立干声参考，无法用覆盖率判断人声保真度。

### 友蔵保管庫与可重复的混音对照

[友蔵保管庫](https://tomozo-music.net/) 的原始 MP3 放在 `local/tomozo/`，均为 44.1 kHz 双声道、320 kbps。下表按混音、伴奏、人声的顺序列出文件名，扩展名均为 .mp3。运行 `instcancel --batch tests/tomozo.json --analyze --json`，预期部分拒绝，退出码 3。这些是当前版本的行为记录，拒绝原因需要结合原音进一步判断。

| 来源 | 文件 | 默认结果 |
|---|---|---|
| [アカシックレコード](https://tomozo-music.net/vocaioid/akashic-records/) | m94, m95, m96 | 通过，回退到局部算法 |
| [君へ](https://tomozo-music.net/vocaioid/you/) | r4, r5, r6 | 162.5 秒附近冲突，伴奏含和声 |
| [ルピナス](https://tomozo-music.net/collaboration/lupinu/) | hm1, hm2 | 通过，使用频响参考 |
| [Comet](https://tomozo-music.net/vocaioid/a-page-gone-by/) | r14, r15 | 通过，回退到局部算法 |
| [過ぎ去った１ページ](https://tomozo-music.net/vocaioid/a-page-gone-by/) | m39, m40 | 0.5 秒附近冲突 |
| [君のすべてが正しい？](https://tomozo-music.net/collaboration/answer/) | ut7, ut8 | 通过，使用频响参考 |
| [本の旅人 原版](https://tomozo-music.net/collaboration/tears/) | flyme8, flyme9 | 超过全局偏移上限 |
| [本の旅人 Club Remix](https://tomozo-music.net/collaboration/tears/) | flyme10, flyme11 | 共同信号不足 |

运行 `uv run python tests/benchmark.py` 可复现 12 组有真实人声参考的对照。人声版与正式混音时长不同，因此另取 3 组伴奏和独立人声，每组构造原增益、均衡与起伏、动态压低、分段增益 4 种情形。用中间 12 秒的已知人声做目标，消除输出峰值保护增益后计算 20 log10(RMS(目标) / RMS(目标 − 提取结果))。局部算法与频响参考的中位数分别为 19.05 和 27.68 dB。lead_projection 是输出在目标方向上的投影系数，接近 1 时整体增益接近原人声。该实验没有直接测得发行版的伴奏残留。

## 安装和开发

Python 3.11+、uv、FFmpeg（含 ffprobe）。macOS 可用 Homebrew 安装 ffmpeg 和 gum。Gum 是独立可执行文件，运行 InstCancel 不需要 Go 编译器。

```sh
uv sync --locked --python 3.12
uv tool install --editable . --python 3.12
uv run python -m unittest discover -s tests -v
uv run ruff check src tests
```

可编辑安装直接引用本项目。移动目录后需重装，卸载用 `uv tool uninstall instcancel`。

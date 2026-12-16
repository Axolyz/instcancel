---
type: cli
summary: 用时间轴已对齐的伴奏做高精度反相抵消，输出保持原曲时间轴的 WAV。
tags: [audio, dsp, gum, cli]
---

# InstCancel

适用于已有原唱和对应伴奏的歌曲预处理。工具只调整伴奏，原曲决定帧数和采样率。先在终端运行 `instcancel`，依次选原唱、伴奏、模式、微移上限和输出路径。交互界面需要 Gum，命令行可单独使用。

## 命令

```sh
instcancel mix.mp3 inst.mp3 --analyze --json
instcancel mix.mp3 inst.mp3 -o phase.wav
instcancel mix.mp3 inst.mp3 --max-offset-ms 50 --local-samples 4 --anchor-correlation 0.8 --analyze
instcancel mix.mp3 inst.mp3 -o suppressed.wav --mode aggressive --json
instcancel --batch pairs.json --json > report.json
```

- 默认 standard 输出保守反相，推荐作为后续 PyMSS 输入。aggressive 再压低伴奏主导的频段并收窄侧声道，可能损失气声、偏侧独唱或叠唱。两种模式都不会调用神经网络。
- 输出双声道 32 位浮点 WAV，峰值超过 0.97 时整体衰减。输出目录可自动创建，已有文件拒绝覆盖。写入用同目录临时文件和硬链接，目标文件系统需要支持硬链接。
- 批次清单使用 JSON 数组，路径相对清单所在目录。每项顺序执行，音频读取或匹配失败时继续下一项。仅分析时不要求 output。

```json
[
  {"mix":"A.mp3","instrumental":"inst/A.mp3","output":"out/A.wav"},
  {"mix":"B.wav","instrumental":"inst/B.wav","output":"out/B.wav"}
]
```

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
| level_change_db / peak_gain | 峰值保护前的整体 RMS 电平变化、写出时的线性增益。电平变化不能当作纯伴奏消除量 |

## 边界和处理方法

输入至少 2 秒。全局微移默认 ±50 ms，通过 `--max-offset-ms` 可设 0–1000 ms（含两端），设为 0 锁定整数粗偏移。既不自动剪辑也不变速。长短版、乐段重排、不同录音需先在上游处理。按秒检查非静音窗口的互相关、极性、分数采样延迟和突变。置信度不足时拒绝导出。重复段、稀疏或窄带信号仍可能误判。整首解码进内存，适合单曲，不建议直接处理长视频。

1. 每秒估计一次候选偏移，以相关性加权的中位数确定全局基准。额外 25 ms 搜索余量用于识别越界，越界结果不参与导出。
2. 锁定基准后，每秒按跨帧频谱相干性加权，四倍过采样定位相关峰，再拟合分数采样延迟。`--local-samples` 限制相对全局基准的偏移，默认 ±4 个采样点，允许 1–20。竞争峰落在范围外时，该窗口不会带动时间轴。
3. `--anchor-correlation` 默认 0.8，可设 0.5–1。通过相关与频谱检查的窗口常见于前奏、间奏和尾奏，无须手工标注。至少有三个这样的窗口且局部延迟稳定时，使用它们的加权中位数。检测到漂移或没有足够高相似窗口时，对可靠估计做中值平滑和插值。持续内部失配、强冲突或明显延迟突变会中止导出。建议先检查弱匹配时间点，再决定是否在上游修剪。

按时频窗分别在中央和侧声道估算复增益，降低非共同信号的权重。见 [算法实现](src/instcancel/engine.py) 和 [绫乃七首的实验记录](../ayano/Vocal-Separation.md)。工具只覆盖预处理步骤。验证时六首同版歌曲自动检出的整数偏移与实验记录一致，TV 版原唱配完整版伴奏被拒绝，外部剪接并校正后可处理。

## 本机回归样本

音乐来自魔王魂（森田交一）。从各曲页面取完整版通常版与カラオケ版，保留原始 MP3 文件名。音频和生成报告仅存于被 Git 忽略的 `local/`，从其他机器复现时将六个文件放在该目录。运行 `instcancel --batch tests/maou.json --analyze --json`，逐项检查结果，预期批次退出码为 0。

| 来源 | 44.1 kHz 双声道 | 当前默认参数实测 |
|---|---|---|
| [Burning Heart](https://maou.audio/08_burning_heart/) | 160 kbps | 0 ms，可信窗口占 97.44%。旧版在约 56 秒起出现相邻拍竞争峰并拒绝处理 |
| [シャイニングスター](https://maou.audio/14_shining_star/) | 160 kbps | 0 ms，可信窗口占 99.64% |
| [12345](https://maou.audio/19_12345/) | 192 kbps | 0 ms，可信窗口占 99.16% |

`tests/test_audio.py` 在素材齐备时自动运行。另取后两首的 40–60 秒，人为将伴奏偏移 +441.34、−120.25 和 +0.48 个采样点，检查 25 和 500 ms 两档。按窗口计算相对注入量的绝对误差，包含原始版本差异。+441.34 的误差中位数分别约 0.0068 和 0.0013 个采样点。

以上是时间轴匹配结果。两版均为有损编码，没有独立干声参考，无法用覆盖率判断人声保真度。

## 安装和开发

Python 3.11+、uv、FFmpeg（含 ffprobe）。macOS 可用 Homebrew 安装 ffmpeg 和 gum。Gum 是独立可执行文件，运行 InstCancel 不需要 Go 编译器。

```sh
uv sync --locked --python 3.12
uv tool install --editable . --python 3.12
uv run python -m unittest discover -s tests -v
uv run ruff check src tests
```

可编辑安装直接引用本项目。移动目录后需重装，卸载用 `uv tool uninstall instcancel`。

---
type: cli
summary: 用时间轴已对齐的伴奏做高精度反相抵消，输出保持原曲时间轴的 WAV。
tags: [audio, dsp, gum, cli]
---

# InstCancel

从同一录音、同一剪辑的混音和伴奏中提取差异。固定原唱时间轴，依次估计微移、基础增益、复频响和动态增益。可导出拟合参数、离线试听报告和与原唱等长的立体声浮点 WAV。异版剪辑及长距离偏移需上游处理。

- [English](README.md) · [中文使用说明、算法和验证记录](README.zh-CN.md)
- Python 3.11+、FFmpeg 和 ffprobe。Windows EXE 内置 Python 和 Gum，其他安装方式无参数交互另需 Gum。
- 在项目目录运行 `uv run instcancel mix.wav inst.wav --review -o lead.wav`。
- `uv run python -m unittest discover -s tests -v` 运行回归。音频和私有报告仅放在忽略的 `local/` 目录。

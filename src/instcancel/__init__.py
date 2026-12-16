"""Instrumental-guided cancellation for already aligned pairs."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def interactive():
    if not shutil.which("gum"):
        raise ValueError("交互模式需要 Gum (brew install gum)，也可直接指定两个文件")

    def pick(*args):
        p = subprocess.run(
            ["gum", *args], check=False, stdout=subprocess.PIPE, text=True
        )
        if p.returncode or not p.stdout.strip():
            raise KeyboardInterrupt
        return p.stdout.rstrip("\n")

    print("InstCancel · 选择原唱文件", file=sys.stderr)
    mix = Path(pick("file", str(Path.cwd()))).resolve()
    print("选择对应的伴奏文件", file=sys.stderr)
    inst = pick("file", str(mix.parent))
    mode = pick(
        "choose",
        "standard · 保守反相",
        "custom · 自选算法与 A/B 诊断包",
        "guided · 侧声道引导（实验性，适合联动压缩）",
        "local · 仅局部估计（关闭参考频响）",
        "aggressive · 加强频谱抑制",
        "analyze · 仅检查对齐",
    ).split()[0]
    limit = pick("input", "--prompt", "最大微移 (0–1000 ms) › ", "--value", "50")
    args = [str(mix), inst, "--max-offset-ms", limit]
    if mode == "analyze":
        return args + ["--analyze"]
    if mode == "custom":
        selected = pick(
            "choose",
            "--no-limit",
            "--header",
            "空格多选，回车确认",
            "review · 诊断与 A/B 试听",
            "multiscale · 多时间尺度",
            "multiband · 分频动态补偿",
            "second-pass · 受限二次抵消",
            "side-guide · 侧声道引导",
            "aggressive · 加强抑制",
        )
        mode = "standard"
        for choice in selected.splitlines():
            key = choice.split()[0]
            if key == "aggressive":
                mode = key
            else:
                args.append("--" + key)
                if key in ("second-pass", "side-guide"):
                    args.append("1")
    dest = pick(
        "input",
        "--prompt",
        "输出 WAV › ",
        "--value",
        str(mix.with_name(mix.stem + "." + mode + ".wav")),
    )
    if mode == "guided":
        return args + ["--side-guide", "1", "-o", dest]
    if mode == "local":
        return args + ["--profile-strength", "0", "-o", dest]
    return args + ["--mode", mode, "-o", dest]


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def parser():
    p = Parser(
        allow_abbrev=False,
        description="已对轴的原唱与伴奏 → 自适应反相 WAV。无参数时启动 Gum。",
    )
    p.add_argument("mix", nargs="?")
    p.add_argument("instrumental", nargs="?")
    p.add_argument("-o", "--output", help="输出 WAV，默认拒绝覆盖")
    p.add_argument("--mode", choices=["standard", "aggressive"], default="standard")
    p.add_argument(
        "--max-offset-ms",
        type=float,
        default=50,
        help="允许的微移，0–1000 ms，默认 50 ms",
    )
    p.add_argument(
        "--local-samples",
        type=int,
        default=4,
        help="局部精对齐半径，1–20 个采样点，默认 4",
    )
    p.add_argument(
        "--anchor-correlation",
        type=float,
        default=0.8,
        help="高相似窗口相关阈值，0.5–1，默认 0.8",
    )
    p.add_argument(
        "--profile-strength",
        type=float,
        default=1.0,
        help="参考频响混合强度，0–1，默认 1。0 使用原局部算法",
    )
    p.add_argument(
        "--side-guide",
        type=float,
        default=0.0,
        help="实验性侧声道引导，适合联动压缩。强度 0–1，默认 0，依赖参考频响",
    )
    p.add_argument(
        "--multiscale", action="store_true", help="同时用短、中、长窗口估计局部匹配"
    )
    p.add_argument(
        "--multiband", action="store_true", help="分频动态补偿，依赖参考频响"
    )
    p.add_argument(
        "--second-pass", type=float, default=0.0, help="残留二次抵消强度，0–1，默认 0"
    )
    p.add_argument(
        "--review",
        action="store_true",
        help="另存同名 .review 目录，含诊断、频谱和 A/B 试听",
    )
    p.add_argument(
        "--lead-reference", help="与混音严格同轴、同电平的目标人声，用于 --review"
    )
    p.add_argument("--analyze", action="store_true", help="只分析，不写 WAV")
    p.add_argument(
        "--batch", type=Path, help="JSON 数组，每项包含 mix、instrumental、output"
    )
    p.add_argument("--json", action="store_true", help="标准输出只写 JSON")
    return p


def jobs(opt):
    if opt.analyze and opt.review:
        raise ValueError("--review 需要导出音频，不能与 --analyze 同用")
    if opt.lead_reference and (opt.batch or not opt.review):
        raise ValueError(
            "--lead-reference 需要单曲 --review，批量请在清单中填写 lead_reference"
        )
    if opt.analyze and opt.output:
        raise ValueError("--analyze 不写文件，请移除 -o")
    if opt.batch:
        if opt.mix or opt.output:
            raise ValueError("--batch 不能与单文件参数混用")
        items = json.loads(opt.batch.read_text(encoding="utf-8"))
        if not isinstance(items, list) or not items:
            raise ValueError("批次必须是非空数组")
        base = opt.batch.resolve().parent
    else:
        items = [vars(opt)]
        base = Path.cwd()
    result = []
    for row in items:
        if not isinstance(row, dict):
            raise TypeError("批次项必须是对象")
        paths = []
        for key in (
            ["mix", "instrumental"]
            if opt.analyze
            else ["mix", "instrumental", "output"]
        ):
            name = row.get(key)
            if not isinstance(name, str) or not name:
                raise ValueError(f"缺少 {key}")
            paths.append(base / Path(name).expanduser())
        if opt.review and row.get("lead_reference") is not None:
            if not isinstance(row["lead_reference"], str) or not row["lead_reference"]:
                raise ValueError("lead_reference 需要文件路径")
            paths.append(base / Path(row["lead_reference"]).expanduser())
        result.append(paths)
    return result


def process(opt, paths):
    import numpy as np
    from scipy.io.wavfile import write

    from .engine import Mismatch, align, cancel, decode

    mix, inst = paths[:2]
    info = {"mix": str(mix), "instrumental": str(inst)}
    try:
        if mix.samefile(inst):
            raise ValueError("原唱和伴奏是同一文件")
        if not opt.analyze:
            dest = paths[2]
            if dest.suffix.lower() != ".wav":
                raise ValueError("输出必须为 WAV")
            if os.path.lexists(dest):
                raise FileExistsError(f"输出已存在 {dest}")
            folder = dest.with_suffix(".review")
            if opt.review and os.path.lexists(folder):
                raise FileExistsError(f"诊断目录已存在 {folder}")
        a, rate = decode(mix)
        lead = None
        if len(paths) == 4:
            lead, _ = decode(paths[3], rate)
            if lead.shape != a.shape or not np.any(lead):
                raise ValueError("参考人声必须非静音且与混音等长")
            info["lead_reference"] = str(paths[3])
        b, _ = decode(inst, rate)
        match = align(
            a, b, rate, opt.max_offset_ms, opt.local_samples, opt.anchor_correlation
        )
        info.update(
            status="ok",
            sample_rate=rate,
            frames=len(a),
            offset_samples=match.offset,
            offset_ms=round(1000 * match.offset / rate, 5),
            polarity=match.polarity,
            drift_samples=round(float(np.ptp(match.delays)), 4),
            correlation=round(match.correlation, 4),
            coverage=round(match.coverage, 4),
            weak_seconds=match.weak,
            anchor_seconds=match.anchors,
            pooled_offset=match.pooled,
            fine_offset_samples=round(float(match.offset - np.median(match.delays)), 6),
        )
        if opt.analyze:
            return info

        def progress(r):
            if sys.stderr.isatty() and not opt.json:
                print(
                    f"\r{mix.name}  {r:4.0%}",
                    end="\n" if r == 1 else "",
                    file=sys.stderr,
                    flush=True,
                )

        out, gain = cancel(
            a,
            b,
            rate,
            match,
            opt.mode == "aggressive",
            progress,
            profile_strength=opt.profile_strength,
            side_guide=opt.side_guide,
            multiscale=opt.multiscale,
            multiband=opt.multiband,
            second_pass=opt.second_pass,
            diagnostics=info,
        )
        dest.parent.mkdir(parents=True, exist_ok=True)
        info.update(
            output=str(dest),
            mode=opt.mode,
            peak_gain=gain,
            level_change_db=round(
                float(
                    10
                    * np.log10(
                        (np.mean(out**2) + 1e-14) / (gain**2 * np.mean(a**2) + 1e-14)
                    )
                ),
                3,
            ),
        )
        if opt.review:
            from .review import review

            variant = (
                opt.multiscale
                or opt.multiband
                or opt.side_guide
                or opt.second_pass
                or opt.profile_strength != 1
                or opt.mode != "standard"
            )
            info["baseline"] = "standard" if variant else "local"
            baseline, g = cancel(
                a, b, rate, match, profile_strength=1.0 if variant else 0.0
            )
            baseline /= g
        with tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".wav") as tmp:
            write(tmp, rate, out)
            tmp.flush()
            if opt.review:
                folder.mkdir()
                try:
                    summary = review(
                        folder, a, b, rate, match, baseline, out / gain, info, lead
                    )
                    os.link(tmp.name, dest)
                except BaseException:
                    shutil.rmtree(folder, ignore_errors=True)
                    raise
                info.update(review=str(folder / "index.html"), quality=summary)
            else:
                os.link(tmp.name, dest)
    except Mismatch as e:
        info.update(status="mismatch", error=str(e))
    except (OSError, TypeError, ValueError) as e:
        info.update(status="error", error=str(e))
    return info


def emit(result, as_json):
    if as_json:
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    else:
        for r in result if isinstance(result, list) else [result]:
            if r["status"] != "ok":
                print(r.get("mix", ""), r["error"], file=sys.stderr)
            else:
                print(
                    f"{r['mix']}   偏移 {r['offset_ms']:+.3f} ms   极性 {r['polarity']:+d}   漂移 {r['drift_samples']:.2f} 帧   相关 {r['correlation']:.2f}   覆盖 {r['coverage']:.0%}   高相似窗口 {len(r['anchor_seconds'])}"
                )
                if r["weak_seconds"]:
                    print("低置信窗口中心（秒）", *r["weak_seconds"])
                if "output" in r:
                    if "review" in r:
                        print(f"诊断与试听 {r['review']}")
                    if r["profile_strength"] and not r["profile_used"]:
                        print("高相似片段不足或频响不稳定，已用局部估计")
                    if r["side_guide"]:
                        print(
                            f"侧声道引导生效 {r['side_guided_frames']} 帧（{r['side_coverage']:.1%}）"
                        )
                    print(
                        f"整体电平变化 {r['level_change_db']:+.2f} dB · 已写入 {r['output']}"
                    )


def main():
    args = sys.argv[1:]
    p = parser()
    try:
        if not args:
            if not (sys.stdin.isatty() and sys.stdout.isatty()):
                p.print_help(sys.stderr)
                return 2
            args = interactive()
        opt = p.parse_args(args)
        if not 0 <= opt.max_offset_ms <= 1000:
            raise ValueError("微移上限范围为 0–1000 ms")
        if not 1 <= opt.local_samples <= 20:
            raise ValueError("局部微移范围为 1–20 个采样点")
        if not 0.5 <= opt.anchor_correlation <= 1:
            raise ValueError("高相似窗口相关阈值为 0.5–1")
        if not 0 <= opt.profile_strength <= 1:
            raise ValueError("频响参考强度范围为 0–1")
        if not 0 <= opt.side_guide <= 1:
            raise ValueError("侧声道引导强度范围为 0–1")
        if opt.side_guide and not opt.profile_strength:
            raise ValueError("侧声道引导需要 --profile-strength 大于 0")
        if not 0 <= opt.second_pass <= 1:
            raise ValueError("二次抵消强度范围为 0–1")
        if opt.multiband and not opt.profile_strength:
            raise ValueError("分频补偿需要 --profile-strength 大于 0")
        results = [process(opt, pair) for pair in jobs(opt)]
        emit(results if opt.batch else results[0], opt.json)
        codes = {"ok": 0, "mismatch": 3, "error": 1}
        return max(codes[r["status"]] for r in results)
    except (OSError, TypeError, ValueError) as e:
        emit({"status": "error", "error": str(e)}, "--json" in args)
        return 2
    except KeyboardInterrupt:
        return 130

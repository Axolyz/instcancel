"""Instrumental-guided cancellation for already aligned pairs."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path


def gum_path():
    external = shutil.which("gum")
    if external:
        return external
    if getattr(sys, "frozen", False):
        bundled = Path(sys._MEIPASS) / "tools" / "gum.exe"
        if bundled.is_file():
            return str(bundled)
    raise ValueError(
        "交互模式需要 Gum (winget install charmbracelet.gum / brew install gum)，也可直接指定两个文件"
    )


def interactive():
    gum = gum_path()

    def pick(*args):
        p = subprocess.run(
            [gum, *args], check=False, stdout=subprocess.PIPE, encoding="utf-8"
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
            "refinement · 受限拟合修正",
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
                if key in ("refinement", "side-guide"):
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
        description="Cancel a matching instrumental from a mix. Run without arguments for Gum. / 已对轴的原唱与伴奏 → 自适应反相 WAV。无参数时启动 Gum。",
    )
    p.add_argument(
        "--version", action="version", version=f"InstCancel {version('instcancel')}"
    )
    p.add_argument(
        "--config",
        type=Path,
        help="TOML defaults, overridden by CLI flags / TOML 参数，命令行优先",
    )
    p.add_argument(
        "--save-fit", type=Path, help="Save fit JSON (one pair) / 单曲保存拟合参数 JSON"
    )
    p.add_argument(
        "--load-fit",
        type=Path,
        help="Replay fit JSON on the same pair / 复用同一对音频的拟合 JSON",
    )
    p.add_argument("mix", nargs="?")
    p.add_argument("instrumental", nargs="?")
    p.add_argument("-o", "--output", help="New output WAV / 输出 WAV，默认拒绝覆盖")
    p.add_argument(
        "--mode",
        choices=["standard", "aggressive"],
        default="standard",
        help="Conservative cancellation or extra suppression / 保守反相或加强抑制",
    )
    p.add_argument(
        "--max-offset-ms",
        type=float,
        default=50,
        help="Offset limit in ms (0–1000, default 50) / 允许的微移，0–1000 ms，默认 50 ms",
    )
    p.add_argument(
        "--local-samples",
        type=int,
        default=4,
        help="Local radius in samples (1–20, default 4) / 局部精对齐半径，1–20 个采样点，默认 4",
    )
    p.add_argument(
        "--anchor-correlation",
        type=float,
        default=0.8,
        help="Anchor threshold (0.5–1, default 0.8) / 高相似窗口相关阈值，0.5–1，默认 0.8",
    )
    p.add_argument(
        "--profile-strength",
        type=float,
        default=1.0,
        help="Reference strength (0–1, default 1, zero for local only) / 参考频响混合强度，0–1，默认 1。0 使用原局部算法",
    )
    p.add_argument(
        "--side-guide",
        type=float,
        default=0.0,
        help="Side guidance for linked compression (0–1, default 0) / 实验性侧声道引导，适合联动压缩。强度 0–1，默认 0，依赖参考频响",
    )
    p.add_argument(
        "--multiscale",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Combine short and long local windows / 同时用短、中、长窗口估计局部匹配",
    )
    p.add_argument(
        "--multiband",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Track band gains using the reference / 分频动态补偿，依赖参考频响",
    )
    p.add_argument(
        "--refinement",
        type=float,
        default=0.0,
        help="Bounded refinement (0–1, default 0) / 受限拟合修正强度，0–1，默认 0",
    )
    p.add_argument(
        "--second-pass",
        dest="refinement",
        type=float,
        help=argparse.SUPPRESS,
        default=argparse.SUPPRESS,
    )
    p.add_argument(
        "--review",
        action="store_true",
        help="Write an offline A/B review folder / 另存同名 .review 目录，含诊断、频谱和 A/B 试听",
    )
    p.add_argument(
        "--lead-reference",
        help="Time- and level-matched target vocal for --review / 与混音严格同轴、同电平的目标人声，用于 --review",
    )
    p.add_argument(
        "--analyze", action="store_true", help="Check alignment only / 只分析，不写 WAV"
    )
    p.add_argument(
        "--batch",
        type=Path,
        help="JSON array of jobs / JSON 数组，每项包含 mix、instrumental、output",
    )
    p.add_argument(
        "--json", action="store_true", help="Emit JSON on stdout / 标准输出只写 JSON"
    )
    return p


PARAM_TYPES = {
    "mode": str,
    "max_offset_ms": float,
    "local_samples": int,
    "anchor_correlation": float,
    "multiband": bool,
    "multiscale": bool,
    "refinement": float,
    "side_guide": float,
    "profile_strength": float,
}


def settings(opt):
    return {key: getattr(opt, key) for key in PARAM_TYPES}


def parse(p, args):
    opt = p.parse_args(args)
    opt.snapshot = None
    if (opt.load_fit or opt.save_fit) and (opt.batch or opt.analyze):
        raise ValueError("保存和复用拟合参数需要单曲 WAV 输出")
    if opt.load_fit and (opt.config or opt.save_fit):
        raise ValueError("--load-fit 已包含设置，请勿同时指定 --config 或 --save-fit")
    if opt.config or opt.load_fit:
        if opt.load_fit:
            from .fit import read_settings

            opt.snapshot = json.loads(opt.load_fit.read_text(encoding="utf8"))
            values = read_settings(opt.snapshot)
            if set(values) != set(PARAM_TYPES):
                raise ValueError("拟合文件设置不完整或版本不兼容")
        else:
            values = tomllib.loads(opt.config.read_text(encoding="utf8"))
        for key, v in values.items():
            ty = PARAM_TYPES.get(key)
            if ty is None or not (type(v) is ty or (ty is float and type(v) is int)):
                raise ValueError(f"未知参数或类型错误 {key}")
            if key == "mode" and v not in ("standard", "aggressive"):
                raise ValueError("mode 仅支持 standard 或 aggressive")
        p.set_defaults(**values)
        opt = p.parse_args(args, namespace=argparse.Namespace(snapshot=opt.snapshot))
        if opt.load_fit and any(
            getattr(opt, key) != value for key, value in values.items() if key != "mode"
        ):
            raise ValueError("命令行参数与已保存的拟合设置冲突")
    return opt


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


@contextmanager
def staged(dest):
    with tempfile.TemporaryDirectory(dir=dest.parent) as folder:
        path = Path(folder) / "output"
        with path.open("w+b") as stream:
            yield stream


def publish(stream, dest):
    stream.close()
    # Windows rename fails if the target exists, including on exFAT.
    if os.name == "nt":
        os.rename(stream.name, dest)
    else:
        os.link(stream.name, dest)


def process(opt, paths):
    import numpy as np
    from scipy.io.wavfile import write

    from .engine import Mismatch, align, cancel, decode
    from .fit import Fit

    mix, inst = paths[:2]
    info = {"mix": str(mix), "instrumental": str(inst)}
    try:
        if mix.samefile(inst):
            raise ValueError("原唱和伴奏是同一文件")
        if not opt.analyze:
            dest = paths[2]
            if opt.save_fit:
                if opt.save_fit.suffix.lower() != ".json":
                    raise ValueError("--save-fit 需要 .json 路径")
                if os.path.lexists(opt.save_fit):
                    raise FileExistsError(f"拟合文件已存在 {opt.save_fit}")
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
        if opt.load_fit:
            fit, match = Fit.load(opt.snapshot, a, b, rate)
            info["loaded_fit"] = str(opt.load_fit)
        else:
            fit = Fit() if opt.save_fit else None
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
            second_pass=opt.refinement,
            fit=fit,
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
                or opt.refinement
                or opt.profile_strength != 1
                or opt.mode != "standard"
            )
            info["baseline"] = "standard" if variant else "local"
            baseline, g = cancel(
                a, b, rate, match, profile_strength=1.0 if variant else 0.0
            )
            baseline /= g
        with staged(dest) as tmp:
            write(tmp, rate, out)
            tmp.flush()
            made_review = made_fit = False
            try:
                if opt.review:
                    folder.mkdir()
                    made_review = True
                    summary = review(
                        folder, a, b, rate, match, baseline, out / gain, info, lead
                    )
                    info.update(review=str(folder / "index.html"), quality=summary)
                if opt.save_fit:
                    path = opt.save_fit
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with staged(path) as saved:
                        saved.write(fit.encode(a, b, rate, match, settings(opt)))
                        saved.flush()
                        publish(saved, path)
                        made_fit = True
                        info["saved_fit"] = str(path)
                publish(tmp, dest)
            except BaseException:
                if made_fit:
                    opt.save_fit.unlink(missing_ok=True)
                if made_review:
                    shutil.rmtree(folder, ignore_errors=True)
                raise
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
                    if "saved_fit" in r:
                        print("拟合参数", r["saved_fit"])
                    if "review" in r:
                        print(f"诊断与试听 {r['review']}")
                    if r["reference_gain"] != 1:
                        print(f"伴奏基础增益 ×{r['reference_gain']:.4f}")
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
    if sys.platform == "win32" and sys.stdout is not None:
        sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    p = parser()
    try:
        if args == ["--gum-version"]:
            return subprocess.call([gum_path(), "--version"])
        if not args:
            if not (sys.stdin.isatty() and sys.stdout.isatty()):
                p.print_help(sys.stderr)
                return 2
            args = interactive()
        opt = parse(p, args)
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
        if not 0 <= opt.refinement <= 1:
            raise ValueError("拟合修正强度范围为 0–1")
        if opt.multiband and not opt.profile_strength:
            raise ValueError("分频补偿需要 --profile-strength 大于 0")
        pairs = jobs(opt)
        for binary in ("ffmpeg", "ffprobe"):
            if not shutil.which(binary):
                raise FileNotFoundError(
                    f"{binary} missing from PATH. Install FFmpeg / 请安装 FFmpeg 并加入 PATH"
                )
        results = [process(opt, pair) for pair in pairs]
        emit(results if opt.batch else results[0], opt.json)
        codes = {"ok": 0, "mismatch": 3, "error": 1}
        return max(codes[r["status"]] for r in results)
    except (OSError, TypeError, ValueError) as e:
        emit({"status": "error", "error": str(e)}, "--json" in args)
        return 2
    except KeyboardInterrupt:
        return 130

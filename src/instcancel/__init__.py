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
        "aggressive · 加强频谱抑制",
        "analyze · 仅检查对齐",
    ).split()[0]
    limit = pick("input", "--prompt", "最大微移 (0–1000 ms) › ", "--value", "500")
    args = [str(mix), inst, "--max-offset-ms", limit]
    if mode == "analyze":
        return args + ["--analyze"]
    dest = pick(
        "input",
        "--prompt",
        "输出 WAV › ",
        "--value",
        str(mix.with_name(mix.stem + "." + mode + ".wav")),
    )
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
        default=500,
        help="允许的微移，0–1000 ms，默认 500 ms",
    )
    p.add_argument("--analyze", action="store_true", help="只分析，不写 WAV")
    p.add_argument(
        "--batch", type=Path, help="JSON 数组，每项包含 mix、instrumental、output"
    )
    p.add_argument("--json", action="store_true", help="标准输出只写 JSON")
    return p


def jobs(opt):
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
        a, rate = decode(mix)
        b, _ = decode(inst, rate)
        match = align(a, b, rate, opt.max_offset_ms)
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

        out, gain = cancel(a, b, rate, match, opt.mode == "aggressive", progress)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".wav") as tmp:
            write(tmp, rate, out)
            tmp.flush()
            os.link(tmp.name, dest)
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
                    f"{r['mix']}   偏移 {r['offset_ms']:+.3f} ms   极性 {r['polarity']:+d}   漂移 {r['drift_samples']:.2f} 帧   相关 {r['correlation']:.2f}   覆盖 {r['coverage']:.0%}"
                )
                if r["weak_seconds"]:
                    print("低置信窗口中心（秒）", *r["weak_seconds"])
                if "output" in r:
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
        results = [process(opt, pair) for pair in jobs(opt)]
        emit(results if opt.batch else results[0], opt.json)
        codes = {"ok": 0, "mismatch": 3, "error": 1}
        return max(codes[r["status"]] for r in results)
    except (OSError, TypeError, ValueError) as e:
        emit({"status": "error", "error": str(e)}, "--json" in args)
        return 2
    except KeyboardInterrupt:
        return 130

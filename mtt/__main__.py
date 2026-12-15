"""本地命令行入口。"""

import argparse
from pathlib import Path

import cv2

from .pipeline import analyze_video, demo


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m mtt", description="MTT 乒乓球动作分析")
    commands = parser.add_subparsers(dest="command", required=True)
    example = commands.add_parser("demo", help="运行合成演示")
    example.add_argument("--out", type=Path, default=Path("out_demo"))
    analyze = commands.add_parser("analyze", help="分析本地视频")
    analyze.add_argument("video", type=Path)
    analyze.add_argument("--out", type=Path, default=Path("out"))
    refs = analyze.add_mutually_exclusive_group()
    refs.add_argument("--ref", type=Path, help="参考视频")
    refs.add_argument("--template", choices=("auto", "forehand", "backhand"), default="auto")
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            report = demo(args.out)
        else:
            report = analyze_video(args.video, args.out, args.ref, template=args.template)
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        parser.exit(1, f"分析失败：{exc}\n")
    print(f"共 {report.frame_count} 帧，检测到 {len(report.strokes)} 拍。")
    for key in ("notice", "reference_notice"):
        if key in report.metadata:
            print(report.metadata[key])
    for path in report.output_files.values():
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

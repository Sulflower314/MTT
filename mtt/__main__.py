"""本地命令行入口。"""

import argparse
from pathlib import Path

import cv2

from .pipeline import analyze_video, demo
from .models import ComputeConfig
from .ball import TableConfig, ball_backend_names
from .reporting import overview


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m mtt", description="MTT 乒乓球动作分析")
    commands = parser.add_subparsers(dest="command", required=True)
    example = commands.add_parser("demo", help="运行合成演示")
    example.add_argument("--out", type=Path, default=Path("out_demo"))
    analyze = commands.add_parser("analyze", help="分析本地视频")
    analyze.add_argument("video", type=Path)
    analyze.add_argument("--out", type=Path, default=Path("out"))
    analyze.add_argument("--compute-mode", choices=("cpu", "gpu", "api", "hybrid"), default="cpu")
    analyze.add_argument("--gpu-weights", help="本地姿态权重，默认优先 models/yolo11l-pose.pt")
    analyze.add_argument("--pose-imgsz", type=int, default=ComputeConfig.pose_imgsz)
    analyze.add_argument("--pose-conf", type=float, default=ComputeConfig.pose_conf)
    analyze.add_argument("--ball-imgsz", type=int, default=ComputeConfig.ball_imgsz)
    analyze.add_argument("--ball-conf", type=float, default=ComputeConfig.ball_conf)
    analyze.add_argument("--ball-device", choices=("auto", "cpu", "gpu"), default="auto")
    analyze.add_argument("--max-players", type=int, default=ComputeConfig.max_players)
    analyze.add_argument("--preview-ids", help="按首帧候选编号锁人，用逗号分隔")
    analyze.add_argument("--court-roi", type=float, nargs=4, metavar=("X1", "Y1", "X2", "Y2"),
                         help="台面左上、右下像素坐标")
    analyze.add_argument("--smooth-landmarks", action=argparse.BooleanOptionalAction, default=True)
    analyze.add_argument("--refine-pose", action=argparse.BooleanOptionalAction, default=False)
    analyze.add_argument("--ball-roi-zoom", action=argparse.BooleanOptionalAction, default=True)
    analyze.add_argument("--batch-size", type=int, default=16, help="批处理帧数，1 到 64")
    analyze.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True)
    analyze.add_argument("--pipeline", action=argparse.BooleanOptionalAction, default=True)
    analyze.add_argument("--ball-backend", choices=("auto", *ball_backend_names()), default="auto")
    analyze.add_argument("--ball-weights", help="本地 YOLO 检测或 TrackNet 权重")
    analyze.add_argument("--pose-device", choices=("auto", "cpu", "gpu"), default="auto")
    analyze.add_argument("--api-coach", action=argparse.BooleanOptionalAction, default=True)
    analyze.add_argument("--api-base-url", default=ComputeConfig.api_base_url)
    analyze.add_argument("--api-model", default=ComputeConfig.api_model)
    analyze.add_argument("--api-key-env", default=ComputeConfig.api_key_env, help="密钥所在的环境变量名")
    analyze.add_argument("--net-x", type=float, help="球网中心横坐标 px")
    analyze.add_argument("--net-top-y", type=float, help="网顶纵坐标 px")
    analyze.add_argument("--table-y", type=float, help="台面纵坐标 px")
    analyze.add_argument("--table-length-px", type=float, help="球台在画面中的长度 px")
    for command in (example, analyze):
        command.add_argument("--players", default="all", help="all 或以逗号分隔的球员编号")
        command.add_argument("--track-ball", action=argparse.BooleanOptionalAction, default=True)
        command.add_argument("--reid", action=argparse.BooleanOptionalAction, default=False)
    refs = analyze.add_mutually_exclusive_group()
    refs.add_argument("--ref", type=Path, help="参考视频")
    refs.add_argument("--template", choices=("auto", "forehand", "backhand"), default="auto")
    args = parser.parse_args(argv)
    options = dict(target_players=args.players, enable_reid=args.reid, track_ball=args.track_ball)
    try:
        if args.command == "demo":
            report = demo(args.out, **options)
        else:
            config = ComputeConfig(mode=args.compute_mode, pose_device=args.pose_device,
                                   ball_device=args.ball_device, pose_imgsz=args.pose_imgsz,
                                   pose_conf=args.pose_conf, ball_imgsz=args.ball_imgsz, ball_conf=args.ball_conf,
                                   smooth_landmarks=args.smooth_landmarks, refine_pose=args.refine_pose,
                                   max_players=args.max_players, ball_roi_zoom=args.ball_roi_zoom,
                                   court_roi=tuple(args.court_roi) if args.court_roi else None,
                                   preview_ids=tuple(map(int, args.preview_ids.split(","))) if args.preview_ids else (),
                                   batch_size=args.batch_size, use_fp16=args.fp16, use_pipeline=args.pipeline,
                                   ball_backend=args.ball_backend, ball_weights=args.ball_weights,
                                   gpu_weights=args.gpu_weights, enable_api_coach=args.api_coach,
                                   api_base_url=args.api_base_url, api_model=args.api_model,
                                   api_key_env=args.api_key_env)
            table = TableConfig(args.net_x, args.net_top_y, args.table_y, args.table_length_px)
            report = analyze_video(args.video, args.out, args.ref, template=args.template,
                                   compute_config=config, table=table, **options)
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        parser.exit(1, f"分析失败：{exc}\n")
    print(f"共 {report.frame_count} 帧，检测到 {sum(len(p.strokes) for p in report.players)} 拍。")
    for line in overview(report):
        print(line)
    for player in report.players or [report]:
        if report.players:
            print(f"{player.player_id} 号球员 · {len(player.strokes)} 拍 · {player.output_files['csv']}")
        for key in ("notice", "reference_notice", "coach_notice"):
            if key in player.metadata:
                print(player.metadata[key])
    for path in report.output_files.values():
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

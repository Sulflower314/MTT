"""本地命令行入口。"""

import argparse
import sys
import webbrowser
from pathlib import Path

import cv2

from .pipeline import analyze_video, demo
from .models import ApiProviderConfig, ClipConfig, ComputeConfig, ProgressUpdate, default_compute_mode
from .ball import TableConfig, ball_backend_names
from .reporting import clip_overview, overview, rally_table, scene_table


def _clip_arguments(command, skip_mode):
    command.add_argument("--start", help="原片起点，秒或 MM:SS")
    command.add_argument("--end", help="原片终点（不包含），秒或 MM:SS")
    command.add_argument("--preview-time", help="原片预览时刻，秒或 MM:SS")
    command.add_argument("--skip-mode", choices=("off", "smart", "fast"), default=skip_mode)
    command.add_argument("--auto-skip", action=argparse.BooleanOptionalAction,
                         help="开启自动跳过（off 时改用 smart），或强制关闭")
    command.add_argument("--export-mode", choices=("compact", "full"), default="compact")
    command.add_argument("--scene-mode", choices=("all_valid", "primary_only"), default="all_valid")
    command.add_argument("--detect-scenes", action=argparse.BooleanOptionalAction, default=True)
    command.add_argument("--preset", choices=("doubles_training", "match", "solo_multiball"),
                         default="doubles_training")
    command.add_argument("--rallies", help="只选择这些回合编号，用逗号分隔")
    command.add_argument("--crop", help="分析画布裁剪区域 x1,y1,x2,y2（原片像素）")


def _clip_config(args):
    times = {}
    for key, value in (("start_sec", args.start), ("end_sec", args.end),
                       ("preview_sec", args.preview_time)):
        if value is not None:
            from .rally import parse_timecode

            times[key] = parse_timecode(value)
    skip_mode = args.skip_mode
    if args.auto_skip is False:
        skip_mode = "off"
    elif args.auto_skip and skip_mode == "off":
        skip_mode = "smart"
    values = dict(**times, skip_mode=skip_mode, export_mode=args.export_mode,
                  scene_mode=args.scene_mode, preset=args.preset, detect_scene_cuts=args.detect_scenes,
                  selected_rallies=tuple(map(int, args.rallies.split(","))) if args.rallies is not None else None)
    if getattr(args, "crop", None):
        raw = args.crop.replace("，", ",").split(",")
        if len(raw) != 4:
            raise ValueError("--crop 须为 x1,y1,x2,y2")
        values["crop_rect"] = tuple(int(round(float(item))) for item in raw)
    allowed = set(ClipConfig.__dataclass_fields__)
    return ClipConfig(**{key: value for key, value in values.items() if key in allowed})


def _polygon_arg(value, name):
    if not value:
        return None
    chunks = value.replace("；", ";").split(";")
    if len(chunks) != 4:
        raise ValueError(f"{name} 须为四个点，格式 x1,y1;x2,y2;x3,y3;x4,y4")
    result = []
    for chunk in chunks:
        values = chunk.replace("，", ",").split(",")
        if len(values) != 2:
            raise ValueError(f"{name} 的每个点须为 x,y")
        result.append((float(values[0]), float(values[1])))
    return result


def _print_scan(result, config):
    span = config.frame_span(result.video)
    print(f"{result.video.width} × {result.video.height} · {result.video.fps:.2f} FPS")
    summary = dict(start_sec=span.start_frame / result.video.fps, end_sec=span.end_frame / result.video.fps,
                   kept_ratio=result.kept_ratio, skipped_idle_sec=result.skipped_idle_sec,
                   skip_mode=config.skip_mode, export_mode=config.export_mode,
                   scene_mode=config.scene_mode, preset=config.preset)
    for line in clip_overview(summary):
        print(line)
    print(f"推荐预览：原片第 {result.recommended_preview_frame} 帧（{result.recommended_preview_sec:.3f} 秒）")
    for warning in result.warnings:
        print(warning)
    for title, rows in (("机位", scene_table(result.scenes, result.rallies)), ("回合", rally_table(result.rallies))):
        if rows:
            print(title)
            print(" | ".join(rows[0]))
            for row in rows:
                print(" | ".join(row.values()))


def _terminal_progress(update: ProgressUpdate):
    """Print progress on stderr so existing stdout output stays compatible."""
    percent = max(0.0, min(100.0, float(update.percent)))
    message = update.message or update.stage
    details = f"{update.current}/{update.total}" if update.total else ""
    if update.fps:
        details += f" · {update.fps:.1f} FPS"
    if update.eta_sec is not None:
        details += f" · ETA {max(0.0, update.eta_sec):.1f}s"
    text = f"\r{percent:6.2f}% {update.stage} {message} {details}".rstrip()
    print(text, file=sys.stderr, end="", flush=True)
    if percent >= 100.0:
        print(file=sys.stderr, flush=True)


def _run_web(args):
    try:
        import uvicorn
        from .web.server import app
    except ImportError as exc:
        raise RuntimeError(f"Web 服务依赖不可用: {exc}") from exc
    url = f"http://{args.host}:{args.port}"
    if args.open_browser:
        webbrowser.open(url)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m mtt", description="MTT 乒乓球动作分析")
    commands = parser.add_subparsers(dest="command", required=True)
    example = commands.add_parser("demo", help="运行合成演示")
    example.add_argument("--out", type=Path, default=Path("out_demo"))
    scan = commands.add_parser("scan", help="扫描时间范围内的机位与回合")
    scan.add_argument("video", type=Path)
    _clip_arguments(scan, "smart")
    analyze = commands.add_parser("analyze", help="分析本地视频")
    analyze.add_argument("video", type=Path)
    _clip_arguments(analyze, "off")
    analyze.add_argument("--out", type=Path, default=Path("out"))
    analyze.add_argument("--compute-mode", choices=("cpu", "gpu", "api", "hybrid"), default=None)
    analyze.add_argument("--progress", action=argparse.BooleanOptionalAction, default=False,
                         help="在终端 stderr 显示 0%% 到 100%% 进度")
    analyze.add_argument("--gpu-weights", help="本地姿态权重，默认优先 models/yolo11l-pose.pt")
    analyze.add_argument("--pose-imgsz", type=int, default=ComputeConfig.pose_imgsz)
    analyze.add_argument("--pose-conf", type=float, default=ComputeConfig.pose_conf)
    analyze.add_argument("--ball-imgsz", type=int, default=ComputeConfig.ball_imgsz)
    analyze.add_argument("--ball-conf", type=float, default=ComputeConfig.ball_conf)
    analyze.add_argument("--ball-device", choices=("auto", "cpu", "gpu"), default="auto")
    analyze.add_argument("--max-players", type=int, default=ComputeConfig.max_players)
    analyze.add_argument("--preview-ids", help="按预览画面候选编号锁人，用逗号分隔")
    analyze.add_argument("--court-roi", type=float, nargs=4, metavar=("X1", "Y1", "X2", "Y2"),
                         help="台面左上、右下像素坐标")
    analyze.add_argument("--table-polygon", help="球台有序四点，格式 x1,y1;x2,y2;x3,y3;x4,y4")
    analyze.add_argument("--net-polygon", help="球网有序四点，格式 x1,y1;x2,y2;x3,y3;x4,y4")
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
    analyze.add_argument("--api-provider", choices=("openai", "sub2api", "deepseek", "custom"), default="openai")
    analyze.add_argument("--api-base-url", default="", help="覆盖提供商预设的 API Base URL")
    analyze.add_argument("--api-model", default="", help="覆盖提供商预设的模型")
    analyze.add_argument("--api-key-env", default="", help="密钥所在的环境变量名，默认使用提供商预设")
    analyze.add_argument("--api-calibrate", action=argparse.BooleanOptionalAction, default=False,
                         help="启用 API 台桌与球员标定")
    analyze.add_argument("--api-strokes", action=argparse.BooleanOptionalAction, default=False,
                         help="启用 API 逐拍技术精判")
    analyze.add_argument("--net-x", type=float, help="球网中心横坐标 px")
    analyze.add_argument("--net-top-y", type=float, help="网顶纵坐标 px")
    analyze.add_argument("--table-y", type=float, help="台面纵坐标 px")
    analyze.add_argument("--table-length-px", type=float, help="球台在画面中的长度 px")
    for command in (example, analyze):
        command.add_argument("--players", default="all", help="all 或以逗号分隔的球员编号")
        command.add_argument("--track-ball", action=argparse.BooleanOptionalAction, default=True)
        command.add_argument("--reid", action=argparse.BooleanOptionalAction, default=False)
    web = commands.add_parser("web", help="启动 Starlette Web 服务")
    web.add_argument("--host", default="127.0.0.1")
    web.add_argument("--port", type=int, default=8765)
    web.add_argument("--open-browser", action=argparse.BooleanOptionalAction, default=False)
    refs = analyze.add_mutually_exclusive_group()
    refs.add_argument("--ref", type=Path, help="参考视频")
    refs.add_argument("--template", choices=("auto", "forehand", "backhand"), default="auto")
    args = parser.parse_args(argv)
    if args.command == "web":
        try:
            return _run_web(args)
        except (OSError, RuntimeError, ValueError) as exc:
            parser.exit(1, f"Web 服务启动失败: {exc}\n")
    if args.command == "scan":
        from .rally import scan_video_segments

        try:
            clip = _clip_config(args)
            _print_scan(scan_video_segments(args.video, clip_config=clip), clip)
        except (OSError, ValueError, RuntimeError, cv2.error) as exc:
            parser.exit(1, f"扫描失败：{exc}\n")
        return 0

    options = dict(target_players=args.players, enable_reid=args.reid, track_ball=args.track_ball)
    try:
        if args.command == "demo":
            callback = _terminal_progress if getattr(args, "progress", False) else None
            report = demo(args.out, progress_callback=callback, **options) if callback else demo(args.out, **options)
        else:
            provider = ApiProviderConfig(provider=args.api_provider, base_url=args.api_base_url,
                                         model=args.api_model, api_key_env=args.api_key_env)
            auto_mode = args.compute_mode is None
            # Keep the legacy CLI backend deterministic when the mode is
            # implicit.  The selected mode remains hybrid on CUDA systems,
            # while an explicit --pose-device gpu opts into GPU inference.
            pose_device = args.pose_device
            if auto_mode and pose_device == "auto":
                pose_device = "cpu"
            config = ComputeConfig(mode=args.compute_mode or default_compute_mode(), pose_device=pose_device,
                                   ball_device=args.ball_device, pose_imgsz=args.pose_imgsz,
                                   pose_conf=args.pose_conf, ball_imgsz=args.ball_imgsz, ball_conf=args.ball_conf,
                                   smooth_landmarks=args.smooth_landmarks, refine_pose=args.refine_pose,
                                   max_players=args.max_players, ball_roi_zoom=args.ball_roi_zoom,
                                   court_roi=tuple(args.court_roi) if args.court_roi else None,
                                   preview_ids=tuple(map(int, args.preview_ids.split(","))) if args.preview_ids else (),
                                   batch_size=args.batch_size, use_fp16=args.fp16, use_pipeline=args.pipeline,
                                   ball_backend=args.ball_backend, ball_weights=args.ball_weights,
                                   gpu_weights=args.gpu_weights, enable_api_coach=args.api_coach,
                                   api_provider=provider, enable_api_calibration=args.api_calibrate,
                                   enable_api_stroke_refiner=args.api_strokes)
            table = TableConfig(args.net_x, args.net_top_y, args.table_y, args.table_length_px)
            callback = _terminal_progress if args.progress else None
            kwargs = dict(compute_config=config, table=table, clip_config=_clip_config(args), **options)
            table_polygon = _polygon_arg(args.table_polygon, "--table-polygon")
            net_polygon = _polygon_arg(args.net_polygon, "--net-polygon")
            if table_polygon is not None:
                kwargs["table_polygon"] = table_polygon
            if net_polygon is not None:
                kwargs["net_polygon"] = net_polygon
            if callback:
                kwargs["progress_callback"] = callback
            report = analyze_video(args.video, args.out, args.ref, template=args.template, **kwargs)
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

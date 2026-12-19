"""Starlette application for MTT Web Studio."""

from __future__ import annotations

import math
import mimetypes
import os
import uuid
from pathlib import Path
from typing import Any

import cv2
from starlette.applications import Starlette
from starlette.background import BackgroundTask
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from .. import calibrate_scene, default_compute_mode, preview_players, probe_api_provider, probe_video, read_frame_at
from .. import court as local_court
from ..models import ApiProviderConfig, ClipConfig, ComputeConfig, FrameSpan, api_key_scope, dataclass_to_dict
from ..video import draw_court
from ..gpu_monitor import query_gpu_status
from .jobs import JobManager, _json_safe, _safe_config, _safe_table


def _quad_value(value: Any, name: str) -> tuple[int, ...] | None:
    if value is None:
        return None
    if isinstance(value, str):
        value = value.replace("，", ",").split(",")
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(f"{name} 必须包含 4 个数字")
    if any(isinstance(item, bool) for item in value):
        raise ValueError(f"{name} 坐标必须为有限整数")
    numbers = tuple(float(item) for item in value)
    if any(not math.isfinite(number) or not number.is_integer() for number in numbers):
        raise ValueError(f"{name} 坐标必须为整数")
    return tuple(int(number) for number in numbers)


def _polygon_value(value: Any, name: str) -> list[tuple[float, float]] | None:
    if value is None or (isinstance(value, (list, tuple)) and len(value) == 0):
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(f"{name} 必须包含 4 个点")
    result = []
    for point in value:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError(f"{name} 的点必须是 [x, y]")
        if isinstance(point[0], bool) or isinstance(point[1], bool):
            raise ValueError(f"{name} 坐标必须为有限数字")
        x, y = float(point[0]), float(point[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(f"{name} 坐标必须为有限数字")
        result.append((x, y))
    return result


def _finite_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _validated_poly_list(value: Any) -> list[list[float]] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    pts: list[list[float]] = []
    for point in value:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            return None
        x, y = _finite_float(point[0]), _finite_float(point[1])
        if x is None or y is None:
            return None
        pts.append([x, y])
    try:
        local_court.validate_polygon(pts)
    except ValueError:
        return None
    return pts


def _finite_posts(value: Any) -> list[list[float]] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    pts: list[list[float]] = []
    for point in value:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            return None
        x, y = _finite_float(point[0]), _finite_float(point[1])
        if x is None or y is None:
            return None
        pts.append([x, y])
    return pts


def _ensure_court_polygons(court_data: dict[str, Any] | None) -> None:
    """确保 court JSON 始终包含有限且非退化的有序 4 点 table_polygon 与 4 点 net_polygon。"""
    if not isinstance(court_data, dict):
        return
    width = _finite_float(court_data.get("width")) or 0.0
    height = _finite_float(court_data.get("height")) or 0.0
    w_arg = width if width > 0 else None
    h_arg = height if height > 0 else None

    table_poly = _validated_poly_list(court_data.get("table_polygon"))
    if table_poly is None:
        bbox = court_data.get("table_bbox")
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            coords = [_finite_float(v) for v in bbox]
            if all(v is not None for v in coords):
                x1, y1, x2, y2 = coords  # type: ignore[misc]
                table_poly = _validated_poly_list([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
        if table_poly is None and width > 0 and height > 0:
            x1, y1, x2, y2 = 0.20 * width, 0.54 * height, 0.80 * width, 0.66 * height
            table_poly = _validated_poly_list([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
        if table_poly is None:
            table_poly = []
    court_data["table_polygon"] = table_poly

    net_poly = _validated_poly_list(court_data.get("net_polygon"))
    if net_poly is None:
        posts = _finite_posts(court_data.get("net_posts")) or _finite_posts(court_data.get("net_line"))
        if posts is None:
            nx = _finite_float(court_data.get("net_x"))
            ny = _finite_float(court_data.get("net_top_y"))
            if nx is None and len(table_poly) == 4:
                nx = sum(p[0] for p in table_poly) / 4.0
            if ny is None and len(table_poly) == 4:
                ny = min(p[1] for p in table_poly) - 12.0
            if nx is not None and ny is not None:
                posts = [[nx, ny], [nx, ny]]
        table_y = _finite_float(court_data.get("table_y"))
        if table_y is None:
            bbox = court_data.get("table_bbox")
            if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                by1, by2 = _finite_float(bbox[1]), _finite_float(bbox[3])
                if by1 is not None and by2 is not None:
                    table_y = 0.5 * (by1 + by2)
            if table_y is None and len(table_poly) == 4:
                table_y = sum(p[1] for p in table_poly) / 4.0
            elif table_y is None and height > 0:
                table_y = 0.60 * height
        if posts is not None and table_y is not None:
            generated = local_court._net_polygon_from_posts(posts, table_y, width=w_arg, height=h_arg)
            net_poly = _validated_poly_list(generated)
        if net_poly is None and width > 0 and height > 0:
            default_posts = [[0.5 * width, 0.48 * height], [0.5 * width, 0.48 * height]]
            generated = local_court._net_polygon_from_posts(default_posts, 0.60 * height, width=w_arg, height=h_arg)
            net_poly = _validated_poly_list(generated)
        if net_poly is None:
            net_poly = []
    court_data["net_polygon"] = net_poly

    posts = _finite_posts(court_data.get("net_posts"))
    if posts is None:
        posts = [list(net_poly[0]), list(net_poly[1])] if len(net_poly) == 4 else []
    court_data["net_posts"] = posts
    court_data["net_line"] = [list(p) for p in posts] if len(posts) == 2 else None


def _uncrop_court_and_players(court_data: dict[str, Any] | None, players: list[dict[str, Any]],
                              crop_rect: tuple[int, ...] | None, width: int, height: int) -> None:
    if crop_rect is None:
        return
    from ..models import normalize_crop_rect

    norm = normalize_crop_rect(crop_rect, width, height)
    if norm is None:
        return
    cx1, cy1, _, _ = norm
    if court_data is not None:
        for key in ("table_polygon", "net_polygon", "net_posts", "net_line"):
            pts = court_data.get(key)
            if isinstance(pts, (list, tuple)):
                court_data[key] = [[float(p[0]) + cx1, float(p[1]) + cy1] for p in pts if len(p) >= 2]
        for key in ("table_bbox", "ball_envelope"):
            box = court_data.get(key)
            if isinstance(box, (list, tuple)) and len(box) == 4:
                court_data[key] = [float(box[0]) + cx1, float(box[1]) + cy1,
                                   float(box[2]) + cx1, float(box[3]) + cy1]
        zones = court_data.get("player_zones")
        if isinstance(zones, (list, tuple)):
            court_data["player_zones"] = [
                [float(z[0]) + cx1, float(z[1]) + cy1, float(z[2]) + cx1, float(z[3]) + cy1]
                for z in zones if isinstance(z, (list, tuple)) and len(z) == 4
            ]
        if court_data.get("net_x") is not None:
            court_data["net_x"] = float(court_data["net_x"]) + cx1
        for key in ("net_top_y", "table_y"):
            if court_data.get(key) is not None:
                court_data[key] = float(court_data[key]) + cy1
        court_data["width"] = int(width)
        court_data["height"] = int(height)
    for player in players:
        box = player.get("bbox")
        if isinstance(box, (list, tuple)) and len(box) == 4:
            player["bbox"] = [float(box[0]) + cx1, float(box[1]) + cy1,
                              float(box[2]) + cx1, float(box[3]) + cy1]


class MTTWeb:
    def __init__(self, output_root: str | Path = "out/web"):
        self.videos: dict[str, Path] = {}
        self.video_roles: dict[str, str] = {}
        self.previews: dict[str, Path] = {}
        self.jobs = JobManager(output_root)
        self.static_dir = Path(__file__).parent / "static"

    def register_video(self, path: str | Path, role: str = "source") -> dict[str, Any]:
        path = Path(path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        info = probe_video(path)
        video_id = "v_" + uuid.uuid4().hex[:12]
        self.videos[video_id] = path
        self.video_roles[video_id] = role
        return {"video_id": video_id, "filename": path.name, "width": info.width,
                "height": info.height, "fps": float(info.fps), "frame_count": info.frame_count,
                "duration_sec": float(info.duration_sec),
                "stream_url": f"/api/videos/{video_id}/stream"}

    @staticmethod
    def _range(path: Path, request: Request) -> Response:
        size = path.stat().st_size
        header = request.headers.get("range")
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if not header:
            return FileResponse(path, media_type=content_type, headers={"Accept-Ranges": "bytes"})
        if not header.lower().startswith("bytes=") or "," in header:
            return Response(status_code=416, headers={"Content-Range": f"bytes */{size}", "Accept-Ranges": "bytes"})
        spec = header[6:].strip()
        try:
            left, right = spec.split("-", 1)
            if not left:
                length = int(right)
                if length <= 0:
                    raise ValueError
                start, end = max(0, size - length), size - 1
            else:
                start = int(left)
                end = int(right) if right else size - 1
                if start < 0 or start >= size or end < start:
                    raise ValueError
                end = min(end, size - 1)
        except (ValueError, TypeError):
            return Response(status_code=416, headers={"Content-Range": f"bytes */{size}", "Accept-Ranges": "bytes"})
        length = end - start + 1

        def stream():
            with path.open("rb") as handle:
                handle.seek(start)
                left_bytes = length
                while left_bytes:
                    chunk = handle.read(min(1024 * 1024, left_bytes))
                    if not chunk:
                        break
                    left_bytes -= len(chunk)
                    yield chunk

        return StreamingResponse(stream(), status_code=206, media_type=content_type,
                                 headers={"Accept-Ranges": "bytes", "Content-Range": f"bytes {start}-{end}/{size}",
                                          "Content-Length": str(length)})

    async def index(self, request: Request) -> Response:
        path = self.static_dir / "index.html"
        if path.is_file():
            return FileResponse(path, media_type="text/html", headers={"Content-Type": "text/html; charset=utf-8"})
        return HTMLResponse("<!doctype html><html><body><h1>MTT Web Studio</h1></body></html>")

    async def static_file(self, request: Request) -> Response:
        relative = request.path_params["path"]
        root = self.static_dir.resolve()
        path = (root / relative).resolve()
        if root not in path.parents or not path.is_file():
            raise HTTPException(404, "静态文件不存在")
        return FileResponse(path)

    async def gpu(self, request: Request) -> Response:
        status = query_gpu_status()
        if not isinstance(status, dict):
            status = {}
        status.setdefault("cuda_available", bool(status.get("gpu", {}).get("available", False)))
        status.setdefault("recommended_mode", default_compute_mode())
        status.setdefault("nvenc_available", False)
        status.setdefault("ffmpeg_available", False)
        status.setdefault("gpu", {"available": False, "name": None, "gpu_util": 0.0,
                                  "encoder_util": 0.0, "decoder_util": 0.0, "memory_used_mb": 0.0,
                                  "memory_total_mb": 0.0, "power_w": 0.0, "power_limit_w": None,
                                  "temperature_c": None})
        return JSONResponse(status)

    async def api_probe(self, request: Request) -> Response:
        try:
            data = await request.json()
        except Exception:
            data = {}
        if not isinstance(data, dict):
            return JSONResponse({"error": "请求体必须为 JSON 对象"}, status_code=400)
        raw_provider = data.get("api_provider") or {}
        if not isinstance(raw_provider, dict):
            return JSONResponse({"error": "api_provider 格式无效"}, status_code=400)
        try:
            allowed = set(ApiProviderConfig.__dataclass_fields__)
            provider = ApiProviderConfig(**{k: v for k, v in raw_provider.items() if k in allowed})
        except (TypeError, ValueError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        api_key = str(data.get("api_key") or "")
        verify_vision = bool(data.get("verify_vision", False))
        with api_key_scope(api_key):
            result = probe_api_provider(provider, verify_vision=verify_vision)
        return JSONResponse(result)

    async def upload(self, request: Request) -> Response:
        form = await request.form()
        upload = form.get("file")
        if upload is None or not hasattr(upload, "filename"):
            return JSONResponse({"error": "file 字段必填"}, status_code=400)
        suffix = Path(upload.filename or "video.mp4").suffix or ".mp4"
        target = self.jobs.output_root / "uploads" / (uuid.uuid4().hex + suffix)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as handle:
            while True:
                chunk = await upload.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
        try:
            result = self.register_video(target, str(form.get("role", "source")))
        except Exception as exc:
            target.unlink(missing_ok=True)
            return JSONResponse({"error": str(exc)}, status_code=400)
        return JSONResponse(result)

    async def open_local(self, request: Request) -> Response:
        data = await request.json()
        try:
            result = self.register_video(data["path"], data.get("role", "source"))
        except (KeyError, FileNotFoundError, RuntimeError, ValueError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        return JSONResponse(result)

    def _video(self, video_id: str) -> Path:
        path = self.videos.get(video_id)
        if path is None:
            raise HTTPException(404, "视频不存在")
        return path

    async def stream(self, request: Request) -> Response:
        return self._range(self._video(request.path_params["video_id"]), request)

    async def frame(self, request: Request) -> Response:
        path = self._video(request.path_params["video_id"])
        try:
            frame = request.query_params.get("frame")
            image = read_frame_at(path, frame_index=int(frame) if frame is not None else None,
                                  time_sec=float(request.query_params["time_sec"]) if request.query_params.get("time_sec") else None)
            ok, encoded = cv2.imencode(".jpg", image)
            if not ok:
                raise RuntimeError("JPEG 编码失败")
            return Response(encoded.tobytes(), media_type="image/jpeg")
        except (ValueError, RuntimeError, cv2.error) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def preview_image(self, request: Request) -> Response:
        path = self.previews.get(request.path_params["name"])
        if path is None or not path.is_file():
            raise HTTPException(404, "预览不存在")
        return FileResponse(path, media_type="image/jpeg")

    async def preview(self, request: Request) -> Response:
        video_id = request.path_params["video_id"]
        path = self._video(video_id)
        data = await request.json()
        try:
            info = probe_video(path)
            scope = str(data.get("scope") or "all").strip().lower()
            if scope not in ("all", "players", "court"):
                raise ValueError("scope 仅支持 all、players 或 court")
            crop_rect = _quad_value(data.get("crop_rect"), "crop_rect")
            table_polygon = _polygon_value(data.get("table_polygon"), "table_polygon")
            net_polygon = _polygon_value(data.get("net_polygon"), "net_polygon")
            frame_index = data.get("frame_index")
            time_sec = data.get("time_sec")
            if frame_index is None and time_sec is not None:
                frame_index = min(info.frame_count - 1, max(0, int(float(time_sec) * info.fps)))
            frame_index = 0 if frame_index is None else int(frame_index)
            config_data = dict(data.get("compute_config") or {})
            if "court_roi" not in config_data and data.get("court_roi") is not None:
                config_data["court_roi"] = data["court_roi"]
            if isinstance(config_data.get("court_roi"), (list, tuple)):
                config_data["court_roi"] = tuple(float(v) for v in config_data["court_roi"])
            provider = data.get("api_provider")
            if provider:
                allowed_prov = set(ApiProviderConfig.__dataclass_fields__)
                config_data["api_provider"] = ApiProviderConfig(**{k: v for k, v in provider.items() if k in allowed_prov})
            config = ComputeConfig(**{key: value for key, value in config_data.items()
                                     if key in ComputeConfig.__dataclass_fields__})
            scene_id = int(data.get("scene_id", 1))
            safe_table = _safe_table(data.get("table"))
            court = None
            anchor = None
            notice = None
            used_local_crop = False
            use_api = bool(data.get("use_api_calibration")) and scope != "players"

            if use_api:
                clip = ClipConfig(start_sec=float(data.get("start_sec", 0.0)),
                                  end_sec=float(data.get("end_sec") or info.duration_sec))
                with api_key_scope(data.get("api_key", "")):
                    calibration = calibrate_scene(path, clip.frame_span(info), config,
                                                  scene_id=scene_id, anchor_frame=frame_index)
                court, anchor, notice = calibration.court, calibration.anchor, calibration.reason or None

            if scope == "court":
                if court is None:
                    court = local_court.detect_court(
                        path, table=safe_table, court_roi=config.court_roi,
                        anchor_frame=frame_index,
                        crop_rect=tuple(map(int, crop_rect)) if crop_rect is not None else None,
                        table_polygon=table_polygon, net_polygon=net_polygon,
                    )
                    used_local_crop = crop_rect is not None
                    image = read_frame_at(
                        path, frame_index=frame_index,
                        crop_rect=tuple(map(int, crop_rect)) if crop_rect is not None else None,
                    )
                    annotated = draw_court(image.copy(), court)
                    image = annotated if annotated is not None else image
                else:
                    image = anchor.image if anchor is not None else read_frame_at(path, frame_index=frame_index)
                from ..models import PreviewAnchor
                anchor = PreviewAnchor(frame_index, scene_id, image, [], court)
            elif anchor is None:
                try:
                    preview_kwargs = dict(scene_id=scene_id, config=config, table=safe_table)
                    if table_polygon is not None:
                        preview_kwargs["table_polygon"] = table_polygon
                    if net_polygon is not None:
                        preview_kwargs["net_polygon"] = net_polygon
                    if crop_rect is not None:
                        preview_kwargs["crop_rect"] = tuple(map(int, crop_rect))
                    try:
                        anchor = preview_players(path, frame_index, **preview_kwargs)
                        used_local_crop = crop_rect is not None
                    except TypeError as exc:
                        if not any(key in str(exc) for key in ("table_polygon", "net_polygon", "crop_rect")):
                            raise
                        for key in ("table_polygon", "net_polygon", "crop_rect"):
                            preview_kwargs.pop(key, None)
                        anchor = preview_players(path, frame_index, **preview_kwargs)
                        used_local_crop = False
                    court = anchor.court
                except Exception as exc:
                    notice = str(exc)
                    if court is None:
                        try:
                            court = local_court.detect_court(
                                path, table=safe_table, court_roi=config.court_roi,
                                anchor_frame=frame_index,
                                crop_rect=tuple(map(int, crop_rect)) if crop_rect is not None else None,
                                table_polygon=table_polygon, net_polygon=net_polygon,
                            )
                            used_local_crop = crop_rect is not None
                        except Exception:
                            court = None
                    image = read_frame_at(path, frame_index=frame_index)
                    from ..models import PreviewAnchor
                    anchor = PreviewAnchor(frame_index, scene_id, image, [], court)

            image = anchor.image
            ok, encoded = cv2.imencode(".jpg", image)
            if not ok:
                raise RuntimeError("JPEG 编码失败")
            name = "p_" + uuid.uuid4().hex[:12] + ".jpg"
            target = self.jobs.output_root / "previews" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(encoded.tobytes())
            self.previews[name] = target
            court_data = dataclass_to_dict(court) if court is not None else None
            if court_data is not None:
                src = court_data.get("source")
                court_data["source_label"] = (
                    "API 视觉标定" if src == "api_vision"
                    else "手动校正" if src == "manual"
                    else "本地自动识别" if src in ("auto", "local")
                    else "本地回退"
                )
                _ensure_court_polygons(court_data)
            players = []
            if scope != "court":
                for number, box in getattr(anchor, "boxes", {}).items():
                    players.append({"player_id": number, "bbox": list(map(float, box)),
                                    "handedness": getattr(anchor, "handedness", {}).get(number, "right"),
                                    "clothing_locked": number in getattr(anchor, "clothing", {})})
            if used_local_crop:
                _uncrop_court_and_players(court_data, players, crop_rect, info.width, info.height)
            if scope == "players" and court_data is not None:
                if table_polygon is not None:
                    pts = [[float(x), float(y)] for x, y in table_polygon]
                    court_data["table_polygon"] = pts
                    xs = [p[0] for p in pts]
                    ys = [p[1] for p in pts]
                    court_data["table_bbox"] = [min(xs), min(ys), max(xs), max(ys)]
                    court_data["source"] = "manual"
                    court_data["source_label"] = "手动校正"
                if net_polygon is not None:
                    npts = [[float(x), float(y)] for x, y in net_polygon]
                    court_data["net_polygon"] = npts
                    court_data["net_posts"] = [list(npts[0]), list(npts[1])]
                    court_data["net_line"] = [list(npts[0]), list(npts[1])]
                    court_data["net_x"] = 0.5 * (npts[0][0] + npts[1][0])
                    court_data["net_top_y"] = 0.5 * (npts[0][1] + npts[1][1])
                    court_data["table_y"] = 0.5 * (npts[2][1] + npts[3][1])
                    court_data["source"] = "manual"
                    court_data["source_label"] = "手动校正"
                _ensure_court_polygons(court_data)
            return JSONResponse(_json_safe({"frame_index": frame_index, "time_sec": frame_index / info.fps,
                                            "width": info.width, "height": info.height, "scope": scope,
                                            "crop_rect": list(map(int, crop_rect)) if crop_rect is not None else None,
                                            "preview_image_url": f"/api/previews/{name}", "court": court_data,
                                            "players": players, "notice": notice}))
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def preview_multi(self, request: Request) -> Response:
        """Extract evenly spaced preview keyframes for calibration."""
        path = self._video(request.path_params["video_id"])
        try:
            data = await request.json()
            info = probe_video(path)
            frame_values = data.get("frame_indices")
            if frame_values is None:
                start = int(data.get("start_frame", 0))
                end = int(data.get("end_frame", info.frame_count))
                count = max(1, min(32, int(data.get("count", 3))))
                start = max(0, min(info.frame_count - 1, start))
                end = max(start + 1, min(info.frame_count, end))
                if count == 1:
                    frame_values = [start]
                else:
                    frame_values = [round(start + (end - start - 1) * i / (count - 1)) for i in range(count)]
            frames = []
            crop_rect = _quad_value(data.get("crop_rect"), "crop_rect")
            table_polygon = _polygon_value(data.get("table_polygon"), "table_polygon")
            net_polygon = _polygon_value(data.get("net_polygon"), "net_polygon")
            config = _safe_config(data.get("compute_config") or {})
            for raw_frame in frame_values:
                frame_index = max(0, min(info.frame_count - 1, int(raw_frame)))
                kwargs = dict(scene_id=int(data.get("scene_id", 1)), config=config,
                              table=_safe_table(data.get("table")))
                if table_polygon is not None:
                    kwargs["table_polygon"] = table_polygon
                if net_polygon is not None:
                    kwargs["net_polygon"] = net_polygon
                if crop_rect is not None:
                    kwargs["crop_rect"] = tuple(map(int, crop_rect))
                try:
                    anchor = preview_players(path, frame_index, **kwargs)
                except TypeError as exc:
                    if not any(key in str(exc) for key in ("table_polygon", "net_polygon", "crop_rect")):
                        raise
                    for key in ("table_polygon", "net_polygon", "crop_rect"):
                        kwargs.pop(key, None)
                    anchor = preview_players(path, frame_index, **kwargs)
                court = getattr(anchor, "court", None)
                court_dict = dataclass_to_dict(court) if court is not None else None
                _ensure_court_polygons(court_dict)
                frame_players = [{"player_id": number, "bbox": list(map(float, box)),
                                  "handedness": getattr(anchor, "handedness", {}).get(number, "right")}
                                 for number, box in getattr(anchor, "boxes", {}).items()]
                _uncrop_court_and_players(court_dict, frame_players, crop_rect, info.width, info.height)
                frames.append({"frame_index": frame_index, "time_sec": frame_index / info.fps,
                               "scene_id": int(data.get("scene_id", 1)),
                               "court": court_dict,
                               "players": frame_players})
            keyframes = []
            for entry in frames:
                c = entry["court"] or {}
                keyframes.append({
                    "frame_index": entry["frame_index"],
                    "time_sec": entry["time_sec"],
                    "scene_id": entry["scene_id"],
                    "source": "local",
                    "table_polygon": c.get("table_polygon") or [],
                    "net_polygon": c.get("net_polygon") or [],
                    "selected_player_ids": [p["player_id"] for p in entry["players"]],
                    "player_boxes": {str(p["player_id"]): p["bbox"] for p in entry["players"]},
                    "handedness": {str(p["player_id"]): p.get("handedness", "right") for p in entry["players"]},
                })
            return JSONResponse(_json_safe({"video_id": request.path_params["video_id"], "frames": frames,
                                            "keyframes": keyframes,
                                            "crop_rect": list(map(int, crop_rect)) if crop_rect is not None else None}))
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def create_job(self, request: Request) -> Response:
        kind = request.path_params["kind"]
        if kind not in ("scan", "analyze", "demo"):
            raise HTTPException(404)
        try:
            payload = await request.json()
        except Exception:
            payload = {}
        job = self.jobs.create(kind, payload, self.videos)
        return JSONResponse({"job_id": job.job_id, "kind": "analyze" if kind == "demo" else kind,
                             "status": "running"})

    async def job(self, request: Request) -> Response:
        job = self.jobs.get(request.path_params["job_id"])
        if job is None:
            raise HTTPException(404, "任务不存在")
        try:
            return JSONResponse(self.jobs.as_dict(job))
        except Exception as exc:
            return JSONResponse(_json_safe({
                "job_id": job.job_id,
                "kind": job.kind,
                "status": "failed",
                "progress": dict(job.progress),
                "elapsed_sec": round(job.elapsed_sec, 3),
                "error": job.error or f"结果序列化失败：{exc}",
                "scan_result": None,
                "report": None,
            }))

    async def cancel(self, request: Request) -> Response:
        job = self.jobs.cancel(request.path_params["job_id"])
        if job is None:
            raise HTTPException(404, "任务不存在")
        return JSONResponse({"job_id": job.job_id, "status": "cancelled"})

    async def job_file(self, request: Request) -> Response:
        job = self.jobs.get(request.path_params["job_id"])
        if job is None or not job.output_dir:
            raise HTTPException(404, "任务文件不存在")
        kind = request.path_params["kind"]
        files = {"annotated_video": "annotated.mp4", "html": "report.html", "markdown": "report.md",
                 "json": "report.json", "csv": "metrics.csv", "chart": "metrics.png"}
        if kind.startswith("player_") and kind.endswith("_csv"):
            files[kind] = f"{kind[:-4]}_metrics.csv"
        elif kind.startswith("player_") and kind.endswith("_chart"):
            files[kind] = f"{kind[:-6]}_metrics.png"
        filename = files.get(kind)
        if filename is None:
            raise HTTPException(404, "文件类型不存在")
        path = Path(job.output_dir) / filename
        if not path.is_file() and kind.startswith("player_"):
            fallback = Path(job.output_dir) / ("metrics.csv" if kind.endswith("_csv") else "metrics.png")
            if fallback.is_file():
                path = fallback
        if not path.is_file():
            raise HTTPException(404, "文件不存在")
        if kind == "annotated_video":
            return self._range(path, request)
        return FileResponse(path, media_type=mimetypes.guess_type(path.name)[0] or "application/octet-stream")


def create_app(output_root: str | Path | None = None) -> Starlette:
    service = MTTWeb(output_root)
    routes = [
        Route("/", service.index),
        Route("/static/{path:path}", service.static_file),
        Route("/api/system/gpu", service.gpu),
        Route("/api/system/api-probe", service.api_probe, methods=["POST"]),
        Route("/api/videos/upload", service.upload, methods=["POST"]),
        Route("/api/videos/open-local", service.open_local, methods=["POST"]),
        Route("/api/videos/{video_id}/stream", service.stream),
        Route("/api/videos/{video_id}/frame", service.frame),
        Route("/api/videos/{video_id}/preview", service.preview, methods=["POST"]),
        Route("/api/videos/{video_id}/preview-multi", service.preview_multi, methods=["POST"]),
        Route("/api/previews/{name}", service.preview_image),
        Route("/api/jobs/{kind}", service.create_job, methods=["POST"]),
        Route("/api/jobs/{job_id}/cancel", service.cancel, methods=["POST"]),
        Route("/api/jobs/{job_id}/files/{kind}", service.job_file),
        Route("/api/jobs/{job_id}", service.job),
    ]
    app = Starlette(routes=routes)
    app.state.mtt = service
    app.state.videos = service.videos
    app.state.jobs = service.jobs
    return app


app = create_app()


def run(host: str = "127.0.0.1", port: int = 8765) -> None:
    import uvicorn
    uvicorn.run(app, host=host, port=port)

__all__ = ["app", "create_app", "MTTWeb", "run"]

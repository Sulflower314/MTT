"""In-memory asynchronous jobs for the MTT web API."""

from __future__ import annotations

import json
import math
import threading
import time
import traceback
import tempfile
import uuid
from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..models import (ApiProviderConfig, ClipConfig, ComputeConfig, ProgressUpdate,
                      api_key_scope, dataclass_to_dict)
from ..pipeline import analyze_video, demo
from ..rally import scan_video_segments
from ..reporting import (comparison_details, export_frame, export_report, metric_table, overview,
                         technique_distribution_table, technique_name, technique_source_label)
from ..ball import TableConfig


class JobCancelled(Exception):
    """Raised by a progress callback when a user cancels a job."""


@dataclass
class Job:
    job_id: str
    kind: str
    status: str = "queued"
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    progress: dict[str, Any] = field(default_factory=lambda: {
        "percent": 0.0, "stage": "queued", "message": "", "current": 0,
        "total": 0, "fps": 0.0, "eta_sec": None,
    })
    error: str | None = None
    scan_result: Any = None
    report: Any = None
    output_dir: str | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None

    @property
    def elapsed_sec(self) -> float:
        start = self.started_at or self.created_at
        end = self.finished_at or time.time()
        return max(0.0, end - start)


def _progress_value(update: Any) -> dict[str, Any]:
    if isinstance(update, ProgressUpdate):
        values = dataclass_to_dict(update)
    elif isinstance(update, dict):
        values = dict(update)
    else:
        values = {"percent": float(update)}
    values.setdefault("percent", 0.0)
    values.setdefault("stage", "")
    values.setdefault("message", "")
    values.setdefault("current", 0)
    values.setdefault("total", 0)
    values.setdefault("fps", 0.0)
    values.setdefault("eta_sec", None)
    values["percent"] = min(100.0, max(0.0, float(values["percent"])))
    return values


def _json_safe(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: _json_safe(getattr(value, field.name))
                for field in fields(value)
                if "api_key" not in field.name.lower()}
    if isinstance(value, Enum):
        return _json_safe(value.value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (bytes, bytearray, memoryview, np.bytes_)):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (complex, np.complexfloating)):
        return str(complex(value)) if (math.isfinite(value.real) and math.isfinite(value.imag)) else None
    if isinstance(value, np.generic):
        item = value.item()
        return str(item) if item is value else _json_safe(item)
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(_json_safe(key)): _json_safe(item) for key, item in value.items()
                if "api_key" not in str(key).lower()}
    return value


def _safe_config(payload: dict[str, Any], selected_player_ids: Any = None) -> ComputeConfig:
    raw = dict(payload or {})
    provider = raw.get("api_provider")
    if isinstance(provider, dict):
        allowed_prov = set(ApiProviderConfig.__dataclass_fields__)
        raw["api_provider"] = ApiProviderConfig(**{k: v for k, v in provider.items() if k in allowed_prov})
    if isinstance(raw.get("court_roi"), (list, tuple)):
        raw["court_roi"] = tuple(float(v) for v in raw["court_roi"])
    max_players = int(raw.get("max_players", ComputeConfig.max_players))
    ids = raw.get("preview_ids") if raw.get("preview_ids") is not None else selected_player_ids
    if isinstance(ids, (list, tuple)):
        dedup: list[int] = []
        for item in ids:
            val = int(item)
            if val >= 1 and val not in dedup:
                dedup.append(val)
        raw["preview_ids"] = tuple(dedup[:max(1, max_players)])
    allowed = {field for field in ComputeConfig.__dataclass_fields__}
    return ComputeConfig(**{key: value for key, value in raw.items() if key in allowed})


def _safe_clip(payload: dict[str, Any] | None) -> ClipConfig | None:
    if payload is None:
        return None
    raw = dict(payload)
    if raw.get("selected_rallies") is not None:
        raw["selected_rallies"] = tuple(raw["selected_rallies"])
    if raw.get("crop_rect") is not None:
        value = raw["crop_rect"]
        if isinstance(value, str):
            value = value.replace("，", ",").split(",")
        if isinstance(value, (list, tuple)) and len(value) == 4:
            raw["crop_rect"] = tuple(int(round(float(item))) for item in value)
    allowed = {field for field in ClipConfig.__dataclass_fields__}
    return ClipConfig(**{key: value for key, value in raw.items() if key in allowed})


def _safe_calibration_keyframes(value: Any) -> list[Any] | None:
    """Convert JSON keyframes to model instances while retaining old clients."""
    if value is None:
        return None
    if not isinstance(value, (list, tuple)):
        raise ValueError("calibration_keyframes 必须是数组")
    try:
        from ..models import CalibrationKeyframe
    except ImportError:
        return list(value)
    allowed = set(CalibrationKeyframe.__dataclass_fields__)
    result = []
    for item in value:
        if isinstance(item, CalibrationKeyframe):
            result.append(item)
            continue
        if not isinstance(item, dict):
            raise ValueError("calibration_keyframes 每一项必须是对象")
        raw = {key: val for key, val in item.items() if key in allowed}
        for key in ("table_polygon", "net_polygon"):
            if raw.get(key) is not None:
                pts = [tuple(map(float, point)) for point in raw[key]]
                raw[key] = pts if len(pts) == 4 else []
        if raw.get("player_boxes") is not None:
            raw["player_boxes"] = {
                int(pid): tuple(map(float, box)) for pid, box in raw["player_boxes"].items()
            }
        if raw.get("selected_player_ids") is not None:
            raw["selected_player_ids"] = tuple(int(pid) for pid in raw["selected_player_ids"])
        result.append(CalibrationKeyframe(**raw))
    return result


def _safe_table(value: Any) -> Any:
    if not isinstance(value, dict):
        return value
    keys = ("net_x", "net_top_y", "table_y", "table_length_px")
    values = [value.get(key) for key in keys]
    if all(v is None for v in values):
        return None
    return TableConfig(*values)


def _report_payload(report: Any, job_id: str) -> dict[str, Any]:
    payload = _json_safe(dataclass_to_dict(report))
    base = f"/api/jobs/{job_id}/files/"
    payload["urls"] = {key: base + key for key in
                       ("annotated_video", "html", "markdown", "json", "csv", "chart")}
    payload["overview_lines"] = overview(report)
    fps = float(getattr(report, "fps", 30.0) or 30.0)
    rallies_by_id = {r.rally_id: r for r in (getattr(report, "rallies", None) or ())}
    players = []
    source_players = getattr(report, "players", None) or [report]
    for p_idx, player in enumerate(source_players):
        item = {"player_id": getattr(player, "player_id", 1),
                "coach": getattr(player, "coach", ""), "strokes": []}
        comparisons = getattr(player, "comparisons", None) or ()
        for idx, stroke in enumerate(getattr(player, "strokes", ()) or ()):
            number = idx + 1
            data = _json_safe(dataclass_to_dict(stroke))
            data["stroke_number"] = number
            data["technique_zh"] = technique_name(stroke)
            data["technique_source_label"] = technique_source_label(stroke)
            data["orig_start_sec"] = round(stroke.start_frame / fps, 3)
            data["orig_impact_sec"] = round(stroke.impact_frame / fps, 3)
            data["orig_end_sec"] = round(stroke.end_frame / fps, 3)
            rally_obj = rallies_by_id.get(stroke.rally_id)
            exp_start = export_frame(report, stroke.start_frame, rally_obj)
            exp_impact = export_frame(report, stroke.impact_frame, rally_obj)
            exp_end = export_frame(report, stroke.end_frame, rally_obj)
            data["export_start_sec"] = round(exp_start / fps, 3) if exp_start is not None else None
            data["export_impact_sec"] = round(exp_impact / fps, 3) if exp_impact is not None else None
            data["export_end_sec"] = round(exp_end / fps, 3) if exp_end is not None else None
            comp = comparisons[idx] if idx < len(comparisons) else None
            data["comparison_lines"] = comparison_details(comp) if comp is not None else []
            data["phase_distances"] = _json_safe(dataclass_to_dict(comp.phase_distances)) if comp is not None else {}
            data["feature_distances"] = _json_safe(dataclass_to_dict(comp.feature_distances)) if comp is not None else {}
            for field_name in ("technique", "technique_confidence", "technique_evidence",
                               "technique_advice", "impact_source", "raw_impact_frame", "impact_frame"):
                default = None if (field_name.endswith("_frame") or field_name == "technique_confidence") else ""
                data.setdefault(field_name, default)
            item["strokes"].append(data)
        item["metric_rows"] = metric_table(player, report)
        item["technique_distribution"] = technique_distribution_table(getattr(player, "strokes", ()))
        item["csv_url"] = base + (f"player_{item['player_id']}_csv" if p_idx > 0 else "csv")
        item["chart_url"] = base + (f"player_{item['player_id']}_chart" if p_idx > 0 else "chart")
        players.append(item)
    payload["players_view"] = players
    return _json_safe(payload)


class JobManager:
    def __init__(self, output_root: str | Path | None = None):
        self.output_root = Path(output_root) if output_root is not None else Path(tempfile.gettempdir()) / "mtt-web"
        self.output_root.mkdir(parents=True, exist_ok=True)
        self._jobs: dict[str, Job] = {}
        self._lock = threading.RLock()

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def create(self, kind: str, payload: dict[str, Any], videos: dict[str, Path]) -> Job:
        job = Job("j_" + uuid.uuid4().hex[:12], kind)
        with self._lock:
            self._jobs[job.job_id] = job
        thread = threading.Thread(target=self._run, args=(job, payload, videos),
                                  name=f"mtt-job-{job.job_id}", daemon=True)
        job.thread = thread
        thread.start()
        return job

    def cancel(self, job_id: str) -> Job | None:
        job = self.get(job_id)
        if job is None:
            return None
        job.cancel_event.set()
        if job.status in ("queued", "running"):
            job.status = "cancelled"
        return job

    def _callback(self, job: Job) -> Callable[[Any], None]:
        def callback(update: Any) -> None:
            if job.cancel_event.is_set():
                raise JobCancelled()
            values = _progress_value(update)
            with self._lock:
                old = float(job.progress.get("percent", 0.0))
                values["percent"] = max(old, values["percent"])
                job.progress = values
        return callback

    def _run(self, job: Job, payload: dict[str, Any], videos: dict[str, Path]) -> None:
        job.started_at = time.time()
        if job.cancel_event.is_set():
            job.status, job.finished_at = "cancelled", time.time()
            return
        job.status = "running"
        callback = self._callback(job)
        output = self.output_root / job.job_id
        output.mkdir(parents=True, exist_ok=True)
        try:
            video_id = payload.get("video_id")
            source = videos.get(video_id) if video_id else None
            if job.kind == "demo":
                kwargs = {"target_players": payload.get("target_players", "all"),
                          "track_ball": payload.get("track_ball", True),
                          "progress_callback": callback}
                try:
                    result = demo(output, **kwargs)
                except TypeError as exc:
                    if "progress_callback" not in str(exc):
                        raise
                    kwargs.pop("progress_callback")
                    result = demo(output, **kwargs)
                    callback(ProgressUpdate(100.0, "done", "演示完成"))
                job.report = result
                job.output_dir = str(output)
            elif job.kind == "scan":
                if source is None:
                    raise ValueError("video_id 不存在")
                clip = _safe_clip(payload.get("clip_config"))
                try:
                    result = scan_video_segments(source, clip_config=clip, progress_callback=callback)
                except TypeError:
                    callback(ProgressUpdate(0.0, "scan", "正在扫描"))
                    result = scan_video_segments(source, clip_config=clip)
                    callback(ProgressUpdate(100.0, "scan", "扫描完成"))
                job.scan_result = result
            else:
                if source is None:
                    raise ValueError("video_id 不存在")
                config = _safe_config(payload.get("compute_config", {}),
                                      selected_player_ids=payload.get("selected_player_ids"))
                clip = _safe_clip(payload.get("clip_config"))
                if payload.get("crop_rect") is not None:
                    clip_values = dict(vars(clip)) if clip is not None else {}
                    clip_values["crop_rect"] = payload.get("crop_rect")
                    clip = _safe_clip(clip_values)
                keyframes = _safe_calibration_keyframes(payload.get("calibration_keyframes"))
                kwargs = dict(reference_video=videos.get(payload.get("reference_video_id")),
                              template=payload.get("template", "auto"),
                              target_players=payload.get("target_players", "all"),
                              enable_reid=payload.get("enable_reid", False),
                              track_ball=payload.get("track_ball", True), table=_safe_table(payload.get("table")),
                              compute_config=config, clip_config=clip,
                              progress_callback=callback)
                if keyframes is not None:
                    kwargs["calibration_keyframes"] = keyframes
                for name in ("table_polygon", "net_polygon"):
                    poly = payload.get(name)
                    if isinstance(poly, (list, tuple)) and len(poly) == 4:
                        kwargs[name] = [tuple(map(float, point)) for point in poly]
                with api_key_scope(payload.get("api_key", "")):
                    try:
                        result = analyze_video(source, output, **kwargs)
                    except TypeError as exc:
                        if "progress_callback" not in str(exc):
                            raise
                        kwargs.pop("progress_callback", None)
                        callback(ProgressUpdate(0.0, "analysis", "开始分析"))
                        result = analyze_video(source, output, **kwargs)
                        callback(ProgressUpdate(100.0, "done", "分析完成"))
                job.report = result
                job.output_dir = str(output)
            if job.cancel_event.is_set():
                raise JobCancelled()
            job.progress = _progress_value(ProgressUpdate(100.0, "done", "完成"))
            job.status = "succeeded"
        except JobCancelled:
            job.status, job.error = "cancelled", None
        except Exception as exc:
            job.status = "failed"
            job.error = str(exc)
            if not job.error:
                job.error = traceback.format_exc(limit=1)
        finally:
            job.finished_at = time.time()

    def as_dict(self, job: Job) -> dict[str, Any]:
        data = {"job_id": job.job_id, "kind": job.kind, "status": job.status,
                "progress": dict(job.progress), "elapsed_sec": round(job.elapsed_sec, 3),
                "error": job.error, "scan_result": _json_safe(dataclass_to_dict(job.scan_result)) if job.scan_result is not None else None,
                "report": _report_payload(job.report, job.job_id) if job.report is not None else None}
        return _json_safe(data)

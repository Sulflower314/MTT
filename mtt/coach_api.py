"""仅传逐拍数字摘要，不传视频、文件路径或逐帧姿态。"""

import json

# 旧版测试通过此处替换 requests.post，共享 HTTP 层使用同一个模块。
import requests

from . import api_calibration
from .reporting import _json_value


def build_prompt(player, ball):
    rows = []
    for i, (stroke, metric) in enumerate(zip(player.strokes, player.metrics)):
        comparison = player.comparisons[i] if i < len(player.comparisons) else None
        rows.append({
            "metrics": {k: v for k, v in vars(metric).items() if k != "feature_series"},
            "impact_frame": stroke.impact_frame, "impact_source": stroke.impact_source,
            "technique": stroke.technique, "technique_confidence": stroke.technique_confidence,
            "technique_source": stroke.technique_source, "technique_evidence": stroke.technique_evidence,
            "dtw_errors": comparison.feature_distances if comparison else None,
            "phase_errors": comparison.phase_distances if comparison else None,
        })
    summary = None
    if ball:
        summary = {k: getattr(ball, k) for k in ("speed_px_s", "speed_m_s", "spin", "spin_reason",
                                                "crossings", "bounces", "contacts")}
    return json.dumps(_json_value({"player_id": player.player_id, "fps": player.fps, "strokes": rows,
                                   "ball": summary}), ensure_ascii=False, allow_nan=False)


def coach_player(player, ball, config):
    player.metadata["coach_source"] = "local"
    player.metadata.pop("coach_notice", None)
    suggestions = list(player.comparison.suggestions) if player.comparison else []
    suggestions.extend(stroke.technique_advice for stroke in player.strokes if stroke.technique_advice)
    suggestions = list(dict.fromkeys(suggestions))
    player.coach = " ".join(suggestions[:3]) or player.metadata.get(
        "notice", "请结合视频检查击球时机、准备姿势和还原步。")
    if config.mode not in ("api", "hybrid") or not config.enable_api_coach or not player.metrics:
        return
    try:
        messages = [
            {"role": "system", "content": "作为乒乓球教练，用中文按拍次分析误差并给出具体练习。"
             "区分观测与估算，DTW 是绝对误差，不推断正负。旋转为全片趋势。"},
            {"role": "user", "content": build_prompt(player, ball)},
        ]
        content = api_calibration.chat_completion(config.api, messages)
        if not isinstance(content, str) or not content.strip():
            raise ValueError("空点评")
        player.coach = content.strip()
        player.metadata["coach_source"] = "api"
    except api_calibration.ApiError as exc:
        player.metadata["coach_notice"] = f"{exc}，使用本地规则建议。"
    except (ValueError, TypeError):
        player.metadata["coach_notice"] = "教练接口不可用或返回异常，使用本地规则建议。"

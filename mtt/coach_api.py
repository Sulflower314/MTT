"""仅传逐拍数字摘要，不传视频、文件路径或逐帧姿态。"""

import json
import os
from urllib.parse import urlsplit

import requests


def build_prompt(player, ball):
    rows = []
    for stroke, metric, comparison in zip(player.strokes, player.metrics, player.comparisons):
        rows.append({
            "metrics": {k: v for k, v in vars(metric).items() if k != "feature_series"},
            "impact_frame": stroke.impact_frame, "impact_source": stroke.impact_source,
            "dtw_errors": comparison.feature_distances if comparison else None,
            "phase_errors": comparison.phase_distances if comparison else None,
        })
    summary = None
    if ball:
        summary = {k: getattr(ball, k) for k in ("speed_px_s", "speed_m_s", "spin", "spin_reason",
                                                "crossings", "bounces", "contacts")}
    return json.dumps({"player_id": player.player_id, "fps": player.fps, "strokes": rows,
                       "ball": summary}, ensure_ascii=False, allow_nan=False)


def coach_player(player, ball, config):
    player.metadata["coach_source"] = "local"
    suggestions = player.comparison.suggestions if player.comparison else []
    player.coach = " ".join(suggestions[:3]) or player.metadata.get(
        "notice", "请结合视频检查击球时机、准备姿势和还原步。")
    if config.mode not in ("api", "hybrid") or not config.enable_api_coach or not player.metrics:
        return
    key = os.environ.get(config.api_key_env, "").strip()
    if not key:
        player.metadata["coach_notice"] = "未配置 API Key，使用本地规则建议。"
        return
    try:
        url = urlsplit(config.api_base_url)
        if url.scheme != "https" and not (url.scheme == "http" and url.hostname in
                                          ("localhost", "127.0.0.1", "::1")):
            raise ValueError("远程 API 需要 HTTPS")
        response = requests.post(
            config.api_base_url.rstrip("/") + "/chat/completions",
            headers={"Authorization": "Bearer " + key},
            json={"model": config.api_model, "messages": [
                {"role": "system", "content": "作为乒乓球教练，用中文按拍次分析误差并给出具体练习。"
                 "区分观测与估算，DTW 是绝对误差，不推断正负。旋转为全片趋势。"},
                {"role": "user", "content": build_prompt(player, ball)}]},
            timeout=(3, 20), allow_redirects=False)
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError("空点评")
        player.coach = content.strip().replace(key, "[已隐藏]")
        player.metadata["coach_source"] = "api"
    except (requests.RequestException, OSError, ValueError, KeyError, TypeError, IndexError):
        player.metadata["coach_notice"] = "教练接口不可用或返回异常，使用本地规则建议。"

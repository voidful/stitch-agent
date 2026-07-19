from __future__ import annotations

import json
import os
import re
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from typing import Any, Callable


TOOL_CALL_RE = re.compile(
    r"<TOOL_CALL>\s*(\{.*?\})\s*</TOOL_CALL>", re.DOTALL
)


MODEL_TOOL_DEFINITIONS = [
    {
        "name": "weather",
        "description": (
            "取得指定地點目前天氣與今日預報。"
            "使用者詢問即時天氣時必須呼叫此工具，"
            "不可自行猜測；若使用者沒有指定地點，location 使用台北。\n\n"
            "Args:\n"
            "    location (str): 城市或地點名稱，例如台北、高雄、London。\n"
            "    date (str, optional): 日期，目前支援 today，預設 today。\n\n"
            "Returns:\n"
            "    dict: 地點、觀測時間、氣溫、體感溫度、天氣狀況、"
            "降雨、濕度、風速與今日預報。"
        ),
    }
]


OPENAI_TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "weather",
            "description": "Get current weather and today's forecast for a location.",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "City or location. Use 台北 when omitted by the user.",
                    },
                    "date": {
                        "type": "string",
                        "enum": ["today"],
                        "default": "today",
                    },
                },
                "required": ["location"],
                "additionalProperties": False,
            },
        },
    }
]


WMO_CONDITIONS_ZH = {
    0: "晴朗",
    1: "大致晴朗",
    2: "局部多雲",
    3: "陰天",
    45: "霧",
    48: "霧淞",
    51: "輕微毛毛雨",
    53: "毛毛雨",
    55: "較強毛毛雨",
    56: "輕微凍毛毛雨",
    57: "凍毛毛雨",
    61: "小雨",
    63: "中雨",
    65: "大雨",
    66: "輕微凍雨",
    67: "凍雨",
    71: "小雪",
    73: "中雪",
    75: "大雪",
    77: "冰霰",
    80: "局部小陣雨",
    81: "局部陣雨",
    82: "強陣雨",
    85: "小陣雪",
    86: "強陣雪",
    95: "雷雨",
    96: "雷雨伴小冰雹",
    99: "雷雨伴大冰雹",
}

LOCATION_ALIASES = {
    "台北": "Taipei",
    "台北市": "Taipei",
    "臺北": "Taipei",
    "臺北市": "Taipei",
    "新北": "New Taipei",
    "新北市": "New Taipei",
    "桃園": "Taoyuan",
    "桃園市": "Taoyuan",
    "台中": "Taichung",
    "台中市": "Taichung",
    "臺中": "Taichung",
    "臺中市": "Taichung",
    "台南": "Tainan",
    "台南市": "Tainan",
    "臺南": "Tainan",
    "臺南市": "Tainan",
    "高雄": "Kaohsiung",
    "高雄市": "Kaohsiung",
    "基隆": "Keelung",
    "基隆市": "Keelung",
    "新竹": "Hsinchu",
    "新竹市": "Hsinchu",
    "嘉義": "Chiayi",
    "嘉義市": "Chiayi",
    "倫敦": "London",
    "東京": "Tokyo",
}


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    raw: dict[str, Any]

    def as_openai(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": json.dumps(self.arguments, ensure_ascii=False),
            },
        }


@dataclass(frozen=True)
class ToolResult:
    tool_call_id: str
    name: str
    ok: bool
    response: Any

    def payload(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "response": self.response,
        }

    def content(self) -> str:
        return json.dumps(self.payload(), ensure_ascii=False, separators=(",", ":"))

    def stitch_message(self) -> str:
        response = self.response
        if self.ok and isinstance(response, dict):
            spoken_summary = response.get("spoken_summary")
            if isinstance(spoken_summary, str) and spoken_summary.strip():
                spoken_segments = [
                    segment.strip()
                    for segment in (response.get("spoken_segments") or [])
                    if isinstance(segment, str) and segment.strip()
                ]
                response = {
                    "ok": True,
                    "spoken_summary": spoken_summary.strip(),
                    "spoken_segments": spoken_segments,
                    "instruction": (
                        "依序為 spoken_segments 每個元素輸出一個獨立 "
                        "<SAY>，逐字照說，不可補充"
                        if spoken_segments
                        else "下一個 <SAY> 只說 spoken_summary，不可補充"
                    ),
                }
        payload = {"name": self.name, "response": response}
        content = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        message = f"<TOOL_RESULT>{content}</TOOL_RESULT>"
        if self.ok and isinstance(response, dict):
            spoken_summary = response.get("spoken_summary")
            if isinstance(spoken_summary, str) and spoken_summary.strip():
                spoken_segments = response.get("spoken_segments") or []
                if spoken_segments:
                    target = "".join(
                        f"<SAY>{segment}</SAY>" for segment in spoken_segments
                    )
                    message += "\n下一個回覆只可依序輸出：" + target
                else:
                    message += (
                        "\n請直接用 <SAY> 告訴使用者："
                        + spoken_summary.strip()
                    )
        return message

    def as_openai_message(self) -> dict[str, Any]:
        return {
            "role": "tool",
            "tool_call_id": self.tool_call_id,
            "name": self.name,
            "content": self.content(),
        }


def model_tools_json() -> str:
    return json.dumps(MODEL_TOOL_DEFINITIONS, ensure_ascii=False)


def parse_tool_calls(text: str) -> list[ToolCall]:
    calls: list[ToolCall] = []
    for index, match in enumerate(TOOL_CALL_RE.finditer(text)):
        try:
            raw = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if not isinstance(raw, dict):
            continue

        function = raw.get("function")
        if isinstance(function, dict):
            name = function.get("name")
            arguments = function.get("arguments", {})
        else:
            name = raw.get("name")
            arguments = raw.get("arguments", {})

        if not isinstance(name, str) or not name.strip():
            continue
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                arguments = {"value": arguments}
        if not isinstance(arguments, dict):
            arguments = {"value": arguments}

        calls.append(
            ToolCall(
                id=f"call_{uuid.uuid4().hex[:16]}_{index}",
                name=name.strip(),
                arguments=arguments,
                raw=raw,
            )
        )
    return calls


def _get_json(url: str, params: dict[str, Any]) -> dict[str, Any]:
    query = urllib.parse.urlencode(params, doseq=True)
    request = urllib.request.Request(
        f"{url}?{query}",
        headers={"User-Agent": "STITCH-S-Live/1.0"},
    )
    timeout = float(os.environ.get("DEMO_TOOL_TIMEOUT_SECONDS", "12"))
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError("Weather service returned a non-object response")
    if payload.get("error"):
        raise RuntimeError(str(payload.get("reason") or "Weather service error"))
    return payload


def _weather(arguments: dict[str, Any]) -> dict[str, Any]:
    location_query = str(arguments.get("location") or "台北").strip() or "台北"
    geocoding_query = LOCATION_ALIASES.get(location_query, location_query)
    requested_date = str(arguments.get("date") or "today").strip().lower()
    if requested_date not in {"today", "今天", "今日"}:
        raise ValueError("weather currently supports date=today only")

    geocoding = _get_json(
        "https://geocoding-api.open-meteo.com/v1/search",
        {
            "name": geocoding_query,
            "count": 1,
            "language": "zh",
            "format": "json",
        },
    )
    matches = geocoding.get("results") or []
    if not matches:
        raise ValueError(f"找不到地點：{location_query}")
    place = matches[0]

    forecast = _get_json(
        "https://api.open-meteo.com/v1/forecast",
        {
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "current": [
                "temperature_2m",
                "relative_humidity_2m",
                "apparent_temperature",
                "precipitation",
                "weather_code",
                "cloud_cover",
                "wind_speed_10m",
            ],
            "daily": [
                "weather_code",
                "temperature_2m_max",
                "temperature_2m_min",
                "precipitation_probability_max",
            ],
            "forecast_days": 1,
            "timezone": "auto",
        },
    )
    current = forecast.get("current") or {}
    daily = forecast.get("daily") or {}

    def first(name: str) -> Any:
        values = daily.get(name) or []
        return values[0] if values else None

    current_code = current.get("weather_code")
    daily_code = first("weather_code")
    current_condition = WMO_CONDITIONS_ZH.get(
        current_code, f"天氣代碼 {current_code}"
    )
    daily_condition = WMO_CONDITIONS_ZH.get(
        daily_code, f"天氣代碼 {daily_code}"
    )
    location_parts = [place.get("name"), place.get("admin1"), place.get("country")]
    display_location = "，".join(
        str(part)
        for index, part in enumerate(location_parts)
        if part and part not in location_parts[:index]
    )
    spoken_location = str(place.get("name") or location_query)
    condition_segment = f"{spoken_location}今天{daily_condition}。"
    detail_parts: list[str] = []
    spoken_parts = [f"{spoken_location}今天{daily_condition}"]
    temperature_min = first("temperature_2m_min")
    temperature_max = first("temperature_2m_max")
    if temperature_min is not None and temperature_max is not None:
        temperature_summary = (
            f"{round(float(temperature_min))}到{round(float(temperature_max))}度"
        )
        spoken_parts.append(temperature_summary)
        detail_parts.append(f"氣溫{temperature_summary}")
    rain_probability = first("precipitation_probability_max")
    if rain_probability is not None:
        rain_summary = f"降雨機率{round(float(rain_probability))}%"
        spoken_parts.append(rain_summary)
        detail_parts.append(rain_summary)
    spoken_segments = [condition_segment]
    if detail_parts:
        spoken_segments.append("，".join(detail_parts) + "。")

    return {
        "ok": True,
        "spoken_summary": "，".join(spoken_parts) + "。",
        "spoken_segments": spoken_segments,
        "provider": "Open-Meteo",
        "query": location_query,
        "location": display_location,
        "latitude": place.get("latitude"),
        "longitude": place.get("longitude"),
        "timezone": forecast.get("timezone"),
        "observed_at": current.get("time"),
        "current": {
            "condition": current_condition,
            "temperature_c": current.get("temperature_2m"),
            "apparent_temperature_c": current.get("apparent_temperature"),
            "relative_humidity_percent": current.get("relative_humidity_2m"),
            "precipitation_mm": current.get("precipitation"),
            "cloud_cover_percent": current.get("cloud_cover"),
            "wind_speed_kmh": current.get("wind_speed_10m"),
        },
        "today": {
            "date": first("time"),
            "condition": daily_condition,
            "temperature_max_c": first("temperature_2m_max"),
            "temperature_min_c": first("temperature_2m_min"),
            "precipitation_probability_max_percent": first(
                "precipitation_probability_max"
            ),
        },
    }


TOOL_EXECUTORS: dict[str, Callable[[dict[str, Any]], Any]] = {
    "weather": _weather,
}


def execute_tool_call(call: ToolCall) -> ToolResult:
    executor = TOOL_EXECUTORS.get(call.name)
    if executor is None:
        return ToolResult(
            tool_call_id=call.id,
            name=call.name,
            ok=False,
            response={"ok": False, "error": f"Unknown tool: {call.name}"},
        )
    try:
        response = executor(call.arguments)
        return ToolResult(
            tool_call_id=call.id,
            name=call.name,
            ok=True,
            response=response,
        )
    except Exception as exc:
        return ToolResult(
            tool_call_id=call.id,
            name=call.name,
            ok=False,
            response={"ok": False, "error": f"{type(exc).__name__}: {exc}"},
        )

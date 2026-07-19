from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from webdemo.tools import (
    ToolCall,
    ToolResult,
    _weather,
    execute_tool_call,
    parse_tool_calls,
)


class ToolProtocolTests(unittest.TestCase):
    def test_parses_nested_training_format(self) -> None:
        calls = parse_tool_calls(
            '<TOOL_CALL>{"function":{"name":"weather","arguments":'
            '{"location":"台北","date":"today"}}}</TOOL_CALL>'
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "weather")
        self.assertEqual(calls[0].arguments["location"], "台北")
        openai_call = calls[0].as_openai()
        self.assertEqual(openai_call["type"], "function")
        self.assertEqual(openai_call["function"]["name"], "weather")
        self.assertEqual(
            json.loads(openai_call["function"]["arguments"])["date"], "today"
        )

    def test_parses_flat_proxy_format_with_string_arguments(self) -> None:
        calls = parse_tool_calls(
            '<TOOL_CALL>{"name":"weather","arguments":'
            '"{\\"location\\":\\"高雄\\"}"}</TOOL_CALL>'
        )
        self.assertEqual(calls[0].arguments, {"location": "高雄"})

    def test_unknown_tool_returns_environment_result(self) -> None:
        result = execute_tool_call(
            ToolCall(id="call_test", name="missing", arguments={}, raw={})
        )
        self.assertFalse(result.ok)
        self.assertEqual(result.as_openai_message()["role"], "tool")
        self.assertEqual(result.as_openai_message()["tool_call_id"], "call_test")
        self.assertTrue(result.stitch_message().startswith("<TOOL_RESULT>"))
        self.assertTrue(result.stitch_message().endswith("</TOOL_RESULT>"))

    def test_model_tool_result_keeps_only_spoken_summary(self) -> None:
        result = ToolResult(
            tool_call_id="call_test",
            name="weather",
            ok=True,
            response={
                "ok": True,
                "spoken_summary": "台北今天雷雨。",
                "private_detail": "not for the model",
            },
        )
        message = result.stitch_message()
        self.assertIn("台北今天雷雨", message)
        self.assertIn("只說 spoken_summary", message)
        self.assertIn("請直接用 <SAY> 告訴使用者", message)
        self.assertNotIn("private_detail", message)

    @patch("webdemo.tools._get_json")
    def test_weather_translates_taipei_alias(self, get_json) -> None:
        get_json.side_effect = [
            {
                "results": [
                    {
                        "name": "台北市",
                        "admin1": "台灣",
                        "country": "台灣",
                        "latitude": 25.05,
                        "longitude": 121.53,
                    }
                ]
            },
            {
                "timezone": "Asia/Taipei",
                "current": {
                    "time": "2026-07-17T09:15",
                    "weather_code": 2,
                    "temperature_2m": 30.7,
                },
                "daily": {
                    "time": ["2026-07-17"],
                    "weather_code": [95],
                    "temperature_2m_max": [33.3],
                    "temperature_2m_min": [25.8],
                    "precipitation_probability_max": [97],
                },
            },
        ]
        result = _weather({"location": "台北", "date": "today"})
        self.assertTrue(result["ok"])
        self.assertEqual(result["current"]["condition"], "局部多雲")
        self.assertEqual(
            result["spoken_summary"],
            "台北市今天雷雨，26到33度，降雨機率97%。",
        )
        self.assertEqual(
            result["spoken_segments"],
            ["台北市今天雷雨。", "氣溫26到33度，降雨機率97%。"],
        )
        stitched = ToolResult(
            tool_call_id="call_weather",
            name="weather",
            ok=True,
            response=result,
        ).stitch_message()
        self.assertIn(
            "<SAY>台北市今天雷雨。</SAY>"
            "<SAY>氣溫26到33度，降雨機率97%。</SAY>",
            stitched,
        )
        self.assertEqual(get_json.call_args_list[0].args[1]["name"], "Taipei")


if __name__ == "__main__":
    unittest.main()

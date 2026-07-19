from __future__ import annotations

import json
import os
import traceback
from pathlib import Path

import gradio as gr

from webdemo.runtime import DemoRuntime, TurnSettings


HERE = Path(__file__).resolve().parent
SPECTROGRAM = HERE / "static" / "taste-s-spectrogram.png"
FAVICON = HERE / "static" / "favicon.png"
FONT = HERE / "static" / "NotoSansCJKtc-Regular.otf"

CSS = """
@font-face {
  font-family: "Noto Sans TC Local";
  src: url("__FONT_URL__") format("opentype");
  font-style: normal;
  font-weight: 400;
  font-display: swap;
}
:root {
  --stitch-ink: #171a18;
  --stitch-teal: #087f72;
  --stitch-coral: #d15343;
}
.gradio-container {
  width: 100% !important;
  max-width: 1480px !important;
  margin: 0 auto !important;
  font-family: "Noto Sans TC Local", Inter, ui-sans-serif, system-ui, sans-serif !important;
}
#brand-header {
  border-bottom: 1px solid var(--border-color-primary);
  padding-bottom: 12px;
  margin-bottom: 6px;
}
#brand-header h1 {
  font-size: 24px;
  line-height: 1.2;
  margin: 0;
}
#brand-header p {
  color: var(--body-text-color-subdued);
  margin: 5px 0 0;
}
#speech-chatbot {
  min-height: 520px;
}
#status-line {
  min-height: 42px;
  border-left: 3px solid var(--stitch-teal);
  padding-left: 10px;
}
#spectrogram img {
  object-fit: cover !important;
}
.primary-send {
  min-width: 96px !important;
}
footer {
  display: none !important;
}
@media (max-width: 780px) {
  #speech-chatbot {
    min-height: 430px;
  }
}
""".replace("__FONT_URL__", f"/gradio_api/file={FONT.as_posix()}")


def format_metrics(generated: dict | None, audio: dict | None = None) -> str:
    if not generated:
        return "尚無推論結果"
    lines = [
        f"**Gemma** {generated['generatedTokens']} tokens · "
        f"{generated['tokensPerSecond']:.1f} tok/s · "
        f"{generated['generationSeconds']:.2f} s",
        f"**Codec** {generated['validFrames']} valid frames · "
        f"{generated['invalidFrames']} invalid · "
        f"closed SAY: `{generated['closedSay']}`",
    ]
    if audio:
        lines.append(
            f"**Taste** {audio['durationSeconds']:.2f} s audio · "
            f"{audio['decodeSeconds']:.2f} s decode · {audio['sampleRate']} Hz"
        )
    return "\n\n".join(lines)


def segment_rows(audio: dict | None) -> list[list]:
    if not audio:
        return []
    return [
        [
            segment["index"],
            segment["text"],
            segment["frames"],
            segment["units"],
            round(segment["durationSeconds"], 2),
        ]
        for segment in audio["segments"]
    ]


def build_protocol(generated: dict) -> dict:
    return {
        "validation": {
            "stopped_on_turn_end": generated["stoppedOnTurnEnd"],
            "closed_say": generated["closedSay"],
            "valid_frames": generated["validFrames"],
            "invalid_frames": generated["invalidFrames"],
        },
        "protocol": generated["protocol"],
        "speech_segments": generated["speechSegments"],
    }


def run_turn(
    message: str,
    chat_history: list[dict] | None,
    model_history: list[dict] | None,
    max_new_tokens: int,
    seed: int,
    silence_ms: int,
    runtime: DemoRuntime,
    progress=gr.Progress(track_tqdm=False),
):
    text = str(message or "").strip()
    chat = list(chat_history or [])
    history = list(model_history or [])
    if not text:
        yield (
            "",
            chat,
            history,
            None,
            {},
            "",
            "尚無推論結果",
            [],
            "請輸入訊息。",
        )
        return
    if not runtime.ready:
        raise gr.Error(runtime.status().get("detail", "模型尚未就緒"))

    settings = TurnSettings.from_payload(
        {
            "maxNewTokens": max_new_tokens,
            "seed": seed,
            "silenceMs": silence_ms,
        }
    )
    chat.append({"role": "user", "content": text})
    chat.append({"role": "assistant", "content": "Gemma 正在生成 codec token..."})
    yield (
        "",
        chat,
        history,
        None,
        {},
        "",
        "尚無推論結果",
        [],
        "**Gemma E4B** · 生成中",
    )

    try:
        progress(0.1, desc="Gemma E4B generating codec tokens")
        generated = runtime.generate_turn(text, history, settings)
        chat[-1] = {
            "role": "assistant",
            "content": generated["speechText"] or "未產生可播放的 SAY 內容",
        }
        protocol = build_protocol(generated)
        yield (
            "",
            chat,
            history,
            None,
            protocol,
            generated["rawOutput"],
            format_metrics(generated),
            [],
            "**16× FSQ** · frame 驗證完成，Taste 解碼中",
        )

        progress(0.7, desc="Taste decoding waveform")
        audio = runtime.decode_turn(generated["segmentsForDecode"], settings)
        history.extend(
            [
                {"role": "user", "content": text},
                {
                    "role": "assistant",
                    "content": generated["assistantHistory"],
                },
            ]
        )
        progress(1.0, desc="Ready")
        yield (
            "",
            chat,
            history,
            str(runtime.paths.output / Path(audio["audioUrl"]).name),
            protocol,
            generated["rawOutput"],
            format_metrics(generated, audio),
            segment_rows(audio),
            "**完成** · 音訊已產生",
        )
    except Exception as exc:
        traceback.print_exc()
        chat[-1] = {
            "role": "assistant",
            "content": f"推論失敗：{type(exc).__name__}: {exc}",
        }
        yield (
            "",
            chat,
            history,
            None,
            {},
            "",
            "推論失敗",
            [],
            f"**錯誤** · {type(exc).__name__}: {exc}",
        )


def clear_session():
    return "", [], [], None, {}, "", "尚無推論結果", [], "**待機** · 模型已就緒"


def build_theme():
    return gr.themes.Default(
        primary_hue="teal",
        secondary_hue="orange",
        neutral_hue="gray",
        radius_size="sm",
        font=["Noto Sans TC", "Inter", "ui-sans-serif", "system-ui"],
    )


def build_demo(runtime: DemoRuntime) -> gr.Blocks:
    with gr.Blocks(
        title="STITCH-S Taste Live",
        fill_width=True,
        analytics_enabled=False,
    ) as demo:
        model_history = gr.State([])

        gr.Markdown(
            "# STITCH-S · Taste Live\n"
            "Gemma E4B interleaved codec chat · 16× FSQ · Taste 24 kHz",
            elem_id="brand-header",
        )

        with gr.Row(equal_height=False):
            with gr.Column(scale=7, min_width=480):
                chatbot = gr.Chatbot(
                    label="多輪語音對話",
                    height=560,
                    layout="bubble",
                    placeholder="等待新的對話",
                    buttons=["copy"],
                    elem_id="speech-chatbot",
                )
                with gr.Row():
                    message = gr.Textbox(
                        label="訊息",
                        placeholder="輸入繁體中文訊息",
                        lines=2,
                        max_lines=5,
                        scale=8,
                        autofocus=True,
                    )
                    send = gr.Button(
                        "送出",
                        variant="primary",
                        scale=1,
                        elem_classes="primary-send",
                    )
                gr.Markdown("範例")
                with gr.Row():
                    for example_text in (
                        "今天天氣如何",
                        "請用一句話介紹台灣的夜市文化",
                        "幫我規劃一個週末台北行程",
                    ):
                        example_button = gr.Button(example_text, size="sm")
                        example_button.click(
                            lambda value=example_text: value,
                            outputs=message,
                            queue=False,
                            api_name=False,
                        )

            with gr.Column(scale=5, min_width=360):
                status = gr.Markdown("**待機** · 模型已就緒", elem_id="status-line")
                audio = gr.Audio(
                    label="Taste 合成語音",
                    type="filepath",
                    format="wav",
                    autoplay=True,
                    interactive=False,
                    buttons=["download"],
                )
                metrics = gr.Markdown("尚無推論結果")
                segments = gr.Dataframe(
                    headers=["SAY", "文字", "Frames", "Units", "秒"],
                    datatype=["number", "str", "number", "number", "number"],
                    interactive=False,
                    wrap=True,
                    max_height=220,
                    label="語音段落",
                )

                with gr.Tabs():
                    with gr.Tab("Protocol"):
                        protocol = gr.JSON(label="STITCH-S 結構", open=True)
                    with gr.Tab("Raw Output"):
                        raw_output = gr.Code(
                            label="原始模型輸出",
                            language=None,
                            lines=14,
                            max_lines=22,
                            wrap_lines=True,
                            buttons=["copy"],
                        )

                with gr.Accordion("生成設定", open=False):
                    max_tokens = gr.Slider(
                        256,
                        2048,
                        value=1024,
                        step=256,
                        label="最大生成 token",
                    )
                    seed = gr.Number(value=0, precision=0, minimum=0, label="語音 seed")
                    silence = gr.Slider(
                        0,
                        1000,
                        value=350,
                        step=50,
                        label="段落間隔 (ms)",
                    )
                clear = gr.Button("清空對話", variant="secondary")

        inputs = [
            message,
            chatbot,
            model_history,
            max_tokens,
            seed,
            silence,
        ]
        outputs = [
            message,
            chatbot,
            model_history,
            audio,
            protocol,
            raw_output,
            metrics,
            segments,
            status,
        ]
        def handler(
            prompt_value,
            chat_value,
            history_value,
            max_tokens_value,
            seed_value,
            silence_value,
            progress=gr.Progress(track_tqdm=False),
        ):
            yield from run_turn(
                prompt_value,
                chat_value,
                history_value,
                max_tokens_value,
                seed_value,
                silence_value,
                runtime=runtime,
                progress=progress,
            )

        send.click(handler, inputs=inputs, outputs=outputs, api_name="chat")
        message.submit(handler, inputs=inputs, outputs=outputs, api_name=False)
        clear.click(clear_session, outputs=outputs, api_name="clear")

    return demo


def parse_auth() -> tuple[str, str] | None:
    value = os.environ.get("GRADIO_AUTH", "").strip()
    if not value:
        return None
    if ":" not in value:
        raise ValueError("GRADIO_AUTH must use username:password format")
    return tuple(value.split(":", 1))


def main() -> None:
    runtime = DemoRuntime()
    runtime.load()
    demo = build_demo(runtime)
    share = os.environ.get("GRADIO_SHARE", "1").lower() not in {
        "0",
        "false",
        "no",
    }
    demo.queue(default_concurrency_limit=1, max_size=16).launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("GRADIO_PORT", "7860")),
        share=share,
        auth=parse_auth(),
        show_error=True,
        favicon_path=FAVICON,
        allowed_paths=[str(runtime.paths.output), str(FONT)],
        footer_links=["api", "settings"],
        theme=build_theme(),
        css=CSS,
    )


if __name__ == "__main__":
    main()

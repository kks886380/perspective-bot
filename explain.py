"""請 Claude 看圖和偵測結果，用繪畫的角度寫一段透視解說。

數字（消失點位置、視平線高度）由 perspective.py 算出來，Claude 只負責解釋，
這樣它就算講錯觀點，量測結果也不會錯。
"""

from __future__ import annotations

import base64
import io
import json

import anthropic
from PIL import Image

MODEL = "claude-opus-5-5"

SYSTEM = """你是教藝用透視的繪畫老師，對象是正在學畫的學生。
你會收到一張圖，以及電腦視覺程式量測出的透視資料（JSON）。請用繁體中文寫一段解說。

量測資料的讀法：
- x_ratio、y_ratio 是消失點在圖上的位置比例，0 是左邊或上緣，1 是右邊或下緣，超出 0~1 代表在畫面外。
- converging 為 false 的那組線幾乎平行，不算收斂的消失點。
- horizon.y_ratio 是視平線高度：小於 0.4 表示視平線偏高（俯視感），大於 0.6 表示偏低（仰視感）。
- confidence 是程式對結果的把握。

寫作要求：
- 先用一句話說這張圖是哪一種透視、觀看者大概站在哪裡往哪看。
- 接著說明消失點和視平線的位置造成了什麼視覺效果。
- 最後給兩到三個具體的練習建議，告訴學生臨摹這張圖時先畫什麼、要注意哪些線。
- 量測數字以 JSON 為準，不要自己另外估計位置。
- 如果 confidence 是「低」，或你看圖後認為量測明顯不合理，直接說明這張圖為什麼不容易判斷（例如直線太少、是自然景物），再依你看到的畫面給建議。
- 全文 350 字以內，分成短段落，不要用標題和表格。"""


def _encode(image: Image.Image) -> str:
    img = image.convert("RGB")
    img.thumbnail((1568, 1568))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return base64.standard_b64encode(buf.getvalue()).decode("utf-8")


async def explain(client: anthropic.AsyncAnthropic, image: Image.Image,
                  summary: dict, depth_stats: dict | None) -> str:
    """回傳解說文字；失敗時回傳一句說明原因的話（不讓整個分析因此中斷）。"""
    data = {"perspective": summary}
    if depth_stats:
        data["depth_layer_area"] = depth_stats
    try:
        response = await client.beta.messages.create(
            model=MODEL,
            max_tokens=16000,
            system=SYSTEM,
            output_config={"effort": "medium"},
            # 模型若因安全分類拒答，由 API 自動改用備援模型再試一次
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image",
                     "source": {"type": "base64", "media_type": "image/jpeg", "data": _encode(image)}},
                    {"type": "text",
                     "text": "量測資料：\n" + json.dumps(data, ensure_ascii=False, indent=2)},
                ],
            }],
        )
    except anthropic.AuthenticationError:
        return "（Claude 解說無法使用：API 金鑰無效或尚未設定。）"
    except anthropic.RateLimitError:
        return "（Claude 解說暫時無法使用：請求太頻繁，稍後再試。）"
    except anthropic.APIStatusError as e:
        return f"（Claude 解說失敗：API 回應 {e.status_code}。）"
    except anthropic.APIConnectionError:
        return "（Claude 解說失敗：連不上 API，請檢查網路。）"
    except TypeError as e:
        # SDK 在完全沒有設定金鑰時丟的是 TypeError，不是 API 錯誤
        if "authentication" in str(e):
            return "（尚未設定 Claude API 金鑰，所以沒有文字解說；透視線和深度圖不受影響。）"
        raise

    if response.stop_reason == "refusal":
        return "（Claude 沒有對這張圖提供解說。）"
    text = "".join(block.text for block in response.content if block.type == "text").strip()
    return text or "（Claude 沒有回傳內容。）"

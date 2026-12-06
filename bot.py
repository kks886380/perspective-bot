"""Discord 透視分析 bot。

使用方式（在 Discord 裡）：
  /透視 圖片:<上傳一張圖>
  或對任何含圖片的訊息按右鍵 → 應用程式 → 分析透視

啟動：python bot.py   （先照 README 設定好 .env）
"""

from __future__ import annotations

import asyncio
import io
import os

import anthropic
import discord
from discord import app_commands
from dotenv import load_dotenv
from PIL import Image, ImageOps, UnidentifiedImageError

from depth import depth_layers, warm_up
from explain import explain
from perspective import analyze, draw_overlay, upscale_small

load_dotenv()
TOKEN = os.environ["DISCORD_BOT_TOKEN"]
GUILD_ID = os.environ.get("GUILD_ID")          # 填了的話指令會立刻出現在那個伺服器
MAX_BYTES = 15 * 1024 * 1024
UPLOAD_LIMIT = 4 * 1024 * 1024                 # 回傳的每張圖控制在 4 MB 內（兩張合計遠低於 Discord 上限）

intents = discord.Intents.default()
client = discord.Client(intents=intents)
tree = app_commands.CommandTree(client)
claude = anthropic.AsyncAnthropic()            # 自動讀 ANTHROPIC_API_KEY 或 ant auth login 的登入
busy = asyncio.Semaphore(1)                    # 一次只分析一張，避免電腦被模型吃滿


def _jpeg(image: Image.Image, name: str, max_side: int = 4096) -> discord.File:
    """轉成高畫質 JPEG。Discord 單檔上限 10 MB，超過 UPLOAD_LIMIT 就逐步降畫質或縮圖。"""
    img = image.convert("RGB")
    img.thumbnail((max_side, max_side))
    for quality in (95, 90, 85):
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, subsampling=0)   # subsampling=0：不壓縮色彩，彩色細線比較銳利
        if buf.tell() <= UPLOAD_LIMIT:
            break
    else:
        img.thumbnail((2000, 2000))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
    buf.seek(0)
    return discord.File(buf, filename=name)


def _run_vision(image: Image.Image):
    """比較花時間的運算，放到背景執行緒跑，bot 才不會卡住。"""
    result = analyze(image)
    overlay = draw_overlay(image, result)
    layers, stats = depth_layers(image)
    return result, overlay, layers, stats


async def _analyze_and_reply(interaction: discord.Interaction, attachment: discord.Attachment):
    if not (attachment.content_type or "").startswith("image/"):
        await interaction.response.send_message("請上傳圖片檔（JPG 或 PNG）。", ephemeral=True)
        return
    if attachment.size > MAX_BYTES:
        await interaction.response.send_message("圖片太大了，請用 15 MB 以下的檔案。", ephemeral=True)
        return

    # Discord 規定 3 秒內要回應；先回「思考中」，算完再補上結果
    await interaction.response.defer(thinking=True)
    try:
        raw = await attachment.read()
        image = upscale_small(ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB"))
    except (UnidentifiedImageError, OSError):
        await interaction.followup.send("這個檔案讀不出來，請換一張圖。")
        return

    async with busy:
        try:
            result, overlay, layers, stats = await asyncio.to_thread(_run_vision, image)
        except Exception as error:  # 不讓單一張圖的錯誤讓 bot 停掉
            print("分析失敗:", repr(error))
            await interaction.followup.send("分析這張圖時發生錯誤，請換一張試試。")
            return
        try:
            text = await explain(claude, image, result.summary(), stats)
        except Exception as error:  # 解說失敗不該讓兩張圖也跟著不見
            print("解說失敗:", repr(error))
            text = "（文字解說發生錯誤，這次只提供圖片。）"

    s = result.summary()
    main = discord.Embed(title=f"透視分析：{result.perspective_type}",
                         description=text[:4000], color=0xFFD200)
    conv = [v for v in s["vanishing_points"] if v["converging"]]
    main.add_field(name="收斂的消失點", value=str(len(conv)))
    if s["horizon"]:
        y = s["horizon"]["y_ratio"]
        where = "偏高（俯視感）" if y < 0.4 else "偏低（仰視感）" if y > 0.6 else "接近中間"
        main.add_field(name="視平線", value=f"高度 {y:.0%}，{where}")
    main.add_field(name="可信度", value=result.confidence)
    main.set_image(url="attachment://perspective.jpg")
    main.set_footer(text="彩色線＝指向同一個消失點的線；黃線＝視平線")

    second = discord.Embed(
        title="深度分層",
        description="、".join(f"{name} {ratio:.0%}" for name, ratio in stats.items()),
        color=0x5A8CFF)
    second.set_image(url="attachment://depth.jpg")
    second.set_footer(text="由 Hugging Face 的 Depth Anything V2 模型估計")

    try:
        await interaction.followup.send(
            embeds=[main, second],
            files=[_jpeg(overlay, "perspective.jpg"), _jpeg(layers, "depth.jpg")])
    except discord.HTTPException as error:  # 例如檔案太大被 Discord 拒絕
        print("回傳失敗:", repr(error))
        await interaction.followup.send("結果算好了，但傳回 Discord 時失敗，請換一張小一點的圖試試。")


@tree.command(name="透視", description="上傳一張圖，分析它的透視：消失點、視平線、前中遠景")
@app_commands.rename(image="圖片")
@app_commands.describe(image="要分析的圖（建築、街景、室內效果最好）")
async def perspective_command(interaction: discord.Interaction, image: discord.Attachment):
    await _analyze_and_reply(interaction, image)


@tree.context_menu(name="分析透視")
async def perspective_menu(interaction: discord.Interaction, message: discord.Message):
    images = [a for a in message.attachments if (a.content_type or "").startswith("image/")]
    if not images:
        await interaction.response.send_message("這則訊息沒有圖片。", ephemeral=True)
        return
    await _analyze_and_reply(interaction, images[0])


@client.event
async def setup_hook():
    if GUILD_ID:
        guild = discord.Object(id=int(GUILD_ID))
        tree.copy_global_to(guild=guild)
        await tree.sync(guild=guild)
    else:
        await tree.sync()   # 全域指令最久可能要一小時才出現
    # 啟動時就在背景先把深度模型載入，第一次分析才不用多等
    asyncio.create_task(asyncio.to_thread(warm_up))


@client.event
async def on_ready():
    print(f"已上線：{client.user}（Ctrl+C 可停止）")


if __name__ == "__main__":
    client.run(TOKEN)

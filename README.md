# 透視分析 Discord bot

上傳一張圖，bot 回傳：

1. **透視標示圖**：畫出指向各消失點的線、消失點位置、視平線，並判斷一點／兩點／三點透視
2. **深度分層圖**：把畫面分成前景、中景、遠景
3. **文字解說**：用繪畫老師的角度說明這張圖的透視，並給臨摹建議

## 各部分用了什麼技術

| 檔案 | 做什麼 | 技術 |
| --- | --- | --- |
| `perspective.py` | 找線段、算消失點、畫標示圖 | 傳統電腦視覺：LSD 線段偵測 + RANSAC（不是神經網路） |
| `depth.py` | 估計遠近、分三層 | Hugging Face 模型 Depth Anything V2 Small（在本機執行）+ k-means 分群 |
| `explain.py` | 寫解說 | Claude API（看圖 + 讀量測結果） |
| `bot.py` | Discord 指令、收圖、回覆 | discord.py |
| `demo.py` | 不開 Discord，直接在電腦上跑分析 | |
| `tests/test_synthetic.py` | 用已知答案的合成圖驗證消失點算得對不對 | |

## 第一次設定

環境已經建好在 `.venv` 資料夾。如果換電腦，重建方式：

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\python -m pip install -r requirements.txt
```

接著準備三樣東西，填進 `.env`（把 `.env.example` 複製一份改名為 `.env`）：

1. **DISCORD_BOT_TOKEN**：Discord Developer Portal → New Application → Bot → Reset Token。
   再到 OAuth2 → URL Generator，勾 `bot` 和 `applications.commands`，用產生的連結把 bot 邀進你的測試伺服器。
2. **GUILD_ID**：Discord 設定 → 進階 → 開啟開發者模式，對伺服器圖示按右鍵 → 複製伺服器 ID。
3. **ANTHROPIC_API_KEY**：Claude Console 建立的 API 金鑰。沒填也能跑，只是沒有文字解說。

## 啟動

```powershell
.venv\Scripts\python bot.py
```

也可以直接在檔案總管對 `start_bot.bat` 點兩下啟動，關掉視窗就會停止。

看到「已上線」後，在 Discord 輸入 `/透視` 並附上圖片；或對含圖片的訊息按右鍵 → 應用程式 → 分析透視。

第一次分析會下載深度模型（約 100 MB），會比較慢。

## 不開 Discord 直接測試

```powershell
.venv\Scripts\python demo.py tests\samples\corridor.jpg
```

結果在 `out` 資料夾。加 `--no-depth` 只做透視線。

## 驗證

```powershell
.venv\Scripts\python tests\test_synthetic.py
```

三張合成圖（一點、兩點、三點透視）的消失點和視平線位置都已知，程式算出來的結果要落在誤差範圍內才算通過。

## 已知限制

- 需要畫面中有足夠的直線。建築、街景、室內效果好；自然風景、人物會顯示「可信度：低」。
- 有多棟不同朝向的建築時（例如空拍街景），只會抓到最主要的幾組線。
- 「一點／兩點／三點」是依「有幾個消失點落在離畫面不太遠的地方」判斷的。兩點透視中若有一個消失點非常遠，會被判成一點透視。
- 深度是模型估計的相對遠近，不是實際距離。

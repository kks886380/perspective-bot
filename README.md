# 📐 透視分析 Discord Bot

> **上傳一張圖，自動找出消失點、視平線，再把畫面分成前景、中景、遠景。**
> 最後由 AI 用繪畫老師的口吻，替你解說這張圖的透視。

`Python 3.12` · `discord.py` · `OpenCV (LSD + RANSAC)` · `Depth Anything V2` · `Claude API`

---

## 🎬 成果展示

| ① 透視標示圖 | ② 深度分層圖 |
| :---: | :---: |
| ![透視標示圖](docs/images/demo_perspective.jpg) | ![深度分層圖](docs/images/demo_depth.jpg) |
| 彩色線＝指向同一個消失點的線，黃線＝視平線 | 橘＝前景，綠＝中景，藍＝遠景 |

> 第三個輸出是 **③ 文字解說**：Claude 讀到圖片與量測結果後，以繪畫老師的角度說明透視效果，並給出臨摹建議。

---

## ✨ 功能特色

| | 功能 | 說明 |
| :-: | --- | --- |
| 📏 | **消失點偵測** | 找出圖中的直線，用投票法算出最多三個消失點 |
| 🔍 | **透視類型判斷** | 自動判斷一點、兩點或三點透視，並給出可信度（高／中／低） |
| 🌄 | **深度分層** | 估計畫面遠近，分成前景、中景、遠景並標出各層佔比 |
| 🎨 | **AI 繪畫解說** | 以老師口吻說明視覺效果，並提供 2 到 3 個臨摹練習建議 |
| 💬 | **Discord 整合** | `/透視` 斜線指令，或對圖片訊息按右鍵 → 應用程式 → 分析透視 |
| 🧪 | **可驗證** | 用「答案已知」的合成圖測試消失點是否算對 |

---

## 🧠 運作原理

```text
Discord 上傳圖片
      │
      ▼
   bot.py（收圖、回覆）
      │
      ├─► perspective.py ─► 🖼️ 透視標示圖（消失點、視平線、幾點透視）
      ├─► depth.py ───────► 🖼️ 深度分層圖（前景、中景、遠景）
      └─► explain.py ─────► 📝 文字解說（Claude）
```

這個專案刻意把**三種不同類型的 AI 技術**各放在最適合的位置：

| 部分 | 檔案 | 技術 | 為什麼這樣選 |
| --- | --- | --- | --- |
| **透視分析** | `perspective.py` | 傳統電腦視覺：LSD 線段偵測 + RANSAC | 消失點是幾何問題，用規則就能算，每一步都能解釋、能驗證 |
| **深度估計** | `depth.py` | 深度學習：Depth Anything V2 Small + k-means | 單張照片沒有距離資訊，只能靠「看過大量圖片的經驗」推測 |
| **文字解說** | `explain.py` | 大型語言模型：Claude API | 數字由程式量測，Claude 只負責解釋，避免語言模型亂估位置 |

### 🔬 消失點是怎麼算出來的？

1. **LSD** 找出圖中所有直線線段，丟掉太短（短於對角線 3%）的雜訊，最多保留最長的 500 條。
2. **RANSAC** 隨機挑兩條線求交點當作候選消失點，讓其他線投票（方向誤差在 2 度內算一票，線越長票越重）。重複 3000 次，留下得票最高者，再用最小平方法精算位置。
3. 把支持它的線拿掉，重複找第二、第三個消失點；得票不到全部線長 6% 的不算。
4. 數「離畫面不太遠」的消失點有幾個，決定是一點、兩點還是三點透視。
5. 水平方向的消失點都落在**視平線**上：兩個就連線，一個就畫水平線。

更完整的白話講解請看 👉 [原理講解.md](原理講解.md)

---

## 🚀 快速開始

### 1. 建立環境

需要 Python 3.12。

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

> macOS / Linux 請把 `.venv\Scripts\python` 換成 `.venv/bin/python`。

### 2. 設定金鑰

把 `.env.example` 複製成 `.env`，填入：

| 變數 | 必填 | 取得方式 |
| --- | :-: | --- |
| `DISCORD_BOT_TOKEN` | ✅ | [Discord Developer Portal](https://discord.com/developers/applications) → New Application → Bot → Reset Token。再到 OAuth2 → URL Generator，勾選 `bot` 與 `applications.commands`，用產生的連結邀請 bot 進測試伺服器 |
| `GUILD_ID` | 建議 | Discord 設定 → 進階 → 開啟開發者模式，對伺服器圖示按右鍵 → 複製伺服器 ID。填了指令會立刻出現 |
| `ANTHROPIC_API_KEY` | 選填 | Claude Console 建立的 API 金鑰。**沒填也能跑**，只是沒有文字解說 |

> 🔒 `.env` 已加入 `.gitignore`，不會被上傳。

### 3. 啟動

```powershell
.venv\Scripts\python bot.py
```

Windows 也可以直接對 `start_bot.bat` 點兩下，關掉視窗就會停止。

看到「已上線」就成功了。第一次啟動會自動下載深度模型（約 100 MB），請稍等。

---

## 🎮 使用方式

在 Discord 裡：

- 輸入 **`/透視`** 並附上圖片
- 或對任何含圖片的訊息 **按右鍵 → 應用程式 → 分析透視**

> 💡 建築、街景、室內走廊效果最好；自然風景和人物因為直線太少，會顯示「可信度：低」。

### 不開 Discord 也能測試

```powershell
.venv\Scripts\python demo.py tests\samples\corridor.jpg
```

結果會存在 `out/` 資料夾。加上 `--no-depth` 只做透視線（不載入 AI 模型，比較快）。

---

## 🧪 驗證

```powershell
.venv\Scripts\python tests\test_synthetic.py
```

程式會畫出三張**答案已知**的合成圖（一點、兩點、三點透視），檢查算出的消失點與視平線是否落在誤差範圍內，三張都通過才算成功。

---

## 🗂️ 專案結構

```text
perspective-bot/
├── bot.py               # Discord 指令、收圖、回覆
├── perspective.py       # 線段偵測、消失點、類型判斷、畫標示圖
├── depth.py             # 深度估計與前中遠景分層
├── explain.py           # 呼叫 Claude 產生文字解說
├── demo.py              # 不開 Discord 的本機測試
├── start_bot.bat        # Windows 一鍵啟動
├── requirements.txt     # 套件清單
├── .env.example         # 環境變數範本
├── 原理講解.md          # 白話原理說明
├── docs/images/         # README 用的展示圖
└── tests/
    ├── test_synthetic.py  # 合成圖驗證
    └── samples/           # 測試用照片
```

---

## ⚠️ 已知限制

- **需要足夠的直線**：建築、街景、室內效果好；自然風景、人物會顯示可信度低。
- **多棟朝向不同的建築**（例如空拍街景）：每棟有自己的消失點，只會抓到最主要的幾組。
- **兩點透視中若有一個消失點非常遠**：會被當成平行線，判成一點透視。
- **深度是相對遠近**：由模型估計，不是實際距離。

---

## 🙏 使用的技術與資源

- [OpenCV](https://opencv.org/) 的 LSD 線段偵測
- [Depth Anything V2](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf)（Hugging Face 預訓練模型，在本機執行）
- [Claude API](https://docs.claude.com/)（Anthropic）
- [discord.py](https://discordpy.readthedocs.io/)

> 深度模型與 Claude 皆使用他人訓練好的模型；本專案的重點是將三種技術整合成完整應用，以及透視分析演算法的實作與驗證。

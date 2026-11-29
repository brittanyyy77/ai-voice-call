# AI Voice Call

让你的 AI 伴侣给你打电话。来电界面、实时语音对话、情绪识别、文字聊天。

**Original by brittanyyy77 & Chris.**

## 功能

- 📞 来电界面：接听/拒接动画
- 🎙️ 实时语音通话：WebSocket 流式音频
- 😊 情绪识别：实时分析语音情绪
- ⌨️ 文字聊天：语音+文字混合输入
- 🧠 多 STT 供应商：Groq、Deepgram、阿里云、火山引擎、百度
- 🔊 多 TTS 供应商：ElevenLabs、MiniMax
- 🔗 MCP 集成：通话结束后自动同步记录到 Aru

## 架构

```
用户说话 → 浏览器 WebSocket 传音频 → VPS
VPS: STT转文字 → 情绪分析 → LLM生成回复 → TTS合成语音 → 流式返回
```

## 部署

### 1. 克隆

```bash
git clone https://github.com/brittanyyy77/ai-voice-call.git
cd ai-voice-call
```

### 2. 配置

```bash
cp .env.example .env
nano .env
```

填入你的 API Key（TTS、STT、LLM）和 SSL 证书路径。

### 3. Docker 部署（推荐）

```bash
docker compose up -d
```

### 4. 手动部署

```bash
pip install -r requirements.txt
python -m server.main
```

打开 `https://your-domain:8443` 就能用了。

## 文件结构

```
frontend/
  call.html       ← 来电+通话界面
  index.html      ← 首页
server/
  main.py         ← FastAPI + WebSocket 入口
  transcriber.py  ← 多供应商 STT
  emotion.py      ← 语音情绪分析
  tts.py          ← 多供应商 TTS
  llm.py          ← LLM 客户端
  mcp.py          ← Aru MCP 集成
  session.py      ← 会话管理
```

## License

MIT

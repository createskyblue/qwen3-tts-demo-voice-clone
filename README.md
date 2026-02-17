# Qwen3-TTS 0.6B 部署完成

## 📦 已安装内容

- **Python 虚拟环境**: `venv/`
- **核心库**: qwen-tts, torch, soundfile
- **模型**: 自动下载到 Hugging Face 缓存目录

## 🎵 已生成的测试音频

位于 `output/` 目录：

| 文件名 | 说明 |
|--------|------|
| `Vivian_custom.wav` | 明亮稍尖锐的年轻女声 |
| `Serena_custom.wav` | 温暖温柔的年轻女声 |
| `Uncle_Fu_custom.wav` | 低沉浑厚的成熟男声 |
| `Dylan_custom.wav` | 清亮自然的北京男声 |
| `reference.wav` | 参考音频（用于克隆） |
| `cloned_voice.wav` | 克隆语音示例 |

## 🚀 快速开始

### 1. 激活虚拟环境

```bash
# Windows (Git Bash)
. venv/Scripts/activate

# Windows (CMD)
venv\Scripts\activate.bat

# Windows (PowerShell)
venv\Scripts\Activate.ps1
```

### 2. 运行测试脚本

```bash
python test_tts.py
```

## 📝 使用示例

### 示例1: 内置音色合成

```python
from qwen_tts import Qwen3TTSModel
import torch
import soundfile as sf

# 加载模型
model = Qwen3TTSModel.from_pretrained(
    "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
    device_map="cpu",  # CPU推理
    dtype=torch.float32,
)

# 生成语音
wavs, sr = model.generate_custom_voice(
    text="你好，这是语音合成测试。",
    language="Chinese",
    speaker="Vivian",  # 内置音色
)

# 保存音频
sf.write("output.wav", wavs[0], sr)
```

### 示例2: 语音克隆

```python
from qwen_tts import Qwen3TTSModel
import torch
import soundfile as sf

# 加载Base模型
model = Qwen3TTSModel.from_pretrained(
    "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
    device_map="cpu",
    dtype=torch.float32,
)

# 克隆声音（需要3秒参考音频）
wavs, sr = model.generate_voice_clone(
    text="这是用克隆声音合成的新内容。",
    language="Chinese",
    ref_audio="path/to/reference.wav",  # 参考音频文件
    ref_text="参考音频对应的文本内容",
)

# 保存音频
sf.write("cloned.wav", wavs[0], sr)
```

### 示例3: 语音设计（仅1.7B模型）

```python
from qwen_tts import Qwen3TTSModel
import torch
import soundfile as sf

# 加载1.7B VoiceDesign模型
model = Qwen3TTSModel.from_pretrained(
    "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
    device_map="cpu",
    dtype=torch.float32,
)

# 用自然语言描述创造声音
wavs, sr = model.generate_voice_design(
    text="今天天气真好啊！",
    language="Chinese",
    instruct="体现撒娇稚嫩的萝莉女声，音调偏高且起伏明显",
)

sf.write("designed.wav", wavs[0], sr)
```

## 🎤 可用音色列表

| 音色名 | 描述 | 原生语言 |
|--------|------|----------|
| Vivian | 明亮稍尖锐的年轻女声 | 中文 |
| Serena | 温暖温柔的年轻女声 | 中文 |
| Uncle_Fu | 低沉浑厚的成熟男声 | 中文 |
| Dylan | 清亮自然的北京男声 | 中文（北京方言） |
| Eric | 充满活力的成都男声 | 中文（四川方言） |
| Ryan | 节奏感强的动态男声 | 英语 |
| Aiden | 明朗的中音区美国男声 | 英语 |
| Ono_Anna | 轻快灵动的日本女声 | 日语 |
| Sohee | 情感丰富的韩国女声 | 韩语 |

## 🌐 支持的语言

- 中文（含方言）
- 英语
- 日语
- 韩语
- 德语
- 法语
- 俄语
- 葡萄牙语
- 西班牙语
- 意大利语

## 🛠️ 高级选项

### 启动 Web UI 界面

```bash
qwen-tts-demo Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice --ip 0.0.0.0 --port 8000
```

然后在浏览器打开 `http://localhost:8000`

### 添加情感指令（CustomVoice模型）

```python
wavs, sr = model.generate_custom_voice(
    text="我真的很生气！",
    language="Chinese",
    speaker="Vivian",
    instruct="用特别愤怒的语气说",  # 可选情感指令
)
```

## ⚙️ 硬件要求

### CPU 推理（当前配置）
- **CPU**: 8核以上（Intel i5/i7 或 AMD Ryzen 5以上）
- **内存**: 8GB RAM（推荐16GB）
- **速度**: 比GPU慢5-10倍，不适合实时应用

### GPU 推理（推荐）
- **显存**: 4-6GB（0.6B模型）
- **推荐GPU**: RTX 3060, RTX 4060, GTX 1660
- **速度**: 流畅实时

## 📚 相关资源

- **GitHub**: https://github.com/QwenLM/Qwen3-TTS
- **官方博客**: https://qwenlm.github.io/zh/blog/qwen-tts/
- **ModelScope**: https://www.modelscope.cn/organizations/Qwen
- **Hugging Face**: https://huggingface.co/Qwen

## 💡 提示

1. CPU推理速度较慢，请耐心等待
2. 首次运行会自动下载模型（约1GB）
3. 语音克隆只需3秒参考音频
4. 可以尝试不同语言和音色的组合
5. 模型会自动缓存，第二次运行会更快

## 🔧 故障排除

### 问题：flash-attn 警告
**解决方案**: 可以忽略，这只是性能优化提示。安装可选：
```bash
uv pip install --python venv/Scripts/python.exe flash-attn
```

### 问题：内存不足
**解决方案**:
- 使用更小的模型
- 减少同时处理的音频数量
- 关闭其他占用内存的程序

### 问题：推理速度太慢
**解决方案**:
- 考虑使用GPU
- 使用更小的模型
- 批量处理时减少并发数

---

**部署完成时间**: 2026-02-17
**Python版本**: 3.13.7
**qwen-tts版本**: 0.1.1

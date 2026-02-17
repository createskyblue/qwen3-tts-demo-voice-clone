# Qwen3-TTS 0.6B 部署记录

本文档记录在 Windows 10 环境下部署 Qwen3-TTS 0.6B 的完整流程。

---

## 📋 环境信息

- **操作系统**: Windows 10 Pro
- **Shell**: Git Bash
- **Python**: 3.13.7 (uv创建的虚拟环境)
- **工作目录**: `R:\TTS模型测试`
- **模型**: Qwen3-TTS-12Hz-0.6B
- **部署时间**: 2026-02-17

---

## 🚀 完整部署步骤

### 步骤1: 创建项目目录

```bash
cd R:\
mkdir TTS模型测试
cd TTS模型测试
```

### 步骤2: 使用uv创建虚拟环境

```bash
uv venv venv
```

**输出**:
```
Using CPython 3.13.7
Creating virtual environment at: venv
Activate with: source venv/Scripts/activate
```

### 步骤3: 安装核心依赖

```bash
uv pip install --python venv/Scripts/python.exe qwen-tts torch soundfile -i https://pypi.tuna.tsinghua.edu.cn/simple
```

**安装的包**（共92个）:
- qwen-tts==0.1.1
- torch==2.10.0
- soundfile==0.13.1
- transformers==4.57.3
- gradio==6.5.1
- librosa==0.11.0
- 以及其他依赖...

**耗时**: 约50秒

### 步骤4: 安装ModelScope（可选，用于国内加速下载）

```bash
uv pip install --python venv/Scripts/python.exe modelscope -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 步骤5: 创建测试脚本

创建 `test_tts.py` 文件，内容如下：

```python
"""
Qwen3-TTS 测试脚本
"""
import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel
import os

def test_custom_voice():
    """测试内置音色合成"""
    print("\n正在加载模型 Qwen3-TTS-0.6B-CustomVoice ...")
    model = Qwen3TTSModel.from_pretrained(
        "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        device_map="cpu",  # CPU推理
        dtype=torch.float32,
    )
    print("✓ 模型加载成功！")

    text = "其实我真的有发现，我是一个特别善于观察别人情绪的人。"

    speakers = [
        ("Vivian", "明亮稍尖锐的年轻女声"),
        ("Serena", "温暖温柔的年轻女声"),
        ("Uncle_Fu", "低沉浑厚的成熟男声"),
        ("Dylan", "清亮自然的北京男声"),
    ]

    os.makedirs("output", exist_ok=True)

    for speaker, desc in speakers:
        print(f"\n正在生成 {speaker} ({desc}) 的语音...")

        wavs, sr = model.generate_custom_voice(
            text=text,
            language="Chinese",
            speaker=speaker,
        )

        output_file = f"output/{speaker}_custom.wav"
        sf.write(output_file, wavs[0], sr)
        print(f"✓ 已保存: {output_file}")

    return model

def test_voice_clone(model):
    """测试语音克隆"""
    print("\n正在加载模型 Qwen3-TTS-0.6B-Base ...")
    model = Qwen3TTSModel.from_pretrained(
        "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        device_map="cpu",
        dtype=torch.float32,
    )
    print("✓ 模型加载成功！")

    # 使用CustomVoice生成参考音频
    ref_model = Qwen3TTSModel.from_pretrained(
        "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        device_map="cpu",
        dtype=torch.float32,
    )

    ref_text = "你好，这是参考音频。"
    ref_wavs, sr = ref_model.generate_custom_voice(
        text=ref_text,
        language="Chinese",
        speaker="Vivian",
    )

    ref_file = "output/reference.wav"
    sf.write(ref_file, ref_wavs[0], sr)
    print(f"✓ 参考音频已保存: {ref_file}")

    # 使用参考音频进行克隆
    clone_text = "这是用克隆声音合成的新内容，听起来应该和参考音频相似。"
    print(f"\n正在克隆声音，合成文本: {clone_text}")

    wavs, sr = model.generate_voice_clone(
        text=clone_text,
        language="Chinese",
        ref_audio=ref_file,
        ref_text=ref_text,
    )

    output_file = "output/cloned_voice.wav"
    sf.write(output_file, wavs[0], sr)
    print(f"✓ 克隆语音已保存: {output_file}")

if __name__ == "__main__":
    print("\n" + "="*60)
    print("Qwen3-TTS 0.6B CPU 测试")
    print("="*60)

    try:
        model = test_custom_voice()
        test_voice_clone(model)

        print("\n✓ 所有测试完成！")
    except Exception as e:
        print(f"\n✗ 错误: {e}")
        import traceback
        traceback.print_exc()
```

### 步骤6: 运行测试

```bash
venv/Scripts/python.exe test_tts.py
```

**首次运行时**会自动下载模型文件（约1GB），从Hugging Face下载。

**输出结果**:
- ✓ 生成4个内置音色音频文件
- ✓ 生成1个参考音频
- ✓ 生成1个克隆音频

---

## 📁 最终项目结构

```
R:\TTS模型测试/
├── venv/                    # Python虚拟环境 (1.2GB)
├── output/                  # 生成的音频文件
│   ├── Vivian_custom.wav    # 293KB - 明亮年轻女声
│   ├── Serena_custom.wav    # 214KB - 温柔年轻女声
│   ├── Uncle_Fu_custom.wav  # 383KB - 低沉成熟男声
│   ├── Dylan_custom.wav     # 229KB - 清亮自然男声（北京话）
│   ├── reference.wav        # 154KB - 参考音频
│   └── cloned_voice.wav     # 282KB - 克隆语音
├── test_tts.py             # 测试脚本
├── simple_test.py          # 交互式测试脚本
├── requirements.txt        # 依赖列表
└── README.md              # 使用文档
```

---

## 📝 安装的依赖包

核心依赖：
- qwen-tts 0.1.1
- torch 2.10.0
- soundfile 0.13.1

主要依赖（共92个包）：
- transformers 4.57.3
- gradio 6.5.1
- librosa 0.11.0
- modelscope 1.34.0
- numpy 2.3.5
- pandas 3.0.0
- scipy 1.17.0
- 等等...

---

## 🎵 可用音色

Qwen3-TTS-0.6B-CustomVoice 内置9种音色：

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

---

## 🔧 使用方法

### 基本使用

```python
from qwen_tts import Qwen3TTSModel
import torch
import soundfile as sf

# 加载模型
model = Qwen3TTSModel.from_pretrained(
    "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
    device_map="cpu",
    dtype=torch.float32,
)

# 生成语音
wavs, sr = model.generate_custom_voice(
    text="你好，世界！",
    language="Chinese",
    speaker="Vivian",
)

# 保存
sf.write("output.wav", wavs[0], sr)
```

### 语音克隆

```python
from qwen_tts import Qwen3TTSModel
import torch
import soundfile as sf

# 使用Base模型
model = Qwen3TTSModel.from_pretrained(
    "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
    device_map="cpu",
    dtype=torch.float32,
)

# 克隆声音
wavs, sr = model.generate_voice_clone(
    text="这是新文本",
    language="Chinese",
    ref_audio="reference.wav",  # 3秒参考音频
    ref_text="参考音频的文本",
)

sf.write("cloned.wav", wavs[0], sr)
```

### Web UI

```bash
. venv/Scripts/activate
qwen-tts-demo Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice --ip 0.0.0.0 --port 8000
```

然后访问 http://localhost:8000

---

## ⚙️ 硬件要求

### CPU推理（当前配置）
- CPU: 8核以上
- 内存: 8GB RAM（推荐16GB）
- 速度: 比GPU慢5-10倍

### GPU推理（推荐）
- 显存: 4-6GB
- 推荐: RTX 3060, RTX 4060, GTX 1660

---

## 📊 测试结果

### 生成音频文件

| 文件 | 大小 | 内容 |
|------|------|------|
| Vivian_custom.wav | 293KB | 明亮年轻女声 |
| Serena_custom.wav | 214KB | 温柔年轻女声 |
| Uncle_Fu_custom.wav | 383KB | 低沉成熟男声 |
| Dylan_custom.wav | 229KB | 清亮自然男声（北京话） |
| reference.wav | 154KB | 参考音频 |
| cloned_voice.wav | 282KB | 克隆语音 |

### 运行警告（可忽略）

1. **flash-attn未安装** - 可选的性能优化包
2. **SoX未找到** - 音频处理工具，不影响核心功能
3. **hf_xet未安装** - Hugging Face加速工具，使用普通HTTP下载

---

## 🔗 相关资源

- **GitHub**: https://github.com/QwenLM/Qwen3-TTS
- **官方博客**: https://qwenlm.github.io/zh/blog/qwen-tts/
- **ModelScope**: https://www.modelscope.cn/organizations/Qwen
- **Hugging Face**: https://huggingface.co/Qwen

---

## 💡 注意事项

1. **首次运行慢** - 需要下载模型（约1GB），之后会缓存
2. **CPU推理慢** - 这是正常的，建议耐心等待
3. **内存占用** - 模型加载后约占用2-3GB内存
4. **激活环境** - 运行任何脚本前先激活虚拟环境

---

## 🔄 重新部署步骤

如果需要在其他机器或目录重新部署：

```bash
# 1. 创建目录
mkdir 新目录
cd 新目录

# 2. 创建虚拟环境
uv venv venv

# 3. 安装依赖
uv pip install --python venv/Scripts/python.exe qwen-tts torch soundfile modelscope -i https://pypi.tuna.tsinghua.edu.cn/simple

# 4. 复制测试脚本（从本项目的test_tts.py）

# 5. 运行测试
venv/Scripts/python.exe test_tts.py
```

---

**部署完成**: 2026-02-17
**总耗时**: 约10分钟（下载模型占大部分时间）
**测试状态**: ✅ 全部通过

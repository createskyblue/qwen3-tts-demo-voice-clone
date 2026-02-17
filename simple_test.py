"""
Qwen3-TTS 简单交互式测试
快速测试自定义文本和语音克隆
"""
import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel
import os

# 创建输出目录
os.makedirs("output", exist_ok=True)

print("\n" + "="*60)
print("Qwen3-TTS 简单测试工具")
print("="*60)

# 选择功能
print("\n请选择功能：")
print("1. 内置音色合成")
print("2. 语音克隆")

choice = input("\n输入选项 (1/2): ").strip()

if choice == "1":
    # 内置音色合成
    print("\n--- 内置音色合成 ---")
    print("\n可用音色：")
    print("  Vivian    - 明亮稍尖锐的年轻女声")
    print("  Serena    - 温暖温柔的年轻女声")
    print("  Uncle_Fu  - 低沉浑厚的成熟男声")
    print("  Dylan     - 清亮自然的北京男声")
    print("  Eric      - 充满活力的成都男声（四川话）")
    print("  Ryan      - 节奏感强的动态男声（英语）")

    speaker = input("\n选择音色 (默认: Vivian): ").strip() or "Vivian"
    text = input("输入要合成的文本: ").strip()

    if not text:
        text = "你好，这是语音合成测试。"

    print(f"\n正在生成 {speaker} 的语音...")
    print("提示：CPU推理较慢，请耐心等待...")

    model = Qwen3TTSModel.from_pretrained(
        "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        device_map="cpu",
        dtype=torch.float32,
    )

    wavs, sr = model.generate_custom_voice(
        text=text,
        language="Chinese",
        speaker=speaker,
    )

    filename = f"output/{speaker}_test.wav"
    sf.write(filename, wavs[0], sr)
    print(f"\n✓ 已保存: {filename}")

elif choice == "2":
    # 语音克隆
    print("\n--- 语音克隆 ---")
    print("\n提示：准备一个3秒左右的音频文件作为参考")

    ref_audio = input("参考音频文件路径: ").strip()
    ref_text = input("参考音频对应的文本: ").strip()
    new_text = input("要合成的新文本: ").strip()

    if not ref_audio or not ref_text or not new_text:
        print("\n错误：所有字段都必须填写！")
        exit(1)

    if not os.path.exists(ref_audio):
        print(f"\n错误：找不到文件 {ref_audio}")
        exit(1)

    print("\n正在克隆声音...")
    print("提示：CPU推理较慢，请耐心等待...")

    model = Qwen3TTSModel.from_pretrained(
        "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        device_map="cpu",
        dtype=torch.float32,
    )

    wavs, sr = model.generate_voice_clone(
        text=new_text,
        language="Chinese",
        ref_audio=ref_audio,
        ref_text=ref_text,
    )

    filename = "output/cloned_test.wav"
    sf.write(filename, wavs[0], sr)
    print(f"\n✓ 已保存: {filename}")

else:
    print("\n无效的选项！")

print("\n" + "="*60)
print("测试完成！")
print("="*60)

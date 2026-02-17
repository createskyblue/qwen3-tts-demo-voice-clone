"""
Qwen3-TTS 测试脚本
测试内置音色和语音克隆功能
"""
import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel
import os

def test_custom_voice():
    """测试内置音色合成"""
    print("\n" + "="*60)
    print("测试1: 内置音色合成")
    print("="*60)

    # 加载模型（使用CPU）
    print("\n正在加载模型 Qwen3-TTS-0.6B-CustomVoice ...")
    model = Qwen3TTSModel.from_pretrained(
        "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        device_map="cpu",  # 使用CPU
        dtype=torch.float32,  # CPU使用float32
    )
    print("✓ 模型加载成功！")

    # 测试文本
    text = "其实我真的有发现，我是一个特别善于观察别人情绪的人。"

    # 内置音色列表
    speakers = [
        ("Vivian", "明亮稍尖锐的年轻女声"),
        ("Serena", "温暖温柔的年轻女声"),
        ("Uncle_Fu", "低沉浑厚的成熟男声"),
        ("Dylan", "清亮自然的北京男声"),
    ]

    # 创建输出目录
    os.makedirs("output", exist_ok=True)

    # 生成不同音色的语音
    for speaker, desc in speakers:
        print(f"\n正在生成 {speaker} ({desc}) 的语音...")

        wavs, sr = model.generate_custom_voice(
            text=text,
            language="Chinese",
            speaker=speaker,
        )

        # 保存音频
        output_file = f"output/{speaker}_custom.wav"
        sf.write(output_file, wavs[0], sr)
        print(f"✓ 已保存: {output_file}")

    return model

def test_voice_clone(model):
    """测试语音克隆"""
    print("\n" + "="*60)
    print("测试2: 语音克隆")
    print("="*60)
    print("\n注意：语音克隆需要 Base 模型，正在重新加载...")

    # 重新加载Base模型
    print("正在加载模型 Qwen3-TTS-0.6B-Base ...")
    model = Qwen3TTSModel.from_pretrained(
        "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        device_map="cpu",
        dtype=torch.float32,
    )
    print("✓ 模型加载成功！")

    # 使用内置音色作为参考音频
    print("\n正在使用 Vivian 音色作为参考进行克隆...")
    print("（实际使用时，你可以提供任意3秒的音频文件）")

    # 这里我们先生成一个参考音频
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

    # 保存参考音频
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

def main():
    print("\n" + "="*60)
    print("Qwen3-TTS 0.6B CPU 测试")
    print("="*60)
    print("\n提示：CPU推理速度较慢，请耐心等待...")

    try:
        # 测试内置音色
        model = test_custom_voice()

        # 测试语音克隆
        test_voice_clone(model)

        print("\n" + "="*60)
        print("✓ 所有测试完成！")
        print("="*60)
        print("\n生成的音频文件保存在 output/ 目录下：")
        print("  - Vivian_custom.wav    (明亮年轻女声)")
        print("  - Serena_custom.wav   (温柔年轻女声)")
        print("  - Uncle_Fu_custom.wav (低沉成熟男声)")
        print("  - Dylan_custom.wav    (清亮自然男声)")
        print("  - reference.wav       (参考音频)")
        print("  - cloned_voice.wav    (克隆语音)")
        print("\n你可以播放这些音频文件来测试效果！")

    except Exception as e:
        print(f"\n✗ 错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

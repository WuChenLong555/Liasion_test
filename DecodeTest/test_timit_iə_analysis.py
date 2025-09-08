#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TIMIT音素'iə'分析测试脚本
用于快速测试和验证功能
"""

import torch
import torchaudio
import numpy as np
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
from pathlib import Path
import json
from phonemizer import phonemize
from phonemizer.separator import Separator
import logging
import time

def text_to_phones_wav2vec2(text: str) -> str:
    """使用 phonemizer 将文本转换为音素序列"""
    text = text.lower()  # 转小写
    phones_str = phonemize(
        text,
        language='en-us',
        backend='espeak',
        separator=Separator(phone='-', word=' '),  # 单词间空格，音素间-分隔
        strip=True
    )
    return phones_str

def contains_iə_phoneme(phones_str: str) -> bool:
    """检查音素序列是否包含'iə'"""
    phones_list = [p for w in phones_str.split() for p in w.split('-')]
    return 'iə' in phones_list

def test_single_file():
    """测试单个文件的处理"""
    print("="*60)
    print("TIMIT音素'iə'分析测试")
    print("="*60)
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 加载模型
    print("正在加载模型...")
    model_name = "facebook/wav2vec2-lv-60-espeak-cv-ft"
    processor = Wav2Vec2Processor.from_pretrained(model_name)
    model = Wav2Vec2ForCTC.from_pretrained(model_name).to(device)
    model.eval()
    
    # 设置测试路径
    timit_base_path = Path(r"D:\study\研究生\研究方向\新的文件\数据集\TIMIT 方言录音数据集\data\lisa\data\timit\raw\TIMIT\TRAIN\DR3")
    
    # 查找第一个说话人文件夹
    speaker_dirs = [d for d in timit_base_path.iterdir() if d.is_dir()]
    if not speaker_dirs:
        print("未找到说话人文件夹！")
        return
    
    speaker_dir = speaker_dirs[0]
    print(f"测试说话人: {speaker_dir.name}")
    
    # 查找第一个WAV文件
    wav_files = list(speaker_dir.glob("*.WAV"))
    if not wav_files:
        print("未找到WAV文件！")
        return
    
    wav_file = wav_files[0]
    txt_file = wav_file.with_suffix('.TXT')
    
    print(f"测试文件: {wav_file.name}")
    
    try:
        # 读取音频
        print("读取音频文件...")
        waveform, sample_rate = torchaudio.load(str(wav_file))
        if sample_rate != 16000:
            waveform = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000)(waveform)
        print(f"音频信息: 采样率={sample_rate}, 形状={waveform.shape}")
        
        # 读取文本
        if txt_file.exists():
            with open(txt_file, 'r', encoding='utf-8') as f:
                original_text = f.read().strip()
            print(f"原始文本: {original_text}")
        else:
            print("文本文件不存在，使用示例文本")
            original_text = "SHE HAD YOUR DARK SUIT IN GREASY WASH WATER ALL YEAR"
        
        # 转换为音素
        print("转换为音素...")
        original_phones = text_to_phones_wav2vec2(original_text)
        print(f"音素序列: {original_phones}")
        
        # 检查是否包含'iə'
        has_iə = contains_iə_phoneme(original_phones)
        print(f"包含音素'iə': {'是' if has_iə else '否'}")
        
        # 模型推理
        print("执行模型推理...")
        inputs = processor(waveform.squeeze().numpy(), sampling_rate=16000, return_tensors="pt", padding=True)
        input_values = inputs.input_values.to(device)
        
        with torch.no_grad():
            logits = model(input_values).logits
        
        # 解码
        predicted_ids = torch.argmax(logits, dim=-1)
        decoded_text = processor.batch_decode(predicted_ids)[0]
        print(f"解码文本: {decoded_text}")
        
        # 计算置信度
        probabilities = torch.softmax(logits, dim=-1)[0]
        max_probs, _ = torch.max(probabilities, dim=-1)
        avg_confidence = torch.mean(max_probs).item()
        print(f"平均置信度: {avg_confidence:.4f}")
        
        # 计算准确率
        def calculate_accuracy(target, predicted):
            from difflib import SequenceMatcher
            target_chars = list(target.upper().replace(' ', ''))
            predicted_chars = list(predicted.upper().replace(' ', ''))
            similarity = SequenceMatcher(None, target_chars, predicted_chars).ratio()
            return similarity
        
        accuracy = calculate_accuracy(original_text, decoded_text)
        print(f"准确率: {accuracy:.4f}")
        
        # 保存测试结果
        test_result = {
            "speaker": speaker_dir.name,
            "wav_file": wav_file.name,
            "original_text": original_text,
            "original_phones": original_phones,
            "decoded_text": decoded_text,
            "has_iə": has_iə,
            "accuracy": accuracy,
            "avg_confidence": avg_confidence,
            "audio_duration": waveform.shape[1] / 16000,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        
        with open("test_timit_result.json", "w", encoding="utf-8") as f:
            json.dump(test_result, f, ensure_ascii=False, indent=2)
        
        print(f"\n测试结果已保存到: test_timit_result.json")
        print("="*60)
        
        return test_result
        
    except Exception as e:
        print(f"测试过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
        return None

def test_multiple_files(max_files=5):
    """测试多个文件"""
    print("="*60)
    print("多文件测试")
    print("="*60)
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 加载模型
    model_name = "facebook/wav2vec2-lv-60-espeak-cv-ft"
    processor = Wav2Vec2Processor.from_pretrained(model_name)
    model = Wav2Vec2ForCTC.from_pretrained(model_name).to(device)
    model.eval()
    
    # 设置路径
    timit_base_path = Path(r"D:\study\研究生\研究方向\新的文件\数据集\TIMIT 方言录音数据集\data\lisa\data\timit\raw\TIMIT\TRAIN\DR3")
    
    results = {}
    processed_count = 0
    iə_count = 0
    
    # 遍历说话人文件夹
    for speaker_dir in timit_base_path.iterdir():
        if not speaker_dir.is_dir() or processed_count >= max_files:
            break
            
        speaker_name = speaker_dir.name
        print(f"处理说话人: {speaker_name}")
        
        # 处理该说话人的文件
        wav_files = list(speaker_dir.glob("*.WAV"))
        for wav_file in wav_files[:2]:  # 每个说话人最多处理2个文件
            if processed_count >= max_files:
                break
                
            try:
                txt_file = wav_file.with_suffix('.TXT')
                
                # 读取音频
                waveform, sample_rate = torchaudio.load(str(wav_file))
                if sample_rate != 16000:
                    waveform = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000)(waveform)
                
                # 读取文本
                if txt_file.exists():
                    with open(txt_file, 'r', encoding='utf-8') as f:
                        original_text = f.read().strip()
                else:
                    continue
                
                # 转换为音素
                original_phones = text_to_phones_wav2vec2(original_text)
                
                # 检查是否包含'iə'
                has_iə = contains_iə_phoneme(original_phones)
                if has_iə:
                    iə_count += 1
                    print(f"  找到包含'iə'的文件: {wav_file.name}")
                
                # 模型推理
                inputs = processor(waveform.squeeze().numpy(), sampling_rate=16000, return_tensors="pt", padding=True)
                input_values = inputs.input_values.to(device)
                
                with torch.no_grad():
                    logits = model(input_values).logits
                
                # 解码
                predicted_ids = torch.argmax(logits, dim=-1)
                decoded_text = processor.batch_decode(predicted_ids)[0]
                
                # 计算置信度
                probabilities = torch.softmax(logits, dim=-1)[0]
                max_probs, _ = torch.max(probabilities, dim=-1)
                avg_confidence = torch.mean(max_probs).item()
                
                # 计算准确率
                def calculate_accuracy(target, predicted):
                    from difflib import SequenceMatcher
                    target_chars = list(target.upper().replace(' ', ''))
                    predicted_chars = list(predicted.upper().replace(' ', ''))
                    similarity = SequenceMatcher(None, target_chars, predicted_chars).ratio()
                    return similarity
                
                accuracy = calculate_accuracy(original_text, decoded_text)
                
                # 保存结果
                file_key = f"{speaker_name}_{wav_file.stem}"
                results[file_key] = {
                    "speaker": speaker_name,
                    "wav_file": wav_file.name,
                    "original_text": original_text,
                    "original_phones": original_phones,
                    "decoded_text": decoded_text,
                    "has_iə": has_iə,
                    "accuracy": accuracy,
                    "avg_confidence": avg_confidence,
                    "audio_duration": waveform.shape[1] / 16000
                }
                
                processed_count += 1
                print(f"  处理完成: {wav_file.name} (准确率: {accuracy:.4f})")
                
            except Exception as e:
                print(f"  处理失败: {wav_file.name} - {e}")
                continue
    
    # 保存结果
    with open("test_multiple_files_result.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"\n多文件测试完成:")
    print(f"总处理文件数: {processed_count}")
    print(f"包含'iə'音素的文件数: {iə_count}")
    print(f"结果已保存到: test_multiple_files_result.json")
    
    return results

if __name__ == "__main__":
    print("开始TIMIT音素'iə'分析测试...")
    
    # 测试单个文件
    print("\n1. 单文件测试")
    single_result = test_single_file()
    
    # 测试多个文件
    print("\n2. 多文件测试")
    multiple_results = test_multiple_files(max_files=10)
    
    print("\n测试完成！")

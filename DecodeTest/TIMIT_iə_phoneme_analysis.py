#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TIMIT数据集音素'iə'分析脚本
查找包含音素'iə'的句子并进行解码分析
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

import torchaudio.functional as F
from typing import Dict, Any


# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    filename='timit_iə_analysis.log'
)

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
    # 将音素字符串转换为列表
    phones_list = [p for w in phones_str.split() for p in w.split('-')]
    return 'iə' in phones_list



def process_alignments(token_spans, frame_duration, processor):
    """处理对齐结果，只保留音素的时间和置信度信息"""
    alignment_data = []
    
    for span in token_spans:
        if span.token == 0:  # 跳过空白token
            continue
            
        token = processor.tokenizer.convert_ids_to_tokens(span.token)
        start_time = span.start * frame_duration
        end_time = span.end * frame_duration
        
        phoneme = {
            "token": token, 
            "start": float(start_time),
            "end": float(end_time),
            "score": float(span.score)
        }
        alignment_data.append(phoneme)

    return alignment_data

def analyze_iə_phoneme_in_timit():
    """分析TIMIT数据集中包含音素'iə'的句子"""
    try:
        # 设置设备
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logging.info(f"Using device: {device}")
        
        # 加载模型和处理器
        model_name = "facebook/wav2vec2-lv-60-espeak-cv-ft"
        processor = Wav2Vec2Processor.from_pretrained(model_name)
        model = Wav2Vec2ForCTC.from_pretrained(model_name).to(device)
        model.eval()
        logging.info("Model loaded successfully")
        
        # 设置TIMIT数据集路径
        timit_base_path = Path(r"D:\study\研究生\研究方向\新的文件\数据集\TIMIT 方言录音数据集\data\lisa\data\timit\raw\TIMIT\TRAIN\DR3")
        
        # 存储结果的字典
        results = {}
        
        # 遍历所有说话人文件夹
        speaker_dirs = [d for d in timit_base_path.iterdir() if d.is_dir()]
        logging.info(f"Found {len(speaker_dirs)} speaker directories")
        
        for speaker_dir in speaker_dirs:
            speaker_name = speaker_dir.name
            logging.info(f"\nProcessing speaker: {speaker_name}")
            
            # 查找该说话人的所有WAV文件
            wav_files = list(speaker_dir.glob("*.wav"))
            logging.info(f"Found {len(wav_files)} WAV files for speaker {speaker_name}")
            
            for wav_file in wav_files:
                try:
                    # 查找对应的lab文件 (SA1_.wav -> SA1.lab)
                    wav_stem = wav_file.stem
                    if wav_stem.endswith('_'):
                        lab_stem = wav_stem[:-1]  # 去掉末尾的下划线
                    else:
                        lab_stem = wav_stem
                    
                    txt_file = wav_file.parent / f"{lab_stem}.TXT"
                    
                    if not txt_file.exists():
                        logging.warning(f"Lab file not found for {wav_file.name}")
                        continue
                    
                    logging.info(f"Processing file: {wav_file.name}")
                    
                   
                    
                    # 读取原始文本 (lab文件格式：前两列是数字，第三列开始是文本)
                    with open(txt_file, 'r', encoding='utf-8') as f:
                        line = f.read().strip()
                    
                    # 解析lab文件：前两列是数字，第三列开始是文本
                    parts = line.split()
                    if len(parts) >= 3:
                        original_text = ' '.join(parts[2:])  # 跳过前两列数字
                    else:
                        logging.warning(f"Invalid lab file format: {line}")
                        continue

                   
                    
                    logging.info(f"Original text: {original_text}")
                    
                    # 转换为音素
                    original_phones = text_to_phones_wav2vec2(original_text)
                    logging.info(f"Converted to phones: {original_phones}")
                    
                    # 检查是否包含'iə'音素
                    if not contains_iə_phoneme(original_phones):
                        logging.info(f"No 'iə' phoneme found in {wav_file.name}")
                        continue
                    
                    logging.info(f"Found 'iə' phoneme in {wav_file.name}!")
                      # 读取音频
                    waveform, sample_rate = torchaudio.load(str(wav_file))
                    if sample_rate != 16000:
                        waveform = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000)(waveform)
                    logging.info(f"Audio loaded successfully. Sample rate: {sample_rate}, Waveform shape: {waveform.shape}")
                    
                    # 准备输入
                    inputs = processor(waveform.squeeze().numpy(), sampling_rate=16000, return_tensors="pt", padding=True)
                    input_values = inputs.input_values.to(device)
                    
                    # 获取模型输出
                    with torch.no_grad():
                        logits = model(input_values).logits
                    
                    # 解码
                    predicted_ids = torch.argmax(logits, dim=-1)
                    decoded_text = processor.batch_decode(predicted_ids)[0]
                    logging.info(f"Decoded text: {decoded_text}")
                    
                    # 执行强制对齐
                    alignment_data = None
                    try:
                        # 准备目标音素序列
                        target_phones = [p for w in original_phones.split() for p in w.split('-')]
                        target_phonemes = [processor.tokenizer.convert_tokens_to_ids(p) for p in target_phones]
                        logging.info(f"Target phones: {target_phones}")
                        logging.info(f"Target phoneme IDs: {target_phonemes}")
                        
                        targets = torch.tensor(target_phonemes, dtype=torch.int32)
                        
                        # 获取log probabilities
                        log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
                        emission = log_probs[0].cpu().detach()
                        
                        # 执行CTC对齐
                        aligned_tokens, scores = F.forced_align(emission.unsqueeze(0), targets.unsqueeze(0), blank=0)
                        aligned_tokens = aligned_tokens[0]
                        scores = scores[0].exp()
                        
                        # 获取音素级别对齐
                        token_spans = F.merge_tokens(aligned_tokens, scores)
                        
                        # 计算帧持续时间
                        duration = waveform.shape[1] / sample_rate
                        frame_duration = duration / emission.size(0)
                        
                        # 处理对齐结果
                        alignment_data = process_alignments(token_spans, frame_duration, processor)
                        logging.info("Forced alignment completed successfully")
                        
                    except Exception as align_error:
                        logging.error(f"Alignment error: {str(align_error)}")
                        alignment_data = None
                    
                    # 存储结果
                    file_key = f"{speaker_name}_{wav_file.stem}"
                    results[file_key] = {
                        "speaker": speaker_name,
                        "wav_path": str(wav_file),
                        "txt_path": str(txt_file),
                        "original_text": original_text,
                        "original_phones": original_phones,
                        "decoded_text": decoded_text,
                        "alignment_data": alignment_data
                    }
                    
                    logging.info(f"Processed {wav_file.name} successfully")
                    
                except Exception as e:
                    logging.error(f"Error processing {wav_file.name}: {str(e)}")
                    file_key = f"{speaker_name}_{wav_file.stem}"
                    results[file_key] = {
                        "speaker": speaker_name,
                        "wav_path": str(wav_file),
                        "error": str(e)
                    }
        
        # 保存结果到JSON文件
        output_file = Path("timit_iə_analysis_results.json")
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        logging.info(f"Results saved to {output_file}")
        print(f"Results saved to {output_file}")
        
        # 打印统计信息
        total_files = len(results)
        error_files = sum(1 for v in results.values() if "error" in v)
        success_files = total_files - error_files
        
        print(f"\nProcessing Summary:")
        print(f"Total files processed: {total_files}")
        print(f"Successfully processed: {success_files}")
        print(f"Failed to process: {error_files}")
        
        return results
        
    except Exception as e:
        logging.error(f"Fatal error: {str(e)}")
        print(f"Fatal error: {str(e)}")
        return None

def analyze_iə_phoneme_details(results: Dict[str, Any]):
    """详细分析'iə'音素的特征"""
    print("\n" + "="*60)
    print("音素'iə'详细分析")
    print("="*60)
    
    # 统计信息
    total_files_with_iə = 0
    
    for file_key, data in results.items():
        if "error" in data:
            continue
            
        if contains_iə_phoneme(data.get("original_phones", "")):
            total_files_with_iə += 1
    
    print(f"包含'iə'音素的文件数: {total_files_with_iə}")
    print(f"总处理文件数: {len(results)}")
    
    # 按说话人统计
    speaker_stats = {}
    for file_key, data in results.items():
        if "error" in data:
            continue
            
        speaker = data.get("speaker", "unknown")
        if speaker not in speaker_stats:
            speaker_stats[speaker] = {"count": 0, "files": []}
        
        if contains_iə_phoneme(data.get("original_phones", "")):
            speaker_stats[speaker]["count"] += 1
            speaker_stats[speaker]["files"].append(file_key)
    
    print(f"\n按说话人统计:")
    for speaker, stats in speaker_stats.items():
        if stats["count"] > 0:
            print(f"  {speaker}: {stats['count']} 个文件包含'iə'音素")
    
    # 显示一些示例
    print(f"\n示例句子 (包含'iə'音素):")
    count = 0
    for file_key, data in results.items():
        if "error" in data or count >= 5:
            break
            
        if contains_iə_phoneme(data.get("original_phones", "")):
            print(f"  {file_key}:")
            print(f"    原文: {data['original_text']}")
            print(f"    音素: {data['original_phones']}")
            print(f"    解码: {data['decoded_text']}")
            print()
            count += 1

if __name__ == "__main__":
    # 配置更详细的日志记录
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('timit_iə_analysis.log', encoding='utf-8'),
            logging.StreamHandler()  # 同时输出到控制台
        ]
    )
    
    print("开始分析TIMIT数据集中的音素'iə'...")
    results = analyze_iə_phoneme_in_timit()
    
    if results:
        analyze_iə_phoneme_details(results)
        print("\n分析完成！")
    else:
        print("分析失败！")

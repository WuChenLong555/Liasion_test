"""
BatchAligner与OpenSMILELiaisonExtractor集成示例
展示如何在现有的BatchAligner类中使用OpenSMILE特征提取
"""

import os
import logging
import torch
import torchaudio
import numpy as np
import json
from pathlib import Path
from typing import List, Dict, Optional

# 导入新的OpenSMILELiaisonExtractor
from opensmile_liaison_extractor import OpenSMILELiaisonExtractor

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

class BatchAlignerWithOpenSMILE:
    """
    集成OpenSMILE特征提取的BatchAligner类
    替换原有的extract_liaison_features方法
    """
    
    def __init__(self, batch_aligner_instance):
        """
        初始化集成类
        
        Args:
            batch_aligner_instance: 现有的BatchAligner实例
        """
        self.batch_aligner = batch_aligner_instance
        self.opensmile_extractor = OpenSMILELiaisonExtractor()
        
        logging.info("BatchAlignerWithOpenSMILE initialized successfully")
    
    def get_alignment(self, waveform: torch.Tensor, text: str) -> dict:
        """
        获取强制对齐结果（使用原有的BatchAligner方法）
        
        Args:
            waveform: 音频波形
            text: 文本
            
        Returns:
            对齐结果字典
        """
        return self.batch_aligner.get_alignment(waveform, text)
    
    def extract_liaison_features(self, waveform: torch.Tensor, sample_rate: int, 
                               phoneme1_start: float, phoneme2_start: float,
                               phoneme1_duration: float = None,
                               phoneme2_duration: float = None,
                               window_size: float = 0.02) -> dict:
        """
        使用OpenSMILE提取连读相关的声学特征
        替换原有的extract_liaison_features方法
        
        Args:
            waveform: 音频波形
            sample_rate: 采样率
            phoneme1_start: 第一个音素开始时间(秒)
            phoneme2_start: 第二个音素开始时间(秒)
            phoneme1_duration: 第一个音素持续时间(秒)
            phoneme2_duration: 第二个音素持续时间(秒)
            window_size: 窗口大小(秒)，默认20ms
            
        Returns:
            包含所有特征的字典
        """
        return self.opensmile_extractor.extract_liaison_features(
            waveform=waveform,
            sample_rate=sample_rate,
            phoneme1_start=phoneme1_start,
            phoneme2_start=phoneme2_start,
            phoneme1_duration=phoneme1_duration,
            phoneme2_duration=phoneme2_duration,
            window_size=window_size
        )
    
    def process_speaker_folder_with_opensmile(self, speaker_folder: Path, output_folder: Path):
        """
        使用OpenSMILE特征处理单个说话人的所有音频文件
        
        Args:
            speaker_folder: 说话人文件夹路径
            output_folder: 输出文件夹路径
        """
        try:
            # 创建输出文件夹
            output_folder.mkdir(parents=True, exist_ok=True)
            
            # 获取所有音频文件
            audio_files = list(speaker_folder.glob("*.wav"))
            logging.info(f"Found {len(audio_files)} audio files in {speaker_folder}")

            failed_files = []
            
            for audio_file in audio_files:
                try:
                    logging.info(f"Processing {audio_file.name}")
                    
                    # 读取音频
                    waveform, sample_rate = torchaudio.load(audio_file)
                    if sample_rate != 16000:
                        waveform = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000)(waveform)
                    
                    # 读取对应的文本
                    text_file = audio_file.with_suffix(".lab")
                    if not text_file.exists():
                        logging.warning(f"No text file found for {audio_file.name}")
                        failed_files.append(audio_file.name)
                        continue
                        
                    # 读取并处理文本
                    with open(text_file, "r", encoding="utf-8") as f:
                        lines = f.readlines()
                        text = lines[0].strip()
                        if not text:
                            logging.warning(f"Empty text file: {text_file}")
                            failed_files.append(audio_file.name)
                            continue
                        logging.info(f"Processing text: '{text}'")
                    
                    # 获取对齐结果
                    alignment_data = self.get_alignment(waveform, text)
                    
                    # 使用OpenSMILE提取gap特征
                    self._extract_gap_features_with_opensmile(alignment_data, waveform, text)
                    
                    # 保存对齐结果
                    output_file = output_folder / f"{audio_file.stem}_alignment.txt"
                    self._save_alignment_with_opensmile(alignment_data, output_file, waveform, text)
                    logging.info(f"Successfully processed {audio_file.name}")
                    
                except Exception as e:
                    logging.error(f"Error processing file {audio_file.name}: {str(e)}")
                    failed_files.append(audio_file.name)
                    continue

            # 统计失败文件数并写入txt
            if failed_files:
                fail_txt = output_folder / "failed_files.txt"
                with open(fail_txt, "w", encoding="utf-8") as f:
                    for fname in failed_files:
                        f.write(fname + "\n")
                logging.info(f"Failed files ({len(failed_files)}): {failed_files}")
                logging.info(f"Failed file list saved to {fail_txt}")
            else:
                logging.info("All files processed successfully, no failures.")

        except Exception as e:
            logging.error(f"Error processing speaker folder {speaker_folder}: {str(e)}")
            raise
    
    def _extract_gap_features_with_opensmile(self, alignment_data: dict, waveform: torch.Tensor, text: str):
        """
        使用OpenSMILE为每个gap提取特征
        
        Args:
            alignment_data: 对齐结果数据
            waveform: 音频波形
            text: 文本
        """
        try:
            from liaison_rules import LiaisonRules
            
            gap_values = []
            nonliaison_gaps = []
            gap_liaison_flags = []
            
            # 第一遍：收集gap信息和判断连读类型
            for gap in alignment_data["gaps"]:
                word1 = gap["word1"]
                word2 = gap["word2"]
                word1_info = next(w for w in alignment_data["words"] if w["word"] == word1)
                word2_info = next(w for w in alignment_data["words"] if w["word"] == word2)
                
                phoneme1 = word1_info["phonemes"][-1]["token"] if "phonemes" in word1_info and word1_info["phonemes"] else ""
                phoneme2 = word2_info["phonemes"][0]["token"] if "phonemes" in word2_info and word2_info["phonemes"] else ""
                
                liaison_type = LiaisonRules.check_liaison(phoneme1, phoneme2, word2)
                gap_value = gap["gap"]
                gap_values.append(gap_value)
                
                is_liaison = liaison_type is not None
                gap_liaison_flags.append(is_liaison)
                
                if not is_liaison:
                    nonliaison_gaps.append(gap_value)
            
            # 计算非连读gap的平均值
            if nonliaison_gaps:
                nonliaison_gap_mean = float(np.mean(nonliaison_gaps))
            else:
                nonliaison_gap_mean = 1e-6  # 防止除0
            
            # 第二遍：为每个gap提取OpenSMILE特征
            for idx, gap in enumerate(alignment_data["gaps"]):
                word1 = gap["word1"]
                word2 = gap["word2"]
                word1_info = next(w for w in alignment_data["words"] if w["word"] == word1)
                word2_info = next(w for w in alignment_data["words"] if w["word"] == word2)
                
                phoneme1_start = word1_info["phonemes"][-1]["start"] if "phonemes" in word1_info and word1_info["phonemes"] else 0.0
                phoneme2_start = word2_info["start"]
                last_phoneme_duration = word1_info["phonemes"][-1]["duration"] if "phonemes" in word1_info and word1_info["phonemes"] else None
                next_phoneme_duration = word2_info["phonemes"][0]["duration"] if "phonemes" in word2_info and word2_info["phonemes"] else None
                
                # 使用OpenSMILE提取特征
                opensmile_features = self.extract_liaison_features(
                    waveform=waveform,
                    sample_rate=16000,
                    phoneme1_start=phoneme1_start,
                    phoneme2_start=phoneme2_start,
                    phoneme1_duration=last_phoneme_duration,
                    phoneme2_duration=next_phoneme_duration
                )
                
                # 添加gap相关特征
                opensmile_features["gap_to_nonliaison_mean"] = gap["gap"] / nonliaison_gap_mean if nonliaison_gap_mean != 0 else 0.0
                opensmile_features["gap"] = gap["gap"]
                
                # 将特征添加到gap信息中
                gap["features"] = opensmile_features
                
                logging.debug(f"Extracted {len(opensmile_features)} features for gap {idx+1}")
                
        except Exception as e:
            logging.error(f"Error extracting gap features with OpenSMILE: {str(e)}")
    
    def _save_alignment_with_opensmile(self, alignment_data: dict, output_file: Path, waveform: torch.Tensor, text: str):
        """
        保存包含OpenSMILE特征的对齐结果
        
        Args:
            alignment_data: 对齐结果数据
            output_file: 输出文件路径
            waveform: 音频波形
            text: 文本
        """
        try:
            # 保存为JSON格式
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(alignment_data, f, ensure_ascii=False, indent=2)
            
            logging.info(f"Alignment with OpenSMILE features saved to {output_file}")
            
        except Exception as e:
            logging.error(f"Error saving alignment: {str(e)}")
    
    def get_feature_info(self) -> dict:
        """
        获取特征信息
        
        Returns:
            特征信息字典
        """
        return {
            'feature_names': self.opensmile_extractor.get_feature_names(),
            'feature_count': self.opensmile_extractor.get_feature_count(),
            'opensmile_version': self.opensmile_extractor._get_opensmile_version(),
            'description': 'ComParE_2016 features for liaison detection (excluding F0 and pitch features)'
        }


# 使用示例
def example_usage():
    """
    使用示例：展示如何使用集成后的BatchAlignerWithOpenSMILE
    """
    try:
        # 创建OpenSMILE提取器
        extractor = OpenSMILELiaisonExtractor()
        
        # 测试特征提取
        print("Testing OpenSMILE feature extraction...")
        
        # 创建测试音频
        sample_rate = 16000
        duration = 1.0  # 1秒
        waveform = torch.randn(1, int(sample_rate * duration))
        
        # 测试特征提取
        features = extractor.extract_liaison_features(
            waveform=waveform,
            sample_rate=sample_rate,
            phoneme1_start=0.3,
            phoneme2_start=0.4,
            phoneme1_duration=0.05,
            phoneme2_duration=0.05
        )
        
        print(f"✅ Successfully extracted {len(features)} features")
        print(f"📊 Feature count: {extractor.get_feature_count()}")
        
        # 显示前几个特征
        print("Sample features:")
        for i, (name, value) in enumerate(list(features.items())[:5]):
            print(f"  {name}: {value}")
        
        # 保存特征信息
        extractor.save_feature_info("opensmile_feature_info.json")
        print("📄 Feature info saved to opensmile_feature_info.json")
        
        return True
        
    except Exception as e:
        print(f"❌ Error in example usage: {str(e)}")
        return False


if __name__ == "__main__":
    # 运行使用示例
    example_usage() 
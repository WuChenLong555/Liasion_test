import os
import subprocess
import tempfile
import logging
import numpy as np
import torch
import torchaudio
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import shutil

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

class OpenSMILELiaisonExtractor:
    """
    使用pip安装的opensmile包提取辅音+元音连读相关的声学特征
    与现有的BatchAligner类集成，替换原有的extract_liaison_features方法
    """
    
    def __init__(self):
        """
        初始化OpenSMILE特征提取器
        使用pip安装的opensmile包
        """
        self.opensmile = None
        self.feature_names = []
        self.excluded_features = self._get_excluded_features()
        
        # 初始化opensmile包
        self._init_opensmile()
        
        logging.info("OpenSMILELiaisonExtractor initialized successfully")
        logging.info(f"Using opensmile package version: {self._get_opensmile_version()}")
    
    def _init_opensmile(self):
        """
        初始化opensmile包
        """
        try:
            import opensmile
            
            # 创建ComParE_2016特征提取器
            self.opensmile = opensmile.Smile(
                feature_set=opensmile.FeatureSet.ComParE_2016,
                feature_level=opensmile.FeatureLevel.Functionals,
                sampling_rate=16000
            )
            
            # 获取特征名称
            self._get_feature_names()
            
            logging.info(f"OpenSMILE initialized with ComParE_2016 feature set")
            logging.info(f"Total features available: {len(self.feature_names)}")
            
        except ImportError as e:
            raise ImportError(
                "opensmile package not found. Please install it using: "
                "pip install opensmile"
            ) from e
        except Exception as e:
            logging.error(f"Error initializing OpenSMILE: {str(e)}")
            raise
    
    def _get_opensmile_version(self) -> str:
        """
        获取opensmile包版本
        
        Returns:
            版本字符串
        """
        try:
            import opensmile
            return opensmile.__version__
        except:
            return "unknown"
    
    def _get_excluded_features(self) -> List[str]:
        """
        获取需要排除的特征列表（基频和音高相关特征）
        
        Returns:
            需要排除的特征名称列表
        """
        return [
            # 基频相关特征
            'F0', 'F0_sma', 'F0_sma3', 'F0_sma3_nz', 'F0_sma3_nz_amean', 'F0_sma3_nz_stddev',
            'F0_sma3_nz_min', 'F0_sma3_nz_max', 'F0_sma3_nz_range', 'F0_sma3_nz_linregc1',
            'F0_sma3_nz_linregc2', 'F0_sma3_nz_linregerrA', 'F0_sma3_nz_linregerrQ',
            'F0_sma3_nz_stddevRisingSlope', 'F0_sma3_nz_stddevFallingSlope',
            'F0_sma3_nz_skewness', 'F0_sma3_nz_kurtosis', 'F0_sma3_nz_peaks',
            'F0_sma3_nz_peaksPerSec', 'F0_sma3_nz_meanRisingSlope', 'F0_sma3_nz_meanFallingSlope',
            'F0_sma3_nz_linregslope', 'F0_sma3_nz_linregoffset', 'F0_sma3_nz_linregcorr',
            'F0_sma3_nz_linregregerr', 'F0_sma3_nz_linregregerrQ', 'F0_sma3_nz_linregregerrA',
            'F0_sma3_nz_linregregerrF', 'F0_sma3_nz_linregregerrT', 'F0_sma3_nz_linregregerrR',
            'F0_sma3_nz_linregregerrL', 'F0_sma3_nz_linregregerrE',
            
            # 音高相关特征
            'pitch', 'pitch_sma', 'pitch_sma3', 'pitch_sma3_nz', 'pitch_sma3_nz_amean',
            'pitch_sma3_nz_stddev', 'pitch_sma3_nz_min', 'pitch_sma3_nz_max',
            'pitch_sma3_nz_range', 'pitch_sma3_nz_linregc1', 'pitch_sma3_nz_linregc2',
            'pitch_sma3_nz_linregerrA', 'pitch_sma3_nz_linregerrQ', 'pitch_sma3_nz_stddevRisingSlope',
            'pitch_sma3_nz_stddevFallingSlope', 'pitch_sma3_nz_skewness', 'pitch_sma3_nz_kurtosis',
            'pitch_sma3_nz_peaks', 'pitch_sma3_nz_peaksPerSec', 'pitch_sma3_nz_meanRisingSlope',
            'pitch_sma3_nz_meanFallingSlope', 'pitch_sma3_nz_linregslope', 'pitch_sma3_nz_linregoffset',
            'pitch_sma3_nz_linregcorr', 'pitch_sma3_nz_linregregerr', 'pitch_sma3_nz_linregregerrQ',
            'pitch_sma3_nz_linregregerrA', 'pitch_sma3_nz_linregregerrF', 'pitch_sma3_nz_linregregerrT',
            'pitch_sma3_nz_linregregerrR', 'pitch_sma3_nz_linregregerrL', 'pitch_sma3_nz_linregregerrE',
            
            # 其他可能不稳定的特征
            'voicingFinalUnclipped_sma', 'voicingFinalUnclipped_sma_amean',
            'voicingFinalUnclipped_sma_stddev', 'voicingFinalUnclipped_sma_min',
            'voicingFinalUnclipped_sma_max', 'voicingFinalUnclipped_sma_range'
        ]
    
    def _get_feature_names(self):
        """
        获取ComParE_2016特征集中的所有特征名称
        """
        try:
            # 创建一个虚拟音频来获取特征名称
            dummy_audio = np.zeros(16000)  # 1秒的静音
            features = self.opensmile.process_signal(dummy_audio, 16000)
            
            # 获取所有特征名称并排除基频和音高相关特征
            all_names = list(features.columns)
            self.feature_names = [name for name in all_names if name not in self.excluded_features]
            
            logging.info(f"Filtered features: {len(self.feature_names)} out of {len(all_names)}")
            
        except Exception as e:
            logging.error(f"Error getting feature names: {str(e)}")
            self.feature_names = []
    
    def extract_liaison_features(self, waveform: torch.Tensor, sample_rate: int, 
                               phoneme1_start: float, phoneme2_start: float,
                               phoneme1_duration: float = None,
                               phoneme2_duration: float = None,
                               window_size: float = 0.02) -> dict:
        """
        提取连读相关的声学特征
        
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
        try:
            # 计算窗口范围（与主代码相同的逻辑）
            frame_size = int(0.02 * sample_rate)  # 20ms一帧
            start_time = phoneme1_start - 2 * window_size  # 窗口开始时间提前2个窗口大小
            end_time = start_time + 8 * (frame_size / sample_rate)  # 8帧长度
            
            # 确保窗口不超出音频范围
            start_idx = int(max(0, start_time * sample_rate))
            end_idx = int(min(waveform.shape[1], end_time * sample_rate))
            
            # 确保窗口长度至少为一帧
            if end_idx <= start_idx:
                end_idx = start_idx + frame_size
            
            # 提取窗口内的音频段
            window = waveform[:, start_idx:end_idx]
            
            # 使用OpenSMILE提取特征
            opensmile_features = self._extract_opensmile_features(window, sample_rate)
            
            # 计算gap和duration_ratio特征
            gap_features = self._calculate_gap_features(
                phoneme1_start, phoneme2_start, 
                phoneme1_duration, phoneme2_duration
            )
            
            # 合并所有特征
            all_features = {}
            all_features.update(opensmile_features)
            all_features.update(gap_features)
            
            return all_features
            
        except Exception as e:
            logging.error(f"Error extracting liaison features: {str(e)}")
            return {}
    
    def _extract_opensmile_features(self, audio_segment: torch.Tensor, sample_rate: int) -> dict:
        """
        使用opensmile包提取特征
        
        Args:
            audio_segment: 音频片段
            sample_rate: 采样率
            
        Returns:
            特征字典
        """
        try:
            # 转换为numpy数组
            audio_np = audio_segment.squeeze().numpy()
            
            # 确保音频长度足够
            if len(audio_np) < sample_rate * 0.01:  # 至少10ms
                # 如果音频太短，进行补零
                min_length = int(sample_rate * 0.1)  # 至少100ms
                if len(audio_np) < min_length:
                    audio_np = np.pad(audio_np, (0, min_length - len(audio_np)), 'constant')
            
            # 使用opensmile提取特征
            features = self.opensmile.process_signal(audio_np, sample_rate)
            
            # 转换为字典格式，只保留非排除的特征
            feature_dict = {}
            for col in features.columns:
                if col in self.feature_names:  # 只保留过滤后的特征
                    try:
                        value = features[col].iloc[0]
                        # 处理NaN和无穷大值
                        if np.isfinite(value):
                            feature_dict[col] = float(value)
                        else:
                            feature_dict[col] = 0.0
                    except (ValueError, TypeError, IndexError):
                        feature_dict[col] = 0.0
            
            logging.debug(f"Extracted {len(feature_dict)} OpenSMILE features")
            return feature_dict
            
        except Exception as e:
            logging.error(f"Error in OpenSMILE feature extraction: {str(e)}")
            return {}
    
    def _calculate_gap_features(self, phoneme1_start: float, phoneme2_start: float,
                              phoneme1_duration: float = None, 
                              phoneme2_duration: float = None) -> dict:
        """
        计算gap和duration_ratio特征
        
        Args:
            phoneme1_start: 第一个音素开始时间
            phoneme2_start: 第二个音素开始时间
            phoneme1_duration: 第一个音素持续时间
            phoneme2_duration: 第二个音素持续时间
            
        Returns:
            gap相关特征字典
        """
        features = {}
        
        # 计算gap
        gap = phoneme2_start - phoneme1_start
        features['gap'] = float(gap)
        
        # 计算duration_ratio
        if phoneme1_duration is not None and phoneme2_duration is not None:
            duration_ratio = phoneme1_duration / phoneme2_duration if phoneme2_duration > 0 else 0
            features['phoneme_duration_ratio'] = float(duration_ratio)
        
        return features
    
    def extract_batch_features(self, waveform: torch.Tensor, sample_rate: int,
                             gap_info_list: List[dict]) -> List[dict]:
        """
        批量提取多个gap的特征（性能优化）
        
        Args:
            waveform: 音频波形
            sample_rate: 采样率
            gap_info_list: gap信息列表，每个元素包含phoneme1_start, phoneme2_start等
            
        Returns:
            特征字典列表
        """
        try:
            results = []
            
            for gap_info in gap_info_list:
                features = self.extract_liaison_features(
                    waveform=waveform,
                    sample_rate=sample_rate,
                    phoneme1_start=gap_info['phoneme1_start'],
                    phoneme2_start=gap_info['phoneme2_start'],
                    phoneme1_duration=gap_info.get('phoneme1_duration'),
                    phoneme2_duration=gap_info.get('phoneme2_duration'),
                    window_size=gap_info.get('window_size', 0.02)
                )
                results.append(features)
            
            return results
            
        except Exception as e:
            logging.error(f"Error in batch feature extraction: {str(e)}")
            return [{}] * len(gap_info_list)
    
    def get_feature_names(self) -> List[str]:
        """
        获取所有特征名称
        
        Returns:
            特征名称列表
        """
        return self.feature_names + ['gap', 'phoneme_duration_ratio']
    
    def get_feature_count(self) -> int:
        """
        获取特征总数
        
        Returns:
            特征数量
        """
        return len(self.get_feature_names())
    
    def test_extraction(self, test_audio_path: str = None) -> bool:
        """
        测试特征提取功能
        
        Args:
            test_audio_path: 测试音频文件路径，如果为None则使用虚拟音频
            
        Returns:
            测试是否成功
        """
        try:
            if test_audio_path and os.path.exists(test_audio_path):
                # 使用真实音频文件测试
                waveform, sample_rate = torchaudio.load(test_audio_path)
                if sample_rate != 16000:
                    waveform = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000)(waveform)
                    sample_rate = 16000
            else:
                # 使用虚拟音频测试
                sample_rate = 16000
                duration = 0.5  # 500ms
                waveform = torch.randn(1, int(sample_rate * duration))
            
            # 测试特征提取
            features = self.extract_liaison_features(
                waveform=waveform,
                sample_rate=sample_rate,
                phoneme1_start=0.1,
                phoneme2_start=0.2,
                phoneme1_duration=0.05,
                phoneme2_duration=0.05
            )
            
            if features and len(features) > 0:
                logging.info(f"Test successful: extracted {len(features)} features")
                return True
            else:
                logging.error("Test failed: no features extracted")
                return False
                
        except Exception as e:
            logging.error(f"Test failed: {str(e)}")
            return False
    
    def save_feature_info(self, output_path: str):
        """
        保存特征信息到文件
        
        Args:
            output_path: 输出文件路径
        """
        try:
            feature_info = {
                'feature_names': self.get_feature_names(),
                'feature_count': self.get_feature_count(),
                'opensmile_version': self._get_opensmile_version(),
                'excluded_features': self.excluded_features,
                'description': 'ComParE_2016 features for liaison detection (excluding F0 and pitch features)'
            }
            
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(feature_info, f, ensure_ascii=False, indent=2)
            
            logging.info(f"Feature info saved to {output_path}")
            
        except Exception as e:
            logging.error(f"Error saving feature info: {str(e)}")


# 使用示例和测试函数
def test_opensmile_liaison_extractor():
    """
    测试OpenSMILELiaisonExtractor类
    """
    try:
        # 创建提取器
        extractor = OpenSMILELiaisonExtractor()
        
        # 测试特征提取
        success = extractor.test_extraction()
        
        if success:
            print("✅ OpenSMILELiaisonExtractor test passed!")
            print(f"📊 Total features: {extractor.get_feature_count()}")
            
            # 保存特征信息
            extractor.save_feature_info("opensmile_feature_info.json")
            
            return True
        else:
            print("❌ OpenSMILELiaisonExtractor test failed!")
            return False
            
    except Exception as e:
        print(f"❌ Error during test: {str(e)}")
        return False


if __name__ == "__main__":
    # 运行测试
    test_opensmile_liaison_extractor() 
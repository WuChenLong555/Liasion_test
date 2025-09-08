import numpy as np
import librosa
import torch
import logging
from typing import Dict, List, Optional, Union

class SpikeFeatureExtractor:
    """用于提取爆破音spike特征的类"""
    
    def __init__(self, 
                 energy_threshold_factor: float = 1.5,
                 min_spike_duration: float = 0.005,
                 max_spike_duration: float = 0.03,
                 frame_length_ms: float = 25,
                 hop_length_ms: float = 10):
        """
        初始化SpikeFeatureExtractor
        
        Args:
            energy_threshold_factor: 能量阈值因子，用于计算高能量帧的阈值（均值 + factor * 标准差）
            min_spike_duration: 最小spike持续时间（秒）
            max_spike_duration: 最大spike持续时间（秒）
            frame_length_ms: 帧长度（毫秒）
            hop_length_ms: 帧移（毫秒）
        """
        self.energy_threshold_factor = energy_threshold_factor
        self.min_spike_duration = min_spike_duration
        self.max_spike_duration = max_spike_duration
        self.frame_length_ms = frame_length_ms
        self.hop_length_ms = hop_length_ms
        
        # 配置日志
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
    
    def extract_features(self, 
                        waveform: Union[torch.Tensor, np.ndarray], 
                        sample_rate: int,
                        phoneme_start: float,
                        phoneme_end: float) -> Dict:
        """
        提取爆破音的spike特征
        
        Args:
            waveform: 音频波形（torch.Tensor或numpy.ndarray）
            sample_rate: 采样率
            phoneme_start: 音素开始时间(秒)
            phoneme_end: 音素结束时间(秒)
        
        Returns:
            dict: 包含以下特征：
                - has_spike: 是否存在spike
                - spike_count: 检测到的spike数量
                - max_spike_energy: 最大spike能量
                - max_spike_duration: 最大spike持续时间
                - mean_spike_duration: 平均spike持续时间
                - total_spike_duration: 所有spike的总持续时间
                - spike_positions: spike的位置列表（相对于音素开始的时间）
                - spike_energy_profile: spike的能量轮廓
                以及其他时序和位置特征
        """
        try:
            # 1. 预处理输入
            if isinstance(waveform, torch.Tensor):
                waveform = waveform.numpy() if waveform.ndim == 2 else waveform.squeeze().numpy()
            
            # 2. 设置参数 - 25ms帧长，10ms帧移
            frame_length = int(0.025 * sample_rate)  # 25ms
            hop_length = int(0.010 * sample_rate)    # 10ms
            
            # 3. 提取目标段音频
            phoneme_start = phoneme_start - 0.02
            start_sample = int(phoneme_start * sample_rate)
            end_sample = int(phoneme_end * sample_rate)
            
            # 确保有足够的采样点
            if end_sample <= start_sample or start_sample < 0:
                return {
                    'has_spike': False,
                    'spike_count': 0,
                    'max_spike_energy': 0.0,
                    'max_spike_duration': 0.0,
                    'mean_spike_duration': 0.0,
                    'total_spike_duration': 0.0,
                    'first_spike_relative_pos': 0.0,
                    'last_spike_relative_pos': 0.0
                }
            # window = waveform[:, start_idx:end_idx]
            segment = waveform[:,start_sample:end_sample]
            
            # 如果段长太短，返回默认值
            if len(segment) < frame_length:
                return {
                    'has_spike': False,
                    'spike_count': 0,
                    'max_spike_energy': 0.0,
                    'max_spike_duration': 0.0,
                    'mean_spike_duration': 0.0,
                    'total_spike_duration': 0.0,
                    'first_spike_relative_pos': 0.0,
                    'last_spike_relative_pos': 0.0
                }
            
            # 4. 计算STFT
            D = librosa.stft(segment, 
                           frame_length=frame_length, 
                           hop_length=hop_length,
                           win_length=frame_length)
            
            # 5. 计算能量谱
            S = np.abs(D)
            frame_energies = np.sum(S, axis=0)
            
            if len(frame_energies) == 0:
                return {
                    'has_spike': False,
                    'spike_count': 0,
                    'max_spike_energy': 0.0,
                    'max_spike_duration': 0.0,
                    'mean_spike_duration': 0.0,
                    'total_spike_duration': 0.0,
                    'first_spike_relative_pos': 0.0,
                    'last_spike_relative_pos': 0.0
                }
            
            # 6. 检测高能量帧
            energy_threshold = np.mean(frame_energies)
            high_energy_frames = frame_energies > energy_threshold
            
            # 7. 合并相邻的高能量帧为spike
            spikes = self._merge_high_energy_frames(
                high_energy_frames, 
                frame_energies, 
                hop_length, 
                sample_rate
            )
            
            # 8. 计算特征
            features = self._calculate_features(spikes, phoneme_end - phoneme_start)
            
            return features
            
        except Exception as e:
            logging.error(f"Error extracting spike features: {str(e)}")
            return {
                'has_spike': False,
                'spike_count': 0,
                'max_spike_energy': 0.0,
                'max_spike_duration': 0.0,
                'mean_spike_duration': 0.0,
                'total_spike_duration': 0.0,
                'first_spike_relative_pos': 0.0,
                'last_spike_relative_pos': 0.0
            }
    
    def _merge_high_energy_frames(self, 
                                high_energy_frames: np.ndarray,
                                frame_energies: np.ndarray,
                                hop_length: int,
                                sample_rate: int) -> List[Dict]:
        """合并相邻的高能量帧为spike"""
        spikes = []
        current_spike = []
        
        for i, is_high in enumerate(high_energy_frames):
            if is_high:
                current_spike.append(i)
            elif current_spike:
                if len(current_spike) > 0:
                    spike_energy = np.mean(frame_energies[current_spike])
                    spike_duration = len(current_spike) * hop_length / sample_rate
                    spike_position = current_spike[0] * hop_length / sample_rate
                    
                    spikes.append({
                        'start_frame': current_spike[0],
                        'end_frame': current_spike[-1],
                        'energy': float(spike_energy),
                        'duration': spike_duration,
                        'position': spike_position
                    })
                current_spike = []
        
        # 处理最后一个spike
        if current_spike:
            spike_energy = np.mean(frame_energies[current_spike])
            spike_duration = len(current_spike) * hop_length / sample_rate
            spike_position = current_spike[0] * hop_length / sample_rate
            
            spikes.append({
                'start_frame': current_spike[0],
                'end_frame': current_spike[-1],
                'energy': float(spike_energy),
                'duration': spike_duration,
                'position': spike_position
            })
        
        return spikes
    
    def _calculate_features(self, spikes: List[Dict], phoneme_duration: float) -> Dict:
        """计算spike特征"""
        features = {}
        
        if spikes:
            max_spike = max(spikes, key=lambda x: x['energy'])
            features.update({
                'has_spike': True,
                'spike_count': len(spikes),
                'max_spike_energy': float(max_spike['energy']),
                'max_spike_duration': float(max_spike['duration']),
                'mean_spike_duration': float(np.mean([s['duration'] for s in spikes])),
                'total_spike_duration': float(sum(s['duration'] for s in spikes))
            })
            
            # 添加时序特征
            if len(spikes) > 1:
                spike_gaps = []
                for i in range(len(spikes)-1):
                    gap = spikes[i+1]['position'] - (spikes[i]['position'] + spikes[i]['duration'])
                    spike_gaps.append(gap)
                
                features.update({
                    'mean_spike_gap': float(np.mean(spike_gaps)),
                    'max_spike_gap': float(max(spike_gaps)),
                    'min_spike_gap': float(min(spike_gaps))
                })
            
            # 添加位置特征
            features.update({
                'first_spike_relative_pos': float(spikes[0]['position'] / phoneme_duration),
                'last_spike_relative_pos': float(spikes[-1]['position'] / phoneme_duration)
            })
        else:
            # 如果没有检测到spike
            features.update({
                'has_spike': False,
                'spike_count': 0,
                'max_spike_energy': 0.0,
                'max_spike_duration': 0.0,
                'mean_spike_duration': 0.0,
                'total_spike_duration': 0.0,
                'first_spike_relative_pos': 0.0,
                'last_spike_relative_pos': 0.0
            })
            if len(spikes) > 1:
                features.update({
                    'mean_spike_gap': 0.0,
                    'max_spike_gap': 0.0,
                    'min_spike_gap': 0.0
                })
        
        return features
    
    def check_burst_release(self, features: Dict) -> bool:
        """
        根据提取的特征判断是否存在爆破
        
        Args:
            features: 提取的特征字典
        
        Returns:
            bool: True表示存在爆破，False表示失去爆破
        """
        if not features['has_spike']:
            return False
            
        # 检查spike持续时间是否在合理范围内
        has_proper_duration = (
            features['max_spike_duration'] >= self.min_spike_duration and
            features['max_spike_duration'] <= self.max_spike_duration
        )
        
        # 检查spike数量
        has_proper_count = features['spike_count'] > 0
        
        return has_proper_duration and has_proper_count 
import os
from pathlib import Path
import torch
import torchaudio
import numpy as np
import matplotlib.pyplot as plt
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
from dataclasses import dataclass
from typing import List, Tuple, Optional
import logging
import torchaudio.functional as F
import librosa
import json
from scipy.signal import medfilt

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

@dataclass
class TokenSpan:
    token: int
    start: int
    end: int
    score: float

class BatchAligner:
    def __init__(self):
        try:
            # 设置设备
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            logging.info(f"Using device: {self.device}")
            
            # 加载模型和处理器
            model_name = "facebook/wav2vec2-lv-60-espeak-cv-ft"
            self.processor = Wav2Vec2Processor.from_pretrained(model_name)
            self.model = Wav2Vec2ForCTC.from_pretrained(model_name).to(self.device)
            self.model.eval()
            logging.info("Model loaded successfully")
        except Exception as e:
            logging.error(f"Error initializing BatchAligner: {str(e)}")
            raise

    def text_to_phones_wav2vec2(self, text: str) -> tuple[List[int], List[str]]:
        """使用 Wav2Vec2 模型的分词器将文本转换为音素序列"""
        try:
            encoded = self.processor.tokenizer(text)
            phone_ids = encoded.input_ids
            phones = self.processor.tokenizer.convert_ids_to_tokens(phone_ids)
            return phone_ids, phones
        except Exception as e:
            logging.error(f"Error converting text to phones: {str(e)}")
            raise

    def get_alignment(self, waveform: torch.Tensor, text: str) -> dict:
        """获取强制对齐结果"""
        try:
            # 计算帧持续时间（移到函数开始处）
            duration = waveform.shape[1] / 16000  # 音频总时长
            
            # 准备输入
            inputs = self.processor(waveform.squeeze().numpy(), sampling_rate=16000, return_tensors="pt", padding=True)
            input_values = inputs.input_values.to(self.device)
            
            # 获取模型输出
            with torch.no_grad():
                logits = self.model(input_values).logits
            
            # 准备CTC对齐
            log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
            emission = log_probs[0].cpu().detach()
            
            # 计算帧持续时间
            frame_duration = duration / emission.size(0)  # 每帧的持续时间
            
            # 获取目标音素序列
            target_phonemes, target_phones = self.text_to_phones_wav2vec2(text)
            targets = torch.tensor(target_phonemes, dtype=torch.int32)
            
            # 执行CTC对齐
            aligned_tokens, scores = F.forced_align(emission.unsqueeze(0), targets.unsqueeze(0), blank=0)
            aligned_tokens = aligned_tokens[0]
            scores = scores[0].exp()
            
            # 获取音素级别对齐
            token_spans = F.merge_tokens(aligned_tokens, scores)
            
            # 获取静音帧
            # silence_frames = self.find_silence_frames(waveform, frame_duration)
            
            # 处理对齐结果
            return self.process_alignments(token_spans, frame_duration, text, waveform, aligned_tokens)
        
        except Exception as e:
            logging.error(f"Error in alignment process: {str(e)}")
            raise

    def find_silence_frames(self, waveform: torch.Tensor, frame_duration: float, threshold: float = 0.01) -> List[int]:
        """通过音频能量找到静音帧的位置"""
        frame_length = int(16000 * frame_duration)  # 使用传入的 frame_duration
        num_frames = waveform.shape[1] // frame_length
        
        silence_frames = []
        for i in range(num_frames):
            start = i * frame_length
            end = start + frame_length
            frame = waveform[0, start:end]
            energy = torch.mean(frame.abs())
            if energy < threshold:
                silence_frames.append(i)
        
        return silence_frames

    def process_alignments(self, token_spans: List[TokenSpan], frame_duration: float, text: str, waveform: torch.Tensor, aligned_tokens: torch.Tensor) -> dict:
        """处理对齐结果，计算正确的时间间隔和音素持续时间"""
        # 初始化结果字典
        alignment_data = {
            "phonemes": [],
            "words": [],
            "gaps": []
        }
        
        # 1. 获取每个单词的音素序列
        words = text.split()
        word_phones = []
        word_phone_lengths = []  # 存储每个单词的音素数量
        
        for word in words:
            _, phones = self.text_to_phones_wav2vec2(word)
            # 参考force_alignment.py的音素拆分处理
            split_phones = []
            for p in phones:
                if p in ['eɪ', 'aɪ', 'ɔɪ', 'əʊ', 'aʊ', 'ɪə', 'eə', 'ʊə','ɪɹ','iː', 'ɜː','uː', 'ɔː', 'ɑː','tʃ', 'dʒ']:
                    split_phones.append(p)
                elif any([p.startswith(prefix) and len(p) > len(prefix) for prefix in ['iː', 'ɜː', 'uː', 'ɔː', 'ɑː']]):
                    for prefix in ['iː', 'ɜː', 'uː', 'ɔː', 'ɑː']:
                        if p.startswith(prefix) and len(p) > len(prefix):
                            split_phones.append(prefix)
                            split_phones.extend(list(p[len(prefix):]))
                            break
                else:
                    split_phones.extend(list(p))
            word_phones.append(split_phones)
            word_phone_lengths.append(len(split_phones))
        
        # 2. 先进行单词级别的对齐
        def unflatten(spans, lengths):
            """将扁平的音素序列按照单词长度重新分组"""
            assert len(spans) == sum(lengths)
            i = 0
            result = []
            for l in lengths:
                result.append(spans[i : i + l])
                i += l
            return result
        
        # 将token_spans按照每个单词的音素数量分组
        word_spans = unflatten(token_spans, word_phone_lengths)
        silence_frames = self.find_silence_frames(waveform, frame_duration)
        # 3. 处理每个单词及其音素
        for word_idx, (word_text, word_span, phones) in enumerate(zip(words, word_spans, word_phones)):
            word_phonemes = []
            
            # 处理单词中的每个音素
            for i, span in enumerate(word_span):
                if span.token == 0:  # skip blank token
                    continue
                    
                token = self.processor.tokenizer.convert_ids_to_tokens(span.token)
                start_time = span.start * frame_duration
                
                # 计算音素持续时间
                if i < len(word_span) - 1:
                    # 非末尾音素，使用下一个音素的开始时间
                    next_span = word_span[i + 1]
                    duration = (next_span.start * frame_duration) - start_time
                    end_time = start_time + duration
                else:
                    # 末尾音素，寻找下一个静音段
                    silence_found = False
                    
                    if word_idx < len(words) - 1:
                        # 如果不是最后一个单词，获取下一个单词的开始时间
                        next_word_frame = word_spans[word_idx + 1][0].start
                        
                        # 在当前音素结束和下一个单词开始之间寻找静音段
                        for frame_idx in range(span.end, next_word_frame):
                            if frame_idx in silence_frames:
                                silence_found = True
                                duration = (frame_idx * frame_duration) - start_time
                                end_time = start_time + duration
                                break
                        
                        if not silence_found:
                            # 如果没找到静音段，使用到下一个单词开始的时间
                            duration = (next_word_frame * frame_duration) - start_time
                            end_time = start_time + duration
                    else:
                        # 最后一个单词的最后一个音素
                        max_frames = len(aligned_tokens)  # 使用aligned_tokens的长度而不是token_spans
                        silence_found = False
                        
                        # 在当前音素结束后寻找静音段
                        for frame_idx in range(span.end + 1, max_frames):  # 从下一帧开始查找
                            if frame_idx in silence_frames:
                                silence_found = True
                                duration = (frame_idx * frame_duration) - start_time
                                end_time = start_time + duration
                                break
                        
                        if not silence_found:
                            # 如果没找到静音段，使用到音频末尾的时间
                            duration = (max_frames * frame_duration) - start_time
                            end_time = start_time + duration
                
                phoneme = {
                    "token": token,
                    "start": start_time,
                    "end": end_time,
                    "duration": duration,
                    "score": span.score
                }
                alignment_data["phonemes"].append(phoneme)
                word_phonemes.append(phoneme)
            
            # 添加单词信息
            word_start = word_phonemes[0]["start"]
            word_end = word_phonemes[-1]["end"]
            word_info = {
                "word": word_text,
                "start": word_start,
                "end": word_end,
                "duration": word_end - word_start
            }
            alignment_data["words"].append(word_info)
            
            # 在处理单词间隔时添加特征提取
            if word_idx < len(words) - 1:
                current_word_end = word_phonemes[-1]["end"]
                next_word_start = word_spans[word_idx + 1][0].start * frame_duration
                gap = next_word_start - current_word_end
                
                # 获取相邻音素的持续时间
                last_phoneme_duration = word_phonemes[-1]["duration"]  # 当前单词最后一个音素
                next_word_first_phoneme = word_spans[word_idx + 1][0]
                next_phoneme_duration = (
                    next_word_first_phoneme.end - next_word_first_phoneme.start
                ) * frame_duration  # 下一个单词第一个音素
                
                # 提取特征
                liaison_features = self.extract_liaison_features(
                    waveform,
                    16000,  # 采样率
                    current_word_end,
                    next_word_start,
                    last_phoneme_duration,  # 添加音素持续时间
                    next_phoneme_duration   # 添加音素持续时间
                )
                
                gap_info = {
                    "word1": word_text,
                    "word2": words[word_idx + 1],
                    "gap": gap,
                    "features": liaison_features
                }
                alignment_data["gaps"].append(gap_info)
        
        return alignment_data

    def process_speaker_folder(self, speaker_folder: Path, output_folder: Path):
        """处理单个说话人的所有音频文件"""
        try:
            # 创建输出文件夹
            output_folder.mkdir(parents=True, exist_ok=True)
            
            # 获取所有音频文件
            audio_files = list(speaker_folder.glob("*.wav"))
            logging.info(f"Found {len(audio_files)} audio files in {speaker_folder}")
            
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
                        continue
                        
                    # 读取并处理文本
                    with open(text_file, "r", encoding="utf-8") as f:
                        lines = f.readlines()
                        text = lines[0].strip()
                        if not text:
                            logging.warning(f"Empty text file: {text_file}")
                            continue
                        logging.info(f"Processing text: '{text}'")
                    
                    # 获取对齐结果
                    alignment_data = self.get_alignment(waveform, text)
                    
                    # 保存对齐结果和图像
                    output_file = output_folder / f"{audio_file.stem}_alignment.txt"
                    self.save_alignment(alignment_data, output_file, waveform, text)
                    logging.info(f"Successfully processed {audio_file.name}")
                except Exception as e:
                    logging.error(f"Error processing file {audio_file.name}: {str(e)}")
                    continue
        except Exception as e:
            logging.error(f"Error processing speaker folder {speaker_folder}: {str(e)}")
            raise

    def save_alignment(self, alignment_data: dict, output_file: Path, waveform: torch.Tensor, text: str):
        """保存对齐结果到文本文件"""
        try:
            # 保存为JSON格式
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(alignment_data, f, ensure_ascii=False, indent=2)
            
            # 保存对齐可视化图像 - 使用原来的方法
            # self.plot_alignments(waveform, alignment_data, output_file.with_suffix('.png'))
            
            logging.info(f"Alignment saved to {output_file}")
            logging.info(f"Visualization saved to {output_file.with_suffix('.png')}")
        except Exception as e:
            logging.error(f"Error saving alignment: {str(e)}")

    def plot_alignments(self, waveform: torch.Tensor, alignment_data: dict, output_file: Path):
        """可视化对齐结果并保存"""
        try:
            # 设置全局字体
            plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
            plt.rcParams['axes.unicode_minus'] = False
            
            # 创建字体对象
            from matplotlib.font_manager import FontProperties
            ipa_font = FontProperties(fname='DejaVuSans.ttf')
            chinese_font = FontProperties(family='Microsoft YaHei')
            
            # 创建图形和子图，调整图形大小和子图间距
            fig, axes = plt.subplots(2, 1, figsize=(12, 8))
            plt.subplots_adjust(hspace=0.4)
            
            # 1. 绘制频谱图和音素对齐
            Pxx, freqs, bins, im = axes[0].specgram(
                waveform[0].numpy(), 
                Fs=16000,  # 采样率固定为16000
                NFFT=2048,
                noverlap=1024,
                cmap='viridis'
            )
            axes[0].set_title("音素级别对齐", fontproperties=chinese_font, pad=10)
            axes[0].set_xlabel("时间 (秒)", fontproperties=chinese_font)
            axes[0].set_ylabel("频率 (Hz)", fontproperties=chinese_font)
            
            # 添加音素标注
            max_freq = freqs[-1]
            for phoneme in alignment_data["phonemes"]:
                axes[0].axvline(phoneme["start"], color='r', alpha=0.2)
                axes[0].text(
                    (phoneme["start"] + phoneme["end"])/2, 
                    max_freq * 0.9,
                    phoneme["token"],
                    horizontalalignment='center',
                    verticalalignment='top',
                    rotation=45,
                    fontproperties=ipa_font
                )
                axes[0].text(
                    (phoneme["start"] + phoneme["end"])/2,
                    max_freq * 0.7,
                    f'{phoneme["duration"]:.3f}s',
                    horizontalalignment='center',
                    verticalalignment='top',
                    color='red',
                    fontsize=8,
                    fontproperties=chinese_font
                )
            
            # 2. 绘制波形图和词级别对齐
            duration = len(waveform[0]) / 16000
            times = np.linspace(0, duration, len(waveform[0]))
            axes[1].plot(times, waveform[0].numpy(), color='b', alpha=0.6)
            axes[1].set_title("词级别对齐", fontproperties=chinese_font, pad=10)
            axes[1].set_xlabel("时间 (秒)", fontproperties=chinese_font)
            axes[1].set_ylabel("振幅", fontproperties=chinese_font)
            
            # 添加词级别标注
            ymin, ymax = axes[1].get_ylim()
            yrange = ymax - ymin
            axes[1].set_ylim(ymin - yrange * 0.2, ymax + yrange * 0.2)
            
            for word in alignment_data["words"]:
                axes[1].axvline(word["start"], color='g', linestyle='--', alpha=0.5)
                axes[1].axvline(word["end"], color='g', linestyle='--', alpha=0.5)
                axes[1].axvspan(word["start"], word["end"], color='g', alpha=0.1)
                axes[1].text(
                    (word["start"] + word["end"])/2,
                    ymax + yrange * 0.1,
                    f'{word["word"]}\n{word["duration"]:.3f}s',
                    horizontalalignment='center',
                    verticalalignment='bottom',
                    fontproperties=ipa_font
                )
            
            # 添加间隔标注
            for gap in alignment_data["gaps"]:
                word1 = next(w for w in alignment_data["words"] if w["word"] == gap["word1"])
                word2 = next(w for w in alignment_data["words"] if w["word"] == gap["word2"])
                
                mid_point = (word1["end"] + word2["start"]) / 2
                axes[1].text(
                    mid_point,
                    ymin - yrange * 0.1,
                    f'间隔: {gap["gap"]:.3f}s',
                    horizontalalignment='center',
                    verticalalignment='top',
                    color='r',
                    fontproperties=chinese_font
                )
                axes[1].axvspan(word1["end"], word2["start"], color='r', alpha=0.1)
            
            # 设置所有子图的x轴范围
            for ax in axes:
                ax.set_xlim(0, duration)
            
            # 保存图像
            plt.tight_layout()
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            plt.close()
            
        except Exception as e:
            logging.error(f"Error plotting alignments: {str(e)}")
            raise

    def process_all_speakers(self, base_folder: str, output_base: str = None):
        """处理所有说话人文件夹"""
        try:
            base_path = Path(base_folder)
            
            # 获取所有说话人文件夹
            speaker_folders = [d for d in base_path.iterdir() if d.is_dir() and d.name.startswith("speaker")]
            logging.info(f"Found {len(speaker_folders)} speaker folders")
            
            for speaker_folder in speaker_folders:
                try:
                    logging.info(f"\nProcessing speaker folder: {speaker_folder}")
                    if output_base:
                        speaker_output = Path(output_base) / speaker_folder.name
                    else:
                        speaker_output = speaker_folder / "alignments"
                        
                    self.process_speaker_folder(speaker_folder, speaker_output)
                except Exception as e:
                    logging.error(f"Error processing speaker {speaker_folder.name}: {str(e)}")
                    continue
        except Exception as e:
            logging.error(f"Error in process_all_speakers: {str(e)}")
            raise

    def process_all_liaison_types(self, base_folder: str, output_base: str = None):
        """
        递归处理liaison_types下所有连读类型子文件夹的音频文件。
        """
        try:
            base_path = Path(base_folder)
            # 获取所有连读类型子文件夹
            type_folders = [d for d in base_path.iterdir() if d.is_dir()]
            logging.info(f"Found {len(type_folders)} liaison type folders in {base_folder}")
            for type_folder in type_folders:
                try:
                    logging.info(f"\nProcessing liaison type folder: {type_folder}")
                    if output_base:
                        type_output = Path(output_base) / type_folder.name
                    else:
                        type_output = type_folder / "alignments"
                    self.process_speaker_folder(type_folder, type_output)
                except Exception as e:
                    logging.error(f"Error processing liaison type {type_folder.name}: {str(e)}")
                    continue
        except Exception as e:
            logging.error(f"Error in process_all_liaison_types: {str(e)}")
            raise

    def extract_liaison_features(self, waveform: torch.Tensor, sample_rate: int, 
                               phoneme1_end: float, phoneme2_start: float,
                               phoneme1_duration: float = None,
                               phoneme2_duration: float = None,
                               window_size: float = 0.04) -> dict:
        """提取可能连读处的声学特征
        
        Args:
            waveform: 音频波形
            sample_rate: 采样率
            phoneme1_end: 第一个音素结束时间(秒)
            phoneme2_start: 第二个音素开始时间(秒)
            phoneme1_duration: 第一个音素持续时间(秒)
            phoneme2_duration: 第二个音素持续时间(秒)
            window_size: 窗口大小(秒)，默认20ms
        """
        try:
            # 计算边界中点
            boundary_point = (phoneme1_end + phoneme2_start) / 2
            
            # 计算窗口范围（确保不超出音频范围）
            start_time = max(0, boundary_point - window_size)
            end_time = min(waveform.shape[1] / sample_rate, boundary_point + window_size)
            
            # 转换为采样点索引
            start_idx = int(start_time * sample_rate)
            end_idx = int(end_time * sample_rate)
            boundary_idx = int(boundary_point * sample_rate)
            
            # 提取窗口内的音频段
            window = waveform[:, start_idx:end_idx]
            
            features = {}
            
            # 1. 静默时间比
            silence_ratio = (phoneme2_start - phoneme1_end) / (end_time - start_time)
            features['silence_ratio'] = float(silence_ratio)
            
            # 2. 基频特征
            f0, voiced_flag, voiced_probs = librosa.pyin(
                window.squeeze().numpy(),
                fmin=librosa.note_to_hz('C2'),
                fmax=librosa.note_to_hz('C7'),
                sr=sample_rate
            )
            
            if f0 is not None and len(f0) > 2:
                # 去除NaN值并确保x和y长度匹配
                valid_f0 = f0[~np.isnan(f0)]
                if len(valid_f0) > 2:  # 确保有足够的有效点
                    t = np.arange(len(valid_f0))  # 创建对应长度的时间序列
                    f0_slope = np.polyfit(t, valid_f0, 1)[0]
                    f0_delta = np.gradient(valid_f0)
                    f0_delta2 = np.gradient(f0_delta)
                    
                    features.update({
                        'f0_slope': float(f0_slope),
                        'f0_delta_mean': float(np.mean(f0_delta)),
                        'f0_delta2_mean': float(np.mean(f0_delta2))
                    })
            
            # 3. 能量特征
            rms = librosa.feature.rms(y=window.squeeze().numpy())[0]
            if len(rms) > 2:
                # 能量斜率
                energy_slope = np.polyfit(np.arange(len(rms)), rms, 1)[0]
                # 能量变化速率
                energy_delta = np.gradient(rms)
                # 能量加速度
                energy_delta2 = np.gradient(energy_delta)
                
                features.update({
                    'energy_slope': float(energy_slope),
                    'energy_delta_mean': float(np.mean(energy_delta)),
                    'energy_delta2_mean': float(np.mean(energy_delta2))
                })
            
            # 4. 频谱特征
            # 计算合适的 FFT 窗口大小
            n_samples = window.shape[1]  # 获取信号长度
            n_fft = min(2048, n_samples)  # 确保 n_fft 不超过信号长度
            # 选择合适的 hop_length
            hop_length = n_fft // 4  # 通常是 n_fft 的 1/4
            
            # 谱流量计算
            spec = np.abs(librosa.stft(window.squeeze().numpy(), 
                                     n_fft=n_fft, 
                                     hop_length=hop_length,
                                     win_length=min(n_fft, n_samples)))
            if spec.shape[1] > 1:  # 确保有足够的帧数来计算差分
                spectral_flux = np.mean(np.diff(spec, axis=1))
                features['spectral_flux'] = float(spectral_flux)
            else:
                features['spectral_flux'] = 0.0
            
            # 过零率
            zcr = librosa.feature.zero_crossing_rate(window.squeeze().numpy())[0]
            features['zcr_mean'] = float(np.mean(zcr))
            
            # 共振峰特征
            formants = self.get_formants(window.squeeze().numpy(), sample_rate)
            if formants is not None:
                features.update(formants)
            
            # 添加音素时长比特征
            if phoneme1_duration is not None and phoneme2_duration is not None:
                duration_ratio = phoneme1_duration / phoneme2_duration if phoneme2_duration > 0 else 0
                features['phoneme_duration_ratio'] = float(duration_ratio)
            
            return features
            
        except Exception as e:
            logging.error(f"Error extracting liaison features: {str(e)}")
            return {}

    def get_formants(self, audio: np.ndarray, sample_rate: int) -> Optional[dict]:
        try:
            frame_length = int(0.025 * sample_rate)  # 25ms帧长
            hop_length = int(0.01 * sample_rate)     # 10ms帧移
            
            f1_trajectory = []
            f2_trajectory = []
            time_points = []
            
            for i in range(0, len(audio) - frame_length, hop_length):
                frame = audio[i:i + frame_length]
                lpc_coeffs = librosa.lpc(frame, order=12)
                roots = np.roots(lpc_coeffs)
                # 筛选单位圆内且虚部为正的根
                valid_roots = roots[
                    (np.abs(roots) < 1) & 
                    (np.imag(roots) > 0)
                ]
                angles = np.angle(valid_roots)
                freqs = angles * sample_rate / (2 * np.pi)
                # 按语音学范围筛选
                valid_freqs = sorted([f for f in freqs if 200 <= f <= 3000])
                if len(valid_freqs) >= 2:
                    f1, f2 = valid_freqs[0], valid_freqs[1]
                    if 200 <= f1 <= 1500 and 800 <= f2 <= 3000:
                        f1_trajectory.append(f1)
                        f2_trajectory.append(f2)
                        time_points.append(i / sample_rate)
            
            # 中值滤波平滑后，计算拟合优度
            if len(f1_trajectory) >= 3:
                f1_smoothed = medfilt(f1_trajectory, 3)
                f2_smoothed = medfilt(f2_trajectory, 3)
                t = np.array(time_points)
                
                # 归一化时间和频率
                t_norm = (t - np.min(t)) / (np.max(t) - np.min(t))
                f1_norm = (f1_smoothed - np.min(f1_smoothed)) / (np.max(f1_smoothed) - np.min(f1_smoothed))
                f2_norm = (f2_smoothed - np.min(f2_smoothed)) / (np.max(f2_smoothed) - np.min(f2_smoothed))
                
                if len(t_norm) >= 3:
                    # 计算F1的拟合优度
                    p1 = np.polyfit(t_norm, f1_norm, 1)
                    y1_fit = np.polyval(p1, t_norm)
                    r2_f1 = 1 - (np.sum((f1_norm - y1_fit)**2) / 
                                np.sum((f1_norm - np.mean(f1_norm))**2))
                    
                    # 计算F2的拟合优度
                    p2 = np.polyfit(t_norm, f2_norm, 1)
                    y2_fit = np.polyval(p2, t_norm)
                    r2_f2 = 1 - (np.sum((f2_norm - y2_fit)**2) / 
                                np.sum((f2_norm - np.mean(f2_norm))**2))
                    
                    return {
                        'f1_f2_transition_r2': float((r2_f1 + r2_f2) / 2),
                        'f1_transition_r2': float(r2_f1),
                        'f2_transition_r2': float(r2_f2)
                    }
            return None
        except Exception as e:
            logging.error(f"Error calculating formants: {str(e)}")
            return None

if __name__ == "__main__":
    try:
        # 修改为liaison_types路径
        base_folder = r"D:\study\研究生\研究方向\新的文件\数据集\filtered_prosodylab_corpus 2.0\speakers\liaison_types"
        output_base = r"D:\study\研究生\研究方向\新的文件\数据集\filtered_prosodylab_corpus 2.0\alignments_liaison_types"
        
        aligner = BatchAligner()
        aligner.process_all_liaison_types(base_folder, output_base)
        logging.info("Batch alignment for all liaison types completed successfully")
    except Exception as e:
        logging.error(f"Fatal error in main: {str(e)}")
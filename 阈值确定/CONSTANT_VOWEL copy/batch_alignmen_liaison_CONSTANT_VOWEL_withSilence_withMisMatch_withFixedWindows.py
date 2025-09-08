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
from scipy.signal import medfilt, get_window, lfilter
from phonemizer import phonemize
from phonemizer.separator import Separator
from pathlib import Path
# import torch.nn.functional as F
from entropy import compute_entropy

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

    def text_to_phones_wav2vec2(self, text: str) -> List[str]:
        """使用 phonemizer 将文本转换为音素序列，仅返回音素序列"""
        text = text.lower()  # 新增：转小写
        phones_str = phonemize(
            text,
            language='en-us',
            backend='espeak',
            separator=Separator(phone='-', word=' '),  # 单词间空格，音素间-分隔，strip=True
            strip=True
        )
        # 返回phones_str字符串
        return phones_str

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
            
            phones_str = self.text_to_phones_wav2vec2(text)
            target_phones = [p for w in phones_str.split() for p in w.split('-')]
            #新增：将音素转为对应的id
            target_phonemes = [self.processor.tokenizer.convert_tokens_to_ids(p) for p in target_phones]
            
            targets = torch.tensor(target_phonemes, dtype=torch.int32)
            # input_lengths = torch.tensor([emission.size(0)], dtype=torch.int32)
            # target_lengths = torch.tensor([len(target_phonemes)], dtype=torch.int32)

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
        alignment_data = {
            "phonemes": [],
            "words": [],
            "gaps": []
        }
        
        # 1. 获取每个单词的音素序列（使用phonemizer，单词间空格，音素间-分隔，方式同force_alignment.py）
        words = text.split()
        word_phones = []
        word_phone_lengths = []

        phones_str = self.text_to_phones_wav2vec2(text)

        word_phones_split = [w.split('-') for w in phones_str.split()]
        if len(words) != len(word_phones_split):
            # 尝试用 global_merge_dict.json 拆分合并的音素
            merge_dict_path = Path(__file__).parent / "global_merge_dict.json"
            if not merge_dict_path.exists():
                logging.warning(f"global_merge_dict.json not found at {merge_dict_path}")
                raise ValueError("Mismatch between number of words and phoneme groups, and no merge dict found.")
            with open(merge_dict_path, "r", encoding="utf-8") as f:
                merge_dict = json.load(f)
            # 合成大写单词组用于查找
            upper_words = [w.upper() for w in words]
            i = 0
            j = 0
            new_word_phones_split = []
            while i < len(upper_words):
                if i < len(upper_words) - 1:
                    pair = f"{upper_words[i]} {upper_words[i+1]}"
                    if pair in merge_dict:
                        # 拆分音素
                        seg = merge_dict[pair].get("phoneme_seg")
                        if seg:
                            seg_list = seg.split()
                            # seg_list长度应为2，分别对应两个单词
                            if len(seg_list) == 2:
                                new_word_phones_split.append(seg_list[0].split('-'))
                                new_word_phones_split.append(seg_list[1].split('-'))
                                j += 1
                                
                                i += 2

                                continue
                # 默认单个单词
                new_word_phones_split.append(word_phones_split[j])
                i += 1
                j += 1
            word_phones_split = new_word_phones_split
            if len(words) != len(word_phones_split):
                logging.warning(f"After merge_dict fix, still mismatch: words={len(words)}, phones={len(word_phones_split)}, text: '{text}'")
                raise ValueError("Mismatch between number of words and phoneme groups after merge_dict fix.")
        for w_phs in word_phones_split:
            word_phones.append(w_phs)
            word_phone_lengths.append(len(w_phs))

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
                "duration": word_end - word_start,
                "phonemes": word_phonemes
            }
            alignment_data["words"].append(word_info)
            
            # 在处理单词间隔时添加特征提取
            if word_idx < len(words) - 1:
                current_word_end = word_phonemes[-1]["end"]
                next_word_start = word_spans[word_idx + 1][0].start * frame_duration
                gap = next_word_start - word_spans[word_idx][-1].end * frame_duration
                
                # 获取相邻音素的持续时间
                last_phoneme_duration = word_phonemes[-1]["duration"]  # 当前单词最后一个音素
                next_word_first_phoneme = word_spans[word_idx + 1][0]
                next_phoneme_duration = (
                    next_word_first_phoneme.end - next_word_first_phoneme.start
                ) * frame_duration  # 下一个单词第一个音素
                
                # # 提取特征
                # liaison_features = self.extract_liaison_features(
                #     waveform,
                #     16000,  # 采样率
                #     current_word_end,
                #     next_word_start,
                #     last_phoneme_duration,  # 添加音素持续时间
                #     next_phoneme_duration   # 添加音素持续时间
                # )
                # # 将gap也作为特征之一
                # liaison_features['gap'] = gap

                gap_info = {
                    "word1": word_text,
                    "word2": words[word_idx + 1],
                    "gap": gap,

                    # "features": liaison_features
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

            failed_files = []  # 新增：记录失败文件名
            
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
                    
                    # 保存对齐结果和图像
                    output_file = output_folder / f"{audio_file.stem}_alignment.txt"
                    self.save_alignment(alignment_data, output_file, waveform, text)
                    logging.info(f"Successfully processed {audio_file.name}")
                except Exception as e:
                    logging.error(f"Error processing file {audio_file.name}: {str(e)}")
                    failed_files.append(audio_file.name)
                    continue

            # 新增：统计失败文件数并写入txt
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
                               phoneme1_start: float, phoneme2_start: float,
                               phoneme1_duration: float = None,
                               phoneme2_duration: float = None,
                               window_size: float = 0.02) -> dict:
        """提取可能连读处的声学特征
        
        Args:
            waveform: 音频波形
            sample_rate: 采样率
            phoneme1_start: 第一个单词最后一个音素开始时间(秒)
            phoneme2_start: 第二个音素开始时间(秒)
            phoneme1_duration: 第一个音素持续时间(秒)
            phoneme2_duration: 第二个音素持续时间(秒)
            window_size: 窗口大小(秒)，默认20ms
        """
        try:
           # 修改窗口的计算逻辑
            # 选择上一个单词最后一个音素的开始时间到下一个单词第一个音素的开始时间之后的4帧
            frame_size = int(0.02 * sample_rate)  # 20ms一帧
            start_time = phoneme1_start
            start_time = start_time - 2 * window_size  # 窗口开始时间提前window_size秒
            end_time = start_time + 8 * (frame_size / sample_rate)
            start_idx = int(max(0, start_time * sample_rate))
            end_idx = int(min(waveform.shape[1], end_time * sample_rate))
            
            # 确保窗口长度至少为一帧
            if end_idx <= start_idx:
                end_idx = start_idx + frame_size
            # window = waveform[:, start_idx:end_idx]
            
            # 提取窗口内的音频段
            window = waveform[:, start_idx:end_idx]
            
            features = {}
            
            # 1. 静默时间
           # 1. 静默时间比
            # silence_ratio = (phoneme2_start - phoneme1_end) / (end_time - start_time)
            # features['silence_ratio'] = float(silence_ratio)

            # # 新增：第一个音素能量均值占比和能量斜率
            # if phoneme1_duration is not None and phoneme1_duration > 0:
            #     # 计算第一个音素的采样点范围
            #     phoneme1_start_time = phoneme1_end - phoneme1_duration
            #     phoneme1_start_idx = int(max(0, phoneme1_start_time * sample_rate))
            #     phoneme1_end_idx = int(min(waveform.shape[1], phoneme1_end * sample_rate))
            #     phoneme1_wave = waveform[:, phoneme1_start_idx:phoneme1_end_idx]
            #     # 整个句子的能量
            #     audio = waveform.squeeze().numpy()
            #     energy = np.abs(audio)
            #     threshold = 0.01 * np.max(energy)
            #     nonzero_indices = np.where(energy > threshold)[0]
            #     if len(nonzero_indices) > 0:
            #         start_idx = nonzero_indices[0]
            #         end_idx = nonzero_indices[-1] + 1
            #         voiced_audio = audio[start_idx:end_idx]
            #     else:
            #         voiced_audio = audio  # 若全为静音则退化为全句
            #     sentence_rms = librosa.feature.rms(y=voiced_audio)[0]
            #     sentence_rms_mean = np.mean(sentence_rms)
                # # 第一个音素能量
                # phoneme1_rms = librosa.feature.rms(y=phoneme1_wave.squeeze().numpy())[0]
                # phoneme1_rms_mean = np.mean(phoneme1_rms)
                # # 均值占比
                # if sentence_rms_mean > 0:
                #     features['phoneme1_energy_ratio'] = float(phoneme1_rms_mean / sentence_rms_mean)
                # else:
                #     features['phoneme1_energy_ratio'] = 0.0
                # # 能量斜率
                # if len(phoneme1_rms) > 1:
                #     energy_slope_phoneme1 = np.polyfit(np.arange(len(phoneme1_rms)), phoneme1_rms, 1)[0]
                #     features['phoneme1_energy_slope'] = float(energy_slope_phoneme1)
                # else:
                #     features['phoneme1_energy_slope'] = 0.0

                # # 检测爆破音除阻的高频burst transient
                # # 计算burst区间：上一个音素的开始时间到下一个音素的开始时间
                # burst_start_time = phoneme1_end - phoneme1_duration
                # burst_end_time = phoneme2_start
                # burst_start_idx = int(max(0, burst_start_time * sample_rate))
                # burst_end_idx = int(min(waveform.shape[1], burst_end_time * sample_rate))
                # burst_wave = waveform[:, burst_start_idx:burst_end_idx]

                # # 只分析高频能量（如2kHz-8kHz）
                # if burst_wave.shape[1] > 0:
                #     S = np.abs(librosa.stft(burst_wave.squeeze().numpy(), n_fft=512, hop_length=128))
                #     freqs = librosa.fft_frequencies(sr=sample_rate, n_fft=512)
                #     # 高频区间
                #     high_freq_mask = (freqs >= 2000) & (freqs <= 8000)
                #     high_freq_energy = S[high_freq_mask, :].mean(axis=0)
                #     # 检测是否存在高频冲激条：寻找能量峰值
                #     peak = np.max(high_freq_energy)
                #     mean = np.mean(high_freq_energy)
                #     std = np.std(high_freq_energy)
                #     # 新增：峰值与均值+2*std的差值
                #     features['burst_peak_minus_mean2std'] = float(peak - (mean + 2 * std))
                #     # 原判据
                #     has_burst = peak > mean + 2 * std and peak > 0.01  # 0.01可调整
                #     features['has_burst_transient'] = bool(has_burst)
                #     features['burst_peak'] = float(peak)
                #      # 新增：四分位法判据
                #     q75 = np.percentile(high_freq_energy, 75)
                #     q25 = np.percentile(high_freq_energy, 25)
                #     iqr = q75 - q25
                #     burst_threshold = q75 + 1.5 * iqr
                #     features['burst_peak_minus_quartile'] = float(peak - burst_threshold)
                #     has_burst_quartile = peak > burst_threshold and peak > 0.01
                #     features['has_burst_transient_quartile'] = bool(has_burst_quartile)

                # else:
                #     features['has_burst_transient'] = False
                #     features['has_burst_transient_quartile'] = False
                #     features['burst_peak'] = 0.0
                #     features['burst_peak_minus_mean2std'] = 0.0
                #     features['burst_peak_minus_quartile'] = 0.0
            # 2. 基频特征
            # 通常提取f0的参数如下：
            # fmin=librosa.note_to_hz('C2') (约65.4Hz, 男声下限)
            # fmax=librosa.note_to_hz('C7') (约2093Hz, 女声上限)
            # frame_length=400 (25ms, 采样率16k)
            # hop_length=160 (10ms, 采样率16k)
            # f0, voiced_flag, voiced_probs = librosa.pyin(
            #     window.squeeze().numpy(),
            #     fmin=librosa.note_to_hz('C2'),
            #     fmax=librosa.note_to_hz('C7'),
            #     sr=sample_rate,
            #     frame_length=400,
            #     hop_length=160
            # )
            
            # if f0 is not None and len(f0) > 2:
            #     # 去除NaN值并确保x和y长度匹配
            #     valid_f0 = f0[~np.isnan(f0)]
            #     if len(valid_f0) > 2:  # 确保有足够的有效点
            #         t = np.arange(len(valid_f0))  # 创建对应长度的时间序列
            #         f0_slope = np.polyfit(t, valid_f0, 1)[0]
            #         f0_delta = np.gradient(valid_f0)
            #         f0_delta2 = np.gradient(f0_delta)
                    
            #         features.update({
            #             'f0_slope': float(f0_slope),
            #             'f0_delta_mean': float(np.mean(f0_delta)),
            #             'f0_delta2_mean': float(np.mean(f0_delta2))
            #         })
            
            # 3. 能量特征
            # 使用帧长400，帧移160
            rms = librosa.feature.rms(y=window.squeeze().numpy(), frame_length=400, hop_length=160, center=True)[0]
             # 能量斜率
            energy_slope = np.polyfit(np.arange(len(rms)), rms, 1)[0]
                # 能量变化速率
            energy_delta = np.gradient(rms)
                # 能量加速度
            energy_delta2 = np.gradient(energy_delta)
                
            features.update({
                    'energy_slope': float(energy_slope),
                    'energy_delta_mean': float(np.mean(np.abs(energy_delta))),
                    'energy_delta2_mean': float(np.mean(np.abs(energy_delta2)))
                })
            features['energy_delta_std'] = float(np.std(energy_delta))  # 变化速率波动性
            
            # 4. 频谱特征
            # 计算合适的 FFT 窗口大小
            n_samples = window.shape[1]  # 获取信号长度
            n_fft = 400  # 固定窗长400
            hop_length = 160  # 固定帧移160
            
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
            # zcr = librosa.feature.zero_crossing_rate(window.squeeze().numpy())[0]
            # features['zcr_mean'] = float(np.mean(zcr))
            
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
        """
        使用改进的Burg方法提取共振峰，参考Praat实现
        """
        try:
            # 检查输入音频长度
            if audio is None or len(audio) == 0:
                logging.warning("get_formants: 输入音频为空，跳过共振峰计算")
                return None
            
            # 1. 预加重滤波 (使用固定系数0.83)
            audio_preemph = lfilter([1., 0.83], [1], audio)
            
            # 2. 计算帧参数
            frame_length = 400  # 使用400点的窗长
            hop_length = 160  
            n_frames = int(np.ceil(len(audio_preemph) / hop_length))
            
            # 补零处理
            n_pad = n_frames * frame_length - len(audio_preemph)
            audio_preemph = np.append(audio_preemph, np.zeros(n_pad))
            
            # 3. 准备窗函数
            window = get_window('hann', frame_length, fftbins=False)
            
            # 4. 初始化结果数组
            formant_frq = []  # 所有帧组成的第1/2/3共振峰中心频率
            formant_bw = []   # 所有帧组成的第1/2/3共振峰带宽
            
            # 5. 计算能量并归一化
            energy = []
            for i in range(n_frames):
                frame = audio_preemph[i * hop_length : i * hop_length + frame_length]
                if len(frame) < frame_length:
                    break
                energy.append(np.sum(frame ** 2))
            energy = np.array(energy)
            energy = energy / np.max(energy) if np.max(energy) > 0 else energy
            
            # 6. 逐帧处理
            for i in range(n_frames):
                # 提取并加窗
                frame = audio_preemph[i * hop_length : i * hop_length + frame_length]
                if len(frame) < frame_length:
                    break
                
                # 处理零值
                if np.all(frame == 0):
                    frame[0] = np.finfo(np.float64).eps
                
                frame = frame * window
                
                # 能量检查
                if energy[i] <= 0.005:  # 能量阈值
                    formant_frq.append(np.array([np.nan, np.nan, np.nan]))
                    formant_bw.append(np.array([np.nan, np.nan, np.nan]))
                    continue
                
                # LPC分析 (使用8阶，对应4个共振峰)
                lpc_coeffs = librosa.lpc(frame, order=8)
                
                # 求根
                roots = np.roots(lpc_coeffs)
                roots = np.array([r for r in roots if np.imag(r) >= 0])
                
                # 处理零值
                roots = np.where(roots == 0, np.finfo(np.float64).eps, roots)
                
                # 计算频率和带宽
                angles = np.arctan2(np.imag(roots), np.real(roots))
                freqs = angles * (sample_rate / (2 * np.pi))
                bandwidths = -(sample_rate / np.pi) * np.log(np.abs(roots))
                
                # 按频率排序
                indices = np.argsort(freqs)
                frequencies = freqs[indices]
                bandwidths = bandwidths[indices]
                
                # 筛选共振峰
                formant_f = []  # F1/F2/F3
                formant_b = []  # B1/B2/B3
                
                # 采用共振峰频率和带宽限制条件筛选
                for freq, bw in zip(frequencies, bandwidths):
                    if (200 < freq < sample_rate/2) and (bw < 2000):
                        formant_f.append(freq)
                        formant_b.append(bw)
                
                # 处理结果：确保始终返回3个值
                if len(formant_f) < 3:  # 小于3个，补nan
                    formant_f += ([np.nan] * (3 - len(formant_f)))
                    formant_b += ([np.nan] * (3 - len(formant_b)))
                else:  # 取前三个
                    formant_f = formant_f[:3]
                    formant_b = formant_b[:3]
                
                formant_frq.append(np.array(formant_f))
                formant_bw.append(np.array(formant_b))
            
            # 转置结果数组，使其符合要求的形状(3, n_frames)
            formant_frequencies = np.array(formant_frq).T
            formant_bandwidths = np.array(formant_bw).T
            
            # 计算特征
            result = {}
            
            # 对每个共振峰计算特征
            for i, (freq_traj, bw_traj) in enumerate(zip(formant_frequencies, formant_bandwidths)):
                # 去除NaN值
                valid_freq = freq_traj[~np.isnan(freq_traj)]
                
                if len(valid_freq) >= 3:
                    # 归一化频率
                    freq_norm = (valid_freq - np.min(valid_freq)) / (np.max(valid_freq) - np.min(valid_freq))
                    t_norm = np.linspace(0, 1, len(freq_norm))
                    
                    # 1. 目标偏移
                    result[f'f{i+1}_target_deviation'] = float(np.std(freq_norm))
                    
                    # 2. 过渡速度
                    velocity = np.gradient(freq_norm)
                    result[f'f{i+1}_transition_velocity_mean'] = float(np.mean(np.abs(velocity)))
                    result[f'f{i+1}_transition_velocity_std'] = float(np.std(velocity))
                    
                    # 3. 拟合优度
                    p = np.polyfit(t_norm, freq_norm, 1)
                    y_fit = np.polyval(p, t_norm)
                    r2 = 1 - (np.sum((freq_norm - y_fit)**2) / 
                             np.sum((freq_norm - np.mean(freq_norm))**2))
                    result[f'f{i+1}_transition_r2'] = float(r2)
            
                    # 如果有F1和F2，计算它们的组合特征
                    if 'f1_transition_r2' in result and 'f2_transition_r2' in result:
                        result['f1_f2_transition_r2'] = float((result['f1_transition_r2'] + result['f2_transition_r2']) / 2)
            
                    return result
            
        except Exception as e:
            logging.error(f"Error calculating formants: {str(e)}")
            return None

if __name__ == "__main__":
    try:
        # 只处理labels文件夹中有的文件
        base_folder = r"D:\study\研究生\研究方向\新的文件\数据集\filtered_prosodylab_corpus 2.0\speakers\liaison_types\CONSONANT_VOWEL"
        output_base = r"D:\study\研究生\研究方向\新的文件\数据集\filtered_prosodylab_corpus 2.0\alignments_liaison_types\CONSONANT_VOWEL_withSilence_withMisMatch_withFixedWindows"
        labels_dir = r"D:\study\研究生\研究方向\新的文件\数据集\filtered_prosodylab_corpus 2.0\alignments_liaison_types\CONSONANT_VOWEL\labels"

        aligner = BatchAligner()

        # 只处理labels文件夹中有的文件
        
        label_files = list(Path(labels_dir).glob("*.json"))
        file_stems = [f.stem.replace("_labels", "") for f in label_files]

        base_path = Path(base_folder)
        output_path = Path(output_base)
        output_path.mkdir(parents=True, exist_ok=True)

        for stem in file_stems:
            wav_file = base_path / f"{stem}.wav"
            lab_file = base_path / f"{stem}.lab"
            if wav_file.exists() and lab_file.exists():
                try:
                    waveform, sample_rate = torchaudio.load(str(wav_file))
                    if sample_rate != 16000:
                        waveform = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000)(waveform)
                    with open(lab_file, "r", encoding="utf-8") as f:
                        text = f.read().strip()
                    alignment_data = aligner.get_alignment(waveform, text)
                    output_file = output_path / f"{stem}_alignment.txt"
                    aligner.save_alignment(alignment_data, output_file, waveform, text)
                    logging.info(f"Successfully processed {wav_file.name}")
                except Exception as e:
                    logging.error(f"Error processing file {wav_file.name}: {str(e)}")
            else:
                logging.warning(f"Missing wav or lab file for {stem}")

        # 对齐后再进行gap特征提取
        import glob
        def extract_gap_features_for_alignment(alignment_data, waveform, sample_rate=16000):
            """
            对齐完成后，遍历alignment_data["gaps"]，为每个gap提取特征并写入features字段。
            新增：计算不符合连读规则的gap的平均值，并为每个gap添加gap_to_nonliaison_mean特征。
            新增：为每个gap添加后一个元音起始帧的熵特征（均值、最大值、差值）。
            """
            from liaison_rules import LiaisonRules
            gap_values = []
            nonliaison_gaps = []
            gap_liaison_flags = []
            # # 重新推理logits和熵
            # aligner = BatchAligner()
            inputs = aligner.processor(waveform.squeeze().numpy(), sampling_rate=sample_rate, return_tensors="pt", padding=True)
            with torch.no_grad():
                logits = aligner.model(inputs.input_values.to(aligner.device)).logits[0]  # [num_frames, vocab_size]
            entropy_arr = compute_entropy(logits)
            frame_duration = waveform.shape[1] / sample_rate / logits.shape[0]
            for idx, gap in enumerate(alignment_data["gaps"]):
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
            if nonliaison_gaps:
                nonliaison_gap_mean = float(np.mean(nonliaison_gaps))
            else:
                nonliaison_gap_mean = 1e-6  # 防止除0
            for idx, gap in enumerate(alignment_data["gaps"]):
                word1 = gap["word1"]
                word2 = gap["word2"]
                word1_info = next(w for w in alignment_data["words"] if w["word"] == word1)
                word2_info = next(w for w in alignment_data["words"] if w["word"] == word2)
                phoneme1_start = word1_info["phonemes"][-1]["start"] if "phonemes" in word1_info and word1_info["phonemes"] else 0.0
                phoneme2_start = word2_info["start"]
                last_phoneme_duration = word1_info["phonemes"][-1]["duration"] if "phonemes" in word1_info and word1_info["phonemes"] else None
                next_phoneme_duration = word2_info["phonemes"][0]["duration"] if "phonemes" in word2_info and word2_info["phonemes"] else None
                features = aligner.extract_liaison_features(
                        waveform,
                        sample_rate,
                        phoneme1_start,
                        phoneme2_start,
                        last_phoneme_duration,
                        next_phoneme_duration
                    )
                features["gap_to_nonliaison_mean"] = gap["gap"] / nonliaison_gap_mean if nonliaison_gap_mean != 0 else 0.0
                features["gap"] = gap["gap"]
                # 熵特征提取
                # 元音窗口
                window_vowel = 2
                phoneme2_frame = int(phoneme2_start / frame_duration)
                start_idx_vowel = max(0, phoneme2_frame - window_vowel)
                end_idx_vowel = min(len(entropy_arr), phoneme2_frame + window_vowel + 1)
                entropy_vals_vowel = entropy_arr[start_idx_vowel:end_idx_vowel]
                features["vowel_entropy_mean"] = float(np.mean(entropy_vals_vowel))
                features["vowel_entropy_max"] = float(np.max(entropy_vals_vowel))
                # 辅音窗口
                window_consonant = 1
                phoneme1_frame = int(phoneme1_start / frame_duration)
                start_idx_consonant = max(0, phoneme1_frame - window_consonant)
                end_idx_consonant = min(len(entropy_arr), phoneme1_frame + window_consonant + 1)
                entropy_vals_consonant = entropy_arr[start_idx_consonant:end_idx_consonant]
                features["consonant_entropy_mean"] = float(np.mean(entropy_vals_consonant))
                features["consonant_entropy_max"] = float(np.max(entropy_vals_consonant))
                # 计算前后帧单点熵
                entropy1 = float(entropy_arr[phoneme1_frame])
                entropy2 = float(entropy_arr[phoneme2_frame])
                features["entropy_diff"] = entropy2 - entropy1
                # 新增：元音最大熵/gap，元音最大熵-辅音最大熵/gap
                gap_value = gap["gap"] if gap["gap"] != 0 else 1e-6
                features["vowel_entropy_max_div_gap"] = features["vowel_entropy_max"] / gap_value
                features["vowel_minus_consonant_entropy_max_div_gap"] = (features["vowel_entropy_max"] - features["consonant_entropy_max"]) / gap_value
                gap["features"] = features

        for txt_file in glob.glob(str(Path(output_base) / "*_alignment.txt")):
            with open(txt_file, "r", encoding="utf-8") as f:
                alignment_data = json.load(f)
            wav_file = Path(base_folder) / (Path(txt_file).stem.replace("_alignment", "") + ".wav")
            if wav_file.exists():
                waveform, sample_rate = torchaudio.load(str(wav_file))
                if sample_rate != 16000:
                    waveform = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000)(waveform)
                    sample_rate = 16000
                extract_gap_features_for_alignment(
                    alignment_data, waveform, sample_rate
                )
                with open(txt_file, "w", encoding="utf-8") as f:
                    json.dump(alignment_data, f, ensure_ascii=False, indent=2)
        logging.info("Batch alignment for CONSONANT_VOWEL (partial, by label list) completed successfully")
    except Exception as e:
        logging.error(f"Fatal error in main: {str(e)}")
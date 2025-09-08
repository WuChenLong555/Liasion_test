import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pathlib import Path
import librosa
import torch
import torchaudio
import numpy as np
import matplotlib.pyplot as plt
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
from dataclasses import dataclass
from typing import List, Tuple, Optional
import logging
import torchaudio.functional as F
import json
import librosa
from phonemizer import phonemize
from phonemizer.separator import Separator
from pathlib import Path
from entropy import compute_entropy
from OpenSMILE_FEATURES.opensmile_liaison_extractor_NoFixedWindow import OpenSMILELiaisonExtractor
from R_LINKING import AssimilationAnalyzer  # 新增导入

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
            
            # 初始化OpenSMILE特征提取器
            self.opensmile_extractor = OpenSMILELiaisonExtractor()
            logging.info("OpenSMILE extractor initialized successfully")
            
            # 初始化同化分析器
            self.assimilation_analyzer = AssimilationAnalyzer(self.processor)
            logging.info("Assimilation analyzer initialized successfully")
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

    def get_alignment(self, waveform: torch.Tensor, text: str, audio_file: Path = None, output_folder: Path = None) -> dict:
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
            alignment_data = self.process_alignments(token_spans, frame_duration, text, waveform, aligned_tokens)
            
            # 添加同化特征分析
            alignment_data = self.assimilation_analyzer.get_assimilation_features(alignment_data, emission,token_spans,text,phones_str)
            
            return alignment_data
        
        except Exception as e:
            logging.error(f"Error in alignment process: {str(e)}")
            # 记录详细错误信息
            if audio_file is not None and output_folder is not None:
                failed_detail_txt = output_folder / "failed_detail.txt"
                try:
                    # 读取文本内容
                    text_file = audio_file.with_suffix(".lab")
                    text_content = ""
                    if text_file.exists():
                        with open(text_file, "r", encoding="utf-8") as f:
                            lines = f.readlines()
                            text_content = lines[0].strip() if lines else ""
                    # 获取音素
                    phones_str = self.text_to_phones_wav2vec2(text_content) if text_content else ""
                    with open(failed_detail_txt, "a", encoding="utf-8") as f:
                        f.write(f"文件名: {audio_file.name}\n")
                        f.write(f"文本: {text_content}\n")
                        f.write(f"音素: {phones_str}\n")
                        f.write(f"错误: {str(e)}\n")
                        f.write("--------------------------\n")
                except Exception as log_e:
                    logging.error(f"Error writing failed_detail.txt for {audio_file.name}: {str(log_e)}")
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
        merge_dict_path = Path(__file__).parent.parent.parent / "连读数据集筛选" / "global_merge_dict.json"
        with open(merge_dict_path, "r", encoding="utf-8") as f:
                merge_dict = json.load(f)
        if len(words) != len(word_phones_split):
            # 尝试用 global_merge_dict.json 拆分合并的音素
            merge_dict_path = Path("连读数据集筛选/global_merge_dict.json")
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
                                if seg_list[0].split('-') != word_phones_split[j]:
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
                if len(word_spans[word_idx]) >= 2 and word_spans[word_idx][-2] is not None:
                    last_two_phonemes_gap = (word_spans[word_idx][-1].start - word_spans[word_idx][-2].start) * frame_duration
                    rythem_gap = gap / last_two_phonemes_gap
                    rythem_gap_sub = gap - last_two_phonemes_gap
                # 增加特征，gap和last_two_phonemes_gap的差值
               
                else:
                    rythem_gap = gap / word_phonemes[-1]["duration"]
                    rythem_gap_sub = gap - word_phonemes[-1]["duration"]
                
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
                    "rythem_gap": rythem_gap,
                    "rythem_gap_sub": rythem_gap_sub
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
                    alignment_data = self.get_alignment(waveform, text, audio_file, output_folder)
                    
                    # 保存对齐结果和图像
                    output_file = output_folder / f"{audio_file.stem}_alignment.txt"
                    self.save_alignment(alignment_data, output_file, waveform, text)
                    logging.info(f"Successfully processed {audio_file.name}")
                except Exception as e:
                    logging.error(f"Error processing file {audio_file.name}: {str(e)}")
                    failed_files.append(audio_file.name)
                    # 记录详细错误信息
                    failed_detail_txt = output_folder / "failed_detail.txt"
                    try:
                        # 读取文本内容
                        text_file = audio_file.with_suffix(".lab")
                        text = ""
                        if text_file.exists():
                            with open(text_file, "r", encoding="utf-8") as f:
                                lines = f.readlines()
                                text = lines[0].strip() if lines else ""
                        # 获取音素
                        phones_str = self.text_to_phones_wav2vec2(text) if text else ""
                        with open(failed_detail_txt, "a", encoding="utf-8") as f:
                            f.write(f"文件名: {audio_file.name}\n")
                            f.write(f"文本: {text}\n")
                            f.write(f"音素: {phones_str}\n")
                            # f.write(f"错误: {str(e)}\n")
                            f.write("--------------------------\n")
                    except Exception as log_e:
                        logging.error(f"Error writing failed_detail.txt for {audio_file.name}: {str(log_e)}")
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
            self.plot_alignments(waveform, alignment_data, output_file.with_suffix('.png'))
            
            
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
            
            # 1. 绘制语谱图和音素对齐
            # 计算语谱图参数
            sample_rate = 16000
            frame_length = int(0.02 * sample_rate)  # 20ms
            frame_shift = int(0.01 * sample_rate)   # 10ms
            n_fft = 2048  # FFT点数，用于获得更好的频率分辨率

            # 使用librosa计算语谱图
            D = librosa.stft(waveform[0].numpy(), 
                           n_fft=frame_length,
                           hop_length=frame_shift,
                           win_length=frame_length,
                           window='hann')
            
            # 转换为分贝单位的语谱图
            D_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)
            
            # 绘制语谱图
            img = librosa.display.specshow(D_db, 
                                         sr=sample_rate,
                                         hop_length=frame_shift,
                                         x_axis='time',
                                         y_axis='hz',
                                         ax=axes[0],
                                         cmap='viridis')
            
            axes[0].set_title("音素级别对齐", fontproperties=chinese_font, pad=10)
            axes[0].set_xlabel("时间 (秒)", fontproperties=chinese_font)
            axes[0].set_ylabel("频率 (Hz)", fontproperties=chinese_font)
            
            # 添加颜色条
            # plt.colorbar(img, ax=axes[0], format='%+2.0f dB')
            
            # 添加音素标注
            max_freq = sample_rate // 2  # 奈奎斯特频率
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
            
            # 设置所有子图的x轴范围python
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
            # 使用OpenSMILE提取器获取特征
            opensmile_features = self.opensmile_extractor.extract_liaison_features(
                waveform=waveform,
                sample_rate=sample_rate,
                phoneme1_start=phoneme1_start,
                phoneme2_start=phoneme2_start,
                phoneme1_duration=phoneme1_duration,
                phoneme2_duration=phoneme2_duration,
                window_size=window_size
            )
            
            # 保留原有的duration_ratio和gap特征计算逻辑
            features = opensmile_features.copy()
            
            # 添加音素时长比特征（如果OpenSMILE提取器没有计算的话）
            if phoneme1_duration is not None and phoneme2_duration is not None:
                duration_ratio = phoneme1_duration / phoneme2_duration if phoneme2_duration > 0 else 0
                features['phoneme_duration_ratio'] = float(duration_ratio)
            
          
            return features

        except Exception as e:
            logging.error(f"Error extracting liaison features: {str(e)}")
            return {}

if __name__ == "__main__":
    try:
        # 设置基础文件夹和输出文件夹路径
        base_folder = r"D:\study\研究生\研究方向\新的文件\数据集\filtered_prosodylab_corpus 2.0\alignments_liaison_types\R_LINKING_TIMIT"
        output_base = r"D:\study\研究生\研究方向\新的文件\数据集\filtered_prosodylab_corpus 2.0\alignments_liaison_types\R_LINKING_OpenSmile_TIMIT"

        aligner = BatchAligner()

        # 创建输出目录
        base_path = Path(base_folder)
        output_path = Path(output_base)
        output_path.mkdir(parents=True, exist_ok=True)

        # 获取所有的wav文件
        wav_files = list(base_path.glob("*.wav"))
        logging.info(f"Found {len(wav_files)} wav files in {base_folder}")

        # 处理每个wav文件
        for wav_file in wav_files:
            lab_file = wav_file.with_suffix('.lab')
            if lab_file.exists():
                try:
                    # 读取音频文件
                    waveform, sample_rate = torchaudio.load(str(wav_file))
                    if sample_rate != 16000:
                        waveform = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000)(waveform)
                    
                    # 读取文本文件
                    with open(lab_file, "r", encoding="utf-8") as f:
                        lines = f.readlines()
                        line = lines[0].strip()
                        parts = line.split()
                        if len(parts) > 2 and parts[0].isdigit() and parts[1].isdigit():
                            text = ' '.join(parts[2:])
                        else:
                            text = line
                    
                    # 获取对齐结果
                    alignment_data = aligner.get_alignment(waveform, text, wav_file, output_path)
                    
                    # 保存对齐结果
                    output_file = output_path / f"{wav_file.stem}_alignment.txt"
                    aligner.save_alignment(alignment_data, output_file, waveform, text)
                    logging.info(f"Successfully processed {wav_file.name}")
                except Exception as e:
                    logging.error(f"Error processing file {wav_file.name}: {str(e)}")
            else:
                logging.warning(f"Missing lab file for {wav_file.name}")

        # 对齐后进行gap特征提取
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
            # 重新推理logits和熵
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
                features["gap"] = gap["gap"]
                features["rythem_gap_rel"] = gap["rythem_gap"]
                features["rythem_gap_sub"] = gap["rythem_gap_sub"]
                features["gap_to_nonliaison_mean"] = gap["gap"] / nonliaison_gap_mean if nonliaison_gap_mean != 0 else 0.0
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
                
                # 使用update方法更新特征，而不是直接赋值
                if 'features' not in gap:
                    gap['features'] = {}
                gap['features'].update(features)

        # 为所有生成的对齐文件提取gap特征
        for txt_file in glob.glob(str(output_path / "*_alignment.txt")):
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
        logging.info("Batch alignment for R_LINKING completed successfully")
    except Exception as e:
        logging.error(f"Fatal error in main: {str(e)}")
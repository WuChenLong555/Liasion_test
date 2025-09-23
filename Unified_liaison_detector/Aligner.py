import os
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
from phonemizer import phonemize
from phonemizer.separator import Separator
from pathlib import Path
# import torch.nn.functional as F
# from entropy import compute_entropy
from opensmile_liaison_extractor_NoFixedWindow import OpenSMILELiaisonExtractor
from liaison_rules import LiaisonRules
from liaison_detector import LiaisonJudgmentEngine
from phoneme_mapper import PhonemeMapper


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
            
            # 初始化音素映射器
            self.phoneme_mapper = PhonemeMapper()
            logging.info("Phoneme mapper initialized successfully")
            
            # 初始化OpenSMILE特征提取器
            self.opensmile_extractor = OpenSMILELiaisonExtractor()
            logging.info("OpenSMILE extractor initialized successfully")
            self.thresholds = {
                'PLOSIVE_VOWEL': {  # "gap < 0.05 一定是连读；0.05 < gap < 0.07 时，rythem_gap < 0.5 才是连读"
                    'gap_threshold': 0.05,
                    'rythem_gap': 0.5,
                },
                'FRACATIVE_VOWEL': {  # "gap < 0.05 一定是连读；0.05 < gap < 0.09 时，rythem_gap < 0.8 才是连读"
                    'gap_threshold': 0.05,
                    'rythem_gap': 0.8,
                },
                'LIQUID_VOWEL': {
                    'gap_to_nonliaison_mean': 0.2,
                },
                'H_DROPPING': {  # h_dropping_probability = 0.8,gap_CV = 3
                    'h_dropping_probability': 0.8,  # H音脱落通常gap较大
                    'gap_CV': 3,  # 帧的距离
                },
                'R_LINKING': {
                    'gap_threshold': 0.05,  # R连音gap阈值 recall 1 precision 0.90 cor :-0.6023
                },
                'J_LINKING': {  # gap_th=0.20, audspecRasta_lengthL1norm_sma_percentile1 =0.91
                    'gap_threshold': 0.20,  # 小于
                    'audspecRasta_lengthL1norm_sma_percentile1': 0.91,  # 大于0.91
                },
                'W_LINKING': {
                    'gap_threshold': 0.16,  # J连音gap较小只用gap就够了
                    'audspecRasta_lengthL1norm_sma_percentile1': 0.8,  # 大于0.8
                },
                'PLOSIVE_ELISION': {  # audspecRasta_lengthL1norm_sma_peakMeanMeanDist=0 小于0
                    'audspecRasta_lengthL1norm_sma_peakMeanMeanDist': 0,
                },
                'SAME_CONSONANT': {
                    'gap_threshold': 0.121,  # 相同辅音连读gap很小
                },
                'SH_LINKING': {
                    'gap_threshold': 0.08,  # SH连读gap阈值
                    'audspec_lengthL1norm_sma_peakMeanRel ': 0.5,  # 小于0.5
                },
                'Y_LINKING': {  # Y连读gap阈值
                    'rule_liaison_assimilation_probability': 0.09  # 大于0.1 #rule_liaison_assimilation_probability(row, max_prob = 0.1,
                }
            }
            self.judgment_engine = LiaisonJudgmentEngine()
            logging.info("成功加载连读分析器 successfully")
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

     # 2. 先进行单词级别的对齐

    def _unflatten(self,spans, lengths):
        """将扁平的音素序列按照单词长度重新分组"""
        assert len(spans) == sum(lengths)
        i = 0
        result = []
        for l in lengths:
            result.append(spans[i : i + l])
            i += l
        return result

   
    def token_spans_to_word_spans(self,token_spans, text, phones_str):
        """
        将token_spans转换为word_spans
        """
        words = text.split()
        word_spans = []
        word_phones = []
        word_phone_lengths = []
        word_phones_split = [w.split('-') for w in phones_str.split()]

        if len(words) != len(word_phones_split):
            # 用merge_dict拆分连起来的音素
            merge_dict_path = Path("连读数据集筛选").joinpath("global_merge_dict.json")
            if not merge_dict_path.exists():
                raise ValueError(
                    f"Mismatch between number of words and phoneme groups, and no merge dict found. {merge_dict_path} 不存在"
                )
            with open(merge_dict_path, "r", encoding="utf-8") as f:
                merge_dict = json.load(f)
            upper_words = [w.upper() for w in words]
            i = 0
            j = 0
            new_word_phones_split = []
            while i < len(upper_words):
                if i < len(upper_words) - 1:
                    pair = f"{upper_words[i]} {upper_words[i + 1]}"
                    if pair in merge_dict:
                        seg = merge_dict[pair].get("phoneme_seg")
                        if seg:
                            seg_list = seg.split()
                            if len(seg_list) == 2:
                                if seg_list[0].split('-') != word_phones_split[j]:
                                    new_word_phones_split.append(seg_list[0].split('-'))
                                    new_word_phones_split.append(seg_list[1].split('-'))
                                    j += 1
                                    i += 2
                                continue
                new_word_phones_split.append(word_phones_split[j])
                i += 1
                j += 1
            word_phones_split = new_word_phones_split
            if len(words) != len(word_phones_split):
                raise ValueError(
                    f"Mismatch between number of words and phoneme groups after merge_dict fix. words={len(words)}, phones={len(word_phones_split)}, text: '{text}'"
                )

        for w_phs in word_phones_split:
            word_phones.append(w_phs)
            word_phone_lengths.append(len(w_phs))
        word_spans = self._unflatten(token_spans, word_phone_lengths)
        return word_spans
   

   

    def compute_emission(self, waveform: torch.Tensor, sample_rate: int = 16000) -> tuple:
        """
        从音频波形提取 CTC emission 以及每帧时长。
        
        Args:
            waveform: 音频波形 (1, T)
            sample_rate: 采样率，默认 16k
        Returns:
            (emission [num_frames, vocab], frame_duration_seconds)
        """
        # 计算总时长与帧时长
        duration = waveform.shape[1] / float(sample_rate)
        # 准备输入
        inputs = self.processor(waveform.squeeze().numpy(), sampling_rate=sample_rate, return_tensors="pt", padding=True)
        input_values = inputs.input_values.to(self.device)
        # 前向计算
        with torch.no_grad():
            logits = self.model(input_values).logits
        # 转 log_probs 并取出 batch 维
        log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
        emission = log_probs[0].cpu().detach()  # [num_frames, vocab]
        # 帧时长
        frame_duration = duration / emission.size(0)
        return emission, frame_duration

    def align_with_emission(self, emission: torch.Tensor, frame_duration: float, text: str, waveform: Optional[torch.Tensor] = None):
        """
        使用已计算的 emission 与文本进行强制对齐，并返回对齐结果。
        
        Args:
            emission: [num_frames, vocab] 的发射概率（log space）
            frame_duration: 每帧时长（秒）
            text: 文本
            waveform: 可选，用于后续特征引用
        Returns:
            alignment_data 字典
        """
        # 文本转目标音素 id
        phones_str = self.text_to_phones_wav2vec2(text)
        target_phones = [p for w in phones_str.split() for p in w.split('-')]
        # 使用音素映射器替代processor
        target_phonemes = [self.phoneme_mapper.phoneme_to_id(p) for p in target_phones]
        targets = torch.tensor(target_phonemes, dtype=torch.int32)
        # 强制对齐
        aligned_tokens, scores = F.forced_align(emission.unsqueeze(0), targets.unsqueeze(0), blank=0)
        aligned_tokens = aligned_tokens[0]
        scores = scores[0].exp()
        # 合并 token 为 span
        token_spans = F.merge_tokens(aligned_tokens, scores)
        # 仅返回 token_spans，由上层转换为 word_spans 并进一步处理
        return token_spans

    def process_alignments(self, word_spans: List[TokenSpan], frame_duration: float, text: str, waveform: torch.Tensor) -> dict:
        """处理对齐结果，计算正确的时间间隔和音素持续时间"""
        alignment_data = {
            "phonemes": [],
            "words": [],
            "gaps": []
        }
        gap_info = {}
        #统计非连读的gap
        non_liaison_gaps = []
        words = text.split()
        # 处理每个单词及其音素
        for word_idx, (word_text, word_span) in enumerate(zip(words, word_spans)):           
            # 在处理单词间隔时添加特征提取
            if word_idx < len(words) - 1:
                next_word_start = word_spans[word_idx + 1][0].start * frame_duration
                gap = next_word_start - word_spans[word_idx][-1].end * frame_duration
                if len(word_spans[word_idx]) >= 2 and word_spans[word_idx][-2] is not None:
                    last_two_phonemes_gap = (word_spans[word_idx][-1].start - word_spans[word_idx][-2].start) * frame_duration
                    rythem_gap = gap / last_two_phonemes_gap
                    rythem_gap_sub = gap - last_two_phonemes_gap
                else:
                    # 使用最后一个音素自身时长作节奏基准（end - start）
                    last_end = word_spans[word_idx][-1].end * frame_duration
                    last_start = word_spans[word_idx][-1].start * frame_duration
                    last_dur = max(1e-6, last_end - last_start)
                    rythem_gap = gap / last_dur
                    rythem_gap_sub = gap - last_dur
                
                last_phone_span = word_spans[word_idx][-1]
                first_phone_span = word_spans[word_idx + 1][0]
                # 使用音素映射器获取音素文本
                last_phoneme = self.phoneme_mapper.id_to_phoneme_text(last_phone_span.token)
                first_phoneme = self.phoneme_mapper.id_to_phoneme_text(first_phone_span.token)
                LiasionType = LiaisonRules.check_liaison(last_phoneme, first_phoneme, words[word_idx + 1])
                # 记录严格非连读样本（用于 LIQUID_VOWEL 基线）
                if LiasionType is None:
                    non_liaison_gaps.append(gap)
                    continue
                
                if LiasionType == "H_DROPPING":
                    gap_CV = word_spans[word_idx + 1][1].start - word_spans[word_idx][-1].end
                    h_dropping_probability = word_spans[word_idx + 1][1].score
                    gap_info = {
                    "LiasionType": LiasionType,
                    "gap_CV": gap_CV,
                    "h_dropping_probability": h_dropping_probability,
                    "word1": word_text,
                    "word2": words[word_idx + 1],
                    "first_word_index": word_idx,
                    "second_word_index": word_idx + 1,
                    "is_liaison": False,
                    "text": ""
                    # "features": liaison_features
                    }
                

                    # gap_info = {
                    # "LiasionType": LiasionType,
                    # "word1": word_text,
                    # "word2": words[word_idx + 1],
                    #  }
                #根据LiasionType进行连读特征提取和连读判断
                if LiasionType is not None and LiasionType != "LIQUID_VOWEL":
                    #得到通用的的特征序列
                    gap_info = {
                    "LiasionType": LiasionType,
                    "word1": word_text,
                    "word2": words[word_idx + 1],
                    "first_word_index": word_idx,
                    "second_word_index": word_idx + 1,
                    "gap": gap,
                    "rythem_gap": rythem_gap,
                    "rythem_gap_sub": rythem_gap_sub,
                    "is_liaison": False,
                    "text": ""
                    # "features": liaison_features
                    }

                    # 若为爆破音相关类型，仅提取所需 OpenSMILE 单一特征,
                    # 这里需要统一的是爆破音加元音一般都是辅音和元音连读而不是省略.
                    if str(LiasionType) in ("PLOSIVE_ELISION", "PLOSIVE_VOWEL"):
                        try:
                            # 计算相邻音素起点与时长（秒）
                            p1_start = word_spans[word_idx][-1].start * frame_duration
                            p1_end = word_spans[word_idx][-1].end * frame_duration
                            p2_start = word_spans[word_idx + 1][0].start * frame_duration
                            p2_end = word_spans[word_idx + 1][0].end * frame_duration
                            p1_dur = max(1e-6, p1_end - p1_start)
                            p2_dur = max(1e-6, p2_end - p2_start)

                            # 仅调用一次提取器，然后选择目标特征
                            feat_dict = self.extract_liaison_features(
                                waveform=waveform,
                                sample_rate=16000,
                                phoneme1_start=p1_start,
                                phoneme2_start=p2_start,
                                phoneme1_duration=p1_dur,
                                phoneme2_duration=p2_dur
                            ) or {}
                            target_key = 'audspecRasta_lengthL1norm_sma_peakMeanMeanDist'
                            gap_info[target_key] = float(feat_dict.get(target_key, 0.0))
                        except Exception as _e:
                            # 静默失败，保持轻量
                            gap_info['audspecRasta_lengthL1norm_sma_peakMeanMeanDist'] = 0.0

                judge_result = self.judgment_engine.judge_by_type(str(LiasionType), gap_info)

                gap_info["is_liaison"] = judge_result[0]
                gap_info["text"] = judge_result[1]
                alignment_data["gaps"].append(gap_info)
        
        # 针对 LIQUID_VOWEL：用非连读 gap 均值作为基线，更新是否连读
        if alignment_data["gaps"]:
            if non_liaison_gaps:
                baseline = float(sum(non_liaison_gaps) / max(1, len(non_liaison_gaps)))
            else:
                # 回退：使用全句 gap 均值，或极小值避免除零
                all_gaps = [g.get("gap", 0.0) for g in alignment_data["gaps"]]
                baseline = float(sum(all_gaps) / max(1, len(all_gaps))) if all_gaps else 1e-6
            if baseline <= 1e-9:
                baseline = 1e-6

            liq_thr = self.thresholds.get('LIQUID_VOWEL', {}).get('gap_to_nonliaison_mean', 0.2)
            for g in alignment_data["gaps"]:
                if str(g.get("LiasionType", "")) == "LIQUID_VOWEL":
                    ratio = float(g.get("gap", 0.0)) / baseline if baseline > 0 else 0.0
                    g["gap_to_nonliaison_mean"] = ratio
                    g["is_liaison"] = bool(ratio < liq_thr)
                    g["text"] = f"ratio<{liq_thr:.3f} (baseline={baseline:.3f})" if g["is_liaison"] else f"ratio>={liq_thr:.3f} (baseline={baseline:.3f})"
        
        return alignment_data


    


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
        # 示例：两步式调用。r请根据自己的数据路径修改。
        # 摩擦音+元音的连读测试和爆破音的测试
        # example_wav = r"D:\study\研究生\研究方向\新的文件\数据集\filtered_prosodylab_corpus 2.0\alignments_liaison_types\CONSONANT_VOWEL\000010069.wav"
        # example_lab = r"D:\study\研究生\研究方向\新的文件\数据集\filtered_prosodylab_corpus 2.0\alignments_liaison_types\CONSONANT_VOWEL\000010069.lab"
        #h_dropping 和 R-LINKING的测试 和 FRACATIVE+vowel的测试以及PLOSIVE_ELISION的测试
        example_wav = r"D:\study\研究生\研究方向\新的文件\数据集\TIMIT 方言录音数据集\data\lisa\data\timit\raw\liaison_results\train\H_DROPPING\SI1139.wav"
        example_lab = r"D:\study\研究生\研究方向\新的文件\数据集\TIMIT 方言录音数据集\data\lisa\data\timit\raw\liaison_results\train\H_DROPPING\SI1139_h_droppingTest.lab"
        
        if example_wav and Path(example_wav).exists() and example_lab and Path(example_lab).exists():
            aligner = BatchAligner()
            waveform, sample_rate = torchaudio.load(str(example_wav))
            print("成功获取waveform")
            if sample_rate != 16000:
                waveform = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000)(waveform)     
            with open(example_lab, "r", encoding="utf-8") as f:
                        text = f.read().strip()
            print(f"成功获取text: {text}")
            # 1) 先提取 emission
            emission, frame_duration = aligner.compute_emission(waveform)
            # 2) 使用 emission + text 完成对齐
            token_spans = aligner.align_with_emission(emission, frame_duration, text, waveform)
            # 3) 将token_spans转换为word_spans
            word_spans = aligner.token_spans_to_word_spans(token_spans,text, aligner.text_to_phones_wav2vec2(text))
            # 4) 进行连读判断
            alignment_data = aligner.process_alignments(word_spans, frame_duration, text, waveform)
            print(alignment_data)       
            # # 获取评分摘要
            # score_summary = phoneme_scorer.get_score_summary(score_results)
            
            # # 更新word_spans中的评分
            # updated_word_spans = phoneme_scorer.update_word_spans_scores(word_spans, score_results)
            
            # # 可选择保存
            # print("=== 连读判断结果 ===")
            # print(alignment_data)
            
            # print("\n=== 音素评分结果 ===")
            # print(f"评分摘要: {score_summary}")
            
            # # 显示详细的评分修正
            # for result in score_results:
            #     if result.liaison_type:
            #         print(f"单词{result.word_idx} 音素{result.phone_idx}: "
            #               f"{result.original_score:.3f} -> {result.corrected_score:.3f} "
            #               f"({result.liaison_type}: {result.correction_reason})")
            
            # aligner.save_alignment(alignment_data, Path("alignment_result.json"), waveform, text)
            logging.info("Example alignment and scoring completed")
        else:
            logging.info("Demo paths not set. Skipping main demo run.")
    except Exception as e:
        logging.error(f"Fatal error in main: {str(e)}")
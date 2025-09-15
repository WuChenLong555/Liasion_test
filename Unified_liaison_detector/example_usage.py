#!/usr/bin/env python3
"""
音素评分模块使用示例
展示如何在实际项目中使用PhonemeScorer
"""

import torch
import torchaudio
from pathlib import Path
import logging
from Aligner import BatchAligner
from phoneme_scorer import PhonemeScorer

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def analyze_speech_with_liaison_scoring(audio_path: str, text_path: str):
    """
    完整的语音分析流程，包含连读判断和音素评分
    
    Args:
        audio_path: 音频文件路径
        text_path: 文本文件路径
    """
    try:
        # 1. 初始化组件
        aligner = BatchAligner()
        phoneme_scorer = PhonemeScorer()
        
        # 2. 加载数据
        waveform, sample_rate = torchaudio.load(audio_path)
        if sample_rate != 16000:
            waveform = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000)(waveform)
        
        with open(text_path, "r", encoding="utf-8") as f:
            text = f.read().strip()
        
        logging.info(f"分析文本: {text}")
        
        # 3. 语音对齐
        emission, frame_duration = aligner.compute_emission(waveform)
        token_spans = aligner.align_with_emission(emission, frame_duration, text, waveform)
        word_spans = aligner.token_spans_to_word_spans(
            token_spans, text, aligner.text_to_phones_wav2vec2(text)
        )
        
        # 4. 连读判断
        alignment_data = aligner.process_alignments(word_spans, frame_duration, text, waveform)
        
        # 5. 音素评分
        score_results = phoneme_scorer.score_phonemes(
            emission=emission,
            word_spans=word_spans,
            text=text,
            liaison_results=alignment_data["gaps"],
            processor=aligner.processor
        )
        
        # 6. 结果分析
        return analyze_results(alignment_data, score_results, phoneme_scorer)
        
    except Exception as e:
        logging.error(f"分析失败: {str(e)}")
        raise

def analyze_results(alignment_data, score_results, phoneme_scorer):
    """分析和展示结果"""
    
    # 连读分析
    liaison_analysis = {
        "total_gaps": len(alignment_data["gaps"]),
        "liaison_count": sum(1 for gap in alignment_data["gaps"] if gap.get("is_liaison", False)),
        "liaison_types": list(set(gap.get("LiasionType") for gap in alignment_data["gaps"] if gap.get("LiasionType"))),
        "liaison_rate": 0.0
    }
    
    if liaison_analysis["total_gaps"] > 0:
        liaison_analysis["liaison_rate"] = liaison_analysis["liaison_count"] / liaison_analysis["total_gaps"]
    
    # 评分分析
    score_summary = phoneme_scorer.get_score_summary(score_results)
    
    # 详细结果
    detailed_results = {
        "liaison_analysis": liaison_analysis,
        "score_analysis": score_summary,
        "detailed_corrections": [
            {
                "word_idx": r.word_idx,
                "phone_idx": r.phone_idx,
                "original_score": r.original_score,
                "corrected_score": r.corrected_score,
                "improvement": r.corrected_score - r.original_score,
                "liaison_type": r.liaison_type,
                "reason": r.correction_reason
            }
            for r in score_results if r.liaison_type
        ]
    }
    
    return detailed_results

def print_analysis_report(results):
    """打印分析报告"""
    
    print("\n" + "="*60)
    print("语音连读与音素评分分析报告")
    print("="*60)
    
    # 连读分析
    liaison = results["liaison_analysis"]
    print(f"\n📊 连读分析:")
    print(f"   总间隔数: {liaison['total_gaps']}")
    print(f"   连读数量: {liaison['liaison_count']}")
    print(f"   连读率: {liaison['liaison_rate']:.1%}")
    print(f"   连读类型: {', '.join(liaison['liaison_types']) if liaison['liaison_types'] else '无'}")
    
    # 评分分析
    score = results["score_analysis"]
    print(f"\n🎯 音素评分分析:")
    print(f"   总音素数: {score['total_phonemes']}")
    print(f"   受连读影响音素数: {score['liaison_affected']}")
    print(f"   原始平均评分: {score['original_avg_score']:.3f}")
    print(f"   修正后平均评分: {score['corrected_avg_score']:.3f}")
    print(f"   评分改善: {score['score_improvement']:+.3f}")
    print(f"   改善率: {(score['score_improvement'] / score['original_avg_score'] * 100):+.1f}%")
    
    # 详细修正
    corrections = results["detailed_corrections"]
    if corrections:
        print(f"\n🔧 详细评分修正:")
        print(f"   {'单词':<4} {'音素':<4} {'原始':<6} {'修正':<6} {'改善':<6} {'类型':<15} {'原因'}")
        print(f"   {'-'*4} {'-'*4} {'-'*6} {'-'*6} {'-'*6} {'-'*15} {'-'*20}")
        
        for corr in corrections:
            print(f"   {corr['word_idx']:<4} {corr['phone_idx']:<4} "
                  f"{corr['original_score']:<6.3f} {corr['corrected_score']:<6.3f} "
                  f"{corr['improvement']:<+6.3f} {corr['liaison_type']:<15} "
                  f"{corr['reason']}")
    else:
        print(f"\n🔧 无连读相关的评分修正")
    
    print("\n" + "="*60)

def main():
    """主函数"""
    # 示例文件路径（请根据实际情况修改）
    example_wav = r"D:\study\研究生\研究方向\新的文件\数据集\filtered_prosodylab_corpus 2.0\alignments_liaison_types\CONSONANT_VOWEL\000010069.wav"
    example_lab = r"D:\study\研究生\研究方向\新的文件\数据集\filtered_prosodylab_corpus 2.0\alignments_liaison_types\CONSONANT_VOWEL\000010069.lab"
    
    if not (Path(example_wav).exists() and Path(example_lab).exists()):
        print("❌ 示例文件不存在，请修改文件路径")
        print(f"   音频文件: {example_wav}")
        print(f"   文本文件: {example_lab}")
        return
    
    try:
        # 进行分析
        results = analyze_speech_with_liaison_scoring(example_wav, example_lab)
        
        # 打印报告
        print_analysis_report(results)
        
        print("\n✅ 分析完成！")
        
    except Exception as e:
        print(f"❌ 分析失败: {str(e)}")
        logging.error(f"Main execution failed: {str(e)}")

if __name__ == "__main__":
    main()

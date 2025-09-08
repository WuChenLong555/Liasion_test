import torch
import torchaudio
import numpy as np
import matplotlib.pyplot as plt
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
import json
import glob
import os

def compute_entropy(logits):
    """
    logits: [num_frames, vocab_size]
    return: [num_frames] 熵
    """
    probs = torch.nn.functional.softmax(logits, dim=-1)
    entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1)
    return entropy.cpu().numpy()

def plot_phoneme_and_entropy(waveform, frame_duration, phoneme_spans, entropy, gap_spans=None, output_file=None):
    """
    waveform: [1, N]
    frame_duration: 每帧时长（秒）
    phoneme_spans: [{'token':..., 'start':..., 'end':...}, ...]
    entropy: [num_frames]
    gap_spans: list of dict, 每个dict包含'phoneme2_start'（秒）等信息
    """
    duration = waveform.shape[1] / 16000
    times = np.linspace(0, duration, waveform.shape[1])
    frame_times = np.arange(len(entropy)) * frame_duration

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    # 波形和音素
    axes[0].plot(times, waveform[0].numpy(), color='b', alpha=0.6)
    axes[0].set_ylabel("振幅")
    axes[0].set_title("音素对齐与波形")
    max_amp = np.max(np.abs(waveform[0].numpy()))
    for ph in phoneme_spans:
        axes[0].axvspan(ph['start'], ph['end'], color='g', alpha=0.2)
        axes[0].text((ph['start'] + ph['end'])/2, max_amp*0.8, ph['token'],
                     ha='center', va='bottom', fontsize=10, rotation=45)
    # 熵散点图+折线图
    axes[1].scatter(frame_times, entropy, color='r', alpha=0.7, label='熵-散点')
    axes[1].plot(frame_times, entropy, color='r', linewidth=1.5, label='熵-折线')
    axes[1].set_ylabel("熵")
    axes[1].set_xlabel("时间 (秒)")
    axes[1].set_title("每帧模型输出熵")
    for ph in phoneme_spans:
        axes[1].axvspan(ph['start'], ph['end'], color='g', alpha=0.1)
        axes[1].text((ph['start'] + ph['end'])/2, np.max(entropy)*0.9, ph['token'],
                     ha='center', va='bottom', fontsize=9, rotation=45)
    # 高亮gap窗口
    if gap_spans is not None:
        for gap in gap_spans:
            phoneme2_start = gap['phoneme2_start']
            window = gap.get('window', 2)
            phoneme2_frame = int(phoneme2_start / frame_duration)
            start_idx = max(0, phoneme2_frame - window)
            end_idx = min(len(entropy), phoneme2_frame + window + 1)
            start_time = start_idx * frame_duration
            end_time = end_idx * frame_duration
            axes[1].axvspan(start_time, end_time, color='orange', alpha=0.2, label='熵窗口' if '熵窗口' not in axes[1].get_legend_handles_labels()[1] else None)
            axes[1].axvline(phoneme2_start, color='orange', linestyle='--', alpha=0.8)
    handles, labels = axes[1].get_legend_handles_labels()
    if '熵窗口' in labels:
        axes[1].legend()
    plt.tight_layout()
    if output_file:
        plt.savefig(output_file, dpi=200)
        plt.close()
    else:
        plt.show()

if __name__ == "__main__":
    # 批量处理所有alignment.txt文件
    model_name = "facebook/wav2vec2-lv-60-espeak-cv-ft"
    processor = Wav2Vec2Processor.from_pretrained(model_name)
    model = Wav2Vec2ForCTC.from_pretrained(model_name)
    model.eval()

    # 指定alignment文件夹
    alignment_dir = r"D:\study\研究生\研究方向\新的文件\数据集\filtered_prosodylab_corpus 2.0\alignments_liaison_types\CONSONANT_VOWEL_withSilence_withMisMatch_withFixedWindows"
    # 对应的wav文件夹
    wav_dir = r"D:\study\研究生\研究方向\新的文件\数据集\filtered_prosodylab_corpus 2.0\speakers\liaison_types\CONSONANT_VOWEL"

    for txt_file in glob.glob(os.path.join(alignment_dir, "*_alignment.txt")):
        try:
            # 读取对齐结果
            with open(txt_file, "r", encoding="utf-8") as f:
                alignment_data = json.load(f)
            phoneme_spans = alignment_data["phonemes"]
            gap_spans = []
            if "gaps" in alignment_data:
                for gap in alignment_data["gaps"]:
                    word2_info = next(w for w in alignment_data["words"] if w["word"] == gap["word2"])
                    phoneme2_start = word2_info["start"]
                    gap_spans.append({"phoneme2_start": phoneme2_start, "window": 2})
            # 找到对应的wav文件
            basename = os.path.basename(txt_file).replace("_alignment.txt", ".wav")
            wav_file = os.path.join(wav_dir, basename)
            if not os.path.exists(wav_file):
                print(f"未找到wav文件: {wav_file}，跳过 {txt_file}")
                continue

            waveform, sample_rate = torchaudio.load(wav_file)
            if sample_rate != 16000:
                waveform = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000)(waveform)
            with torch.no_grad():
                inputs = processor(waveform.squeeze().numpy(), sampling_rate=16000, return_tensors="pt", padding=True)
                input_values = inputs.input_values
                logits = model(input_values).logits[0]  # [num_frames, vocab_size]
            # 计算熵
            entropy = compute_entropy(logits)
            frame_duration = waveform.shape[1] / 16000 / logits.shape[0]
            # 保存熵图
            entropy_fig_path = txt_file.replace("_alignment.txt", "_entropy.png")
            plot_phoneme_and_entropy(waveform, frame_duration, phoneme_spans, entropy, gap_spans=gap_spans, output_file=entropy_fig_path)
            print(f"已保存熵图: {entropy_fig_path}")
        except Exception as e:
            print(f"处理 {txt_file} 时出错: {e}")

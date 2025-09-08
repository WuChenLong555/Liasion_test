import tkinter as tk
from tkinter import ttk, messagebox
import torchaudio
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
import json
from pathlib import Path
from typing import List, Tuple, Dict
from liaison_rules import LiaisonRules
import librosa
import librosa.display
from matplotlib.font_manager import FontProperties
import sounddevice as sd
import threading
import pandas as pd
import subprocess
import logging


class InteractiveLabeler:
    def __init__(self):
        # 配置日志
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        
        self.root = tk.Tk()
        self.root.title("连读标注工具")
        self.root.geometry("1200x800")
        
        # 设置字体
        self.ipa_font = FontProperties(fname='DejaVuSans.ttf')  # 确保字体文件存在
        
        # 创建主框架
        self.main_frame = ttk.Frame(self.root)
        self.main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 创建左侧控制面板
        self.control_frame = ttk.LabelFrame(self.main_frame, text="控制面板")
        self.control_frame.pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=5)
        
        # 创建文件选择和播放按钮
        self.button_frame = ttk.Frame(self.control_frame)
        self.button_frame.pack(pady=5)
        
        self.load_button = ttk.Button(self.button_frame, text="加载音频", command=self.load_audio)
        self.load_button.pack(side=tk.LEFT, padx=2)
        
        self.play_button = ttk.Button(self.button_frame, text="播放音频", command=self.play_audio)
        self.play_button.pack(side=tk.LEFT, padx=2)
        
        # 创建音素对列表
        self.pairs_frame = ttk.LabelFrame(self.control_frame, text="可能的连读音素对")
        self.pairs_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        
        self.pairs_listbox = tk.Listbox(self.pairs_frame, font=('TkDefaultFont', 10))
        self.pairs_listbox.pack(fill=tk.BOTH, expand=True)
        
        # 创建标注按钮
        self.label_frame = ttk.Frame(self.control_frame)
        self.label_frame.pack(fill=tk.X, pady=5)
        
        self.yes_button = ttk.Button(self.label_frame, text="是连读", command=lambda: self.label_liaison(True))
        self.yes_button.pack(side=tk.LEFT, padx=2)
        
        self.no_button = ttk.Button(self.label_frame, text="不连读", command=lambda: self.label_liaison(False))
        self.no_button.pack(side=tk.LEFT, padx=2)
        
        # 创建右侧可视化面板
        self.viz_frame = ttk.LabelFrame(self.main_frame, text="可视化")
        self.viz_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # 设置matplotlib字体，使用系统默认字体
        plt.rcParams['font.family'] = ['sans-serif']
        # 设置备选字体
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial']
        # 解决负号显示问题
        plt.rcParams['axes.unicode_minus'] = False
        
        # 创建图形，增加高度以容纳标注
        self.fig, self.axes = plt.subplots(4, 1, figsize=(10, 12))  # 增加高度从8到12
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.viz_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # 初始化数据
        self.y = None  # librosa音频数据
        self.sr = None  # 采样率
        self.waveform = None
        self.sample_rate = None
        self.alignment_data = None
        self.current_file = None
        self.labels = {}

    def load_audio(self):
        """加载音频文件和对应的对齐结果"""
        from tkinter import filedialog
        
        audio_path = filedialog.askopenfilename(
            title="选择音频文件",
            filetypes=[("WAV files", "*.wav")],
            initialdir=r"D:\study\研究生\研究方向\新的文件\数据集\filtered_prosodylab_corpus 2.0\alignments_liaison_types\CONSONANT_VOWEL"
        )
        
        if not audio_path:
            return
            
        self.current_file = Path(audio_path)
        
        # 使用librosa加载音频
        self.y, self.sr = librosa.load(audio_path)
        self.waveform, self.sample_rate = torchaudio.load(audio_path)
        
        # 加载对齐文件（与音频文件同目录、同名，仅后缀不同）
        alignment_file = self.current_file.parent / f"{self.current_file.stem}_alignment.txt"
        
        if not alignment_file.exists():
            messagebox.showerror("错误", f"未找到对应的对齐文件：\n{alignment_file}")
            return
            
        self.alignment_data = self.load_alignment(alignment_file)
        self.update_visualization()
        self.find_possible_liaisons()

    def play_audio(self):
        """播放音频"""
        if self.y is None:
            messagebox.showwarning("警告", "请先加载音频文件")
            return
        
        def play():
            sd.play(self.y, self.sr)
            sd.wait()
        
        # 在新线程中播放音频
        threading.Thread(target=play).start()

    def load_alignment(self, alignment_file: Path) -> Dict:
        """加载对齐结果"""
        try:
            with open(alignment_file, "r", encoding="utf-8") as f:
                alignment_data = json.load(f)
            
            # 验证必要的字段
            required_fields = ["phonemes", "words", "gaps"]
            for field in required_fields:
                if field not in alignment_data:
                    raise ValueError(f"对齐文件缺少必要字段: {field}")
            
            # 验证每个音素的必要字段
            for phoneme in alignment_data["phonemes"]:
                if not all(key in phoneme for key in ["token", "start", "end", "duration", "score"]):
                    raise ValueError("音素数据格式不正确")
            
            # 验证每个单词的必要字段
            for word in alignment_data["words"]:
                if not all(key in word for key in ["word", "start", "end", "duration"]):
                    raise ValueError("单词数据格式不正确")
            
            # 验证每个间隔的必要字段
            for gap in alignment_data["gaps"]:
                if not all(key in gap for key in ["word1", "word2", "gap"]):
                    raise ValueError("间隔数据格式不正确")
                
                # 检查是否有特征信息
                if "features" in gap:
                    features = gap["features"]
                    # 记录日志但不报错，因为某些特征可能缺失
                    expected_features = {
                        "silence_ratio", "f1_f2_transition_r2", 
                        "spectral_flux", "zcr_mean"
                    }
                    missing_features = expected_features - set(features.keys())
                    if missing_features:
                        logging.warning(f"Gap between {gap['word1']}-{gap['word2']} "
                                      f"missing features: {missing_features}")
            
            logging.info(f"Successfully loaded alignment data from {alignment_file}")
            return alignment_data
            
        except json.JSONDecodeError as e:
            logging.error(f"JSON解析错误: {str(e)}")
            raise
        except Exception as e:
            logging.error(f"加载对齐文件时出错: {str(e)}")
            raise

    def get_audio_features(self, audio_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """使用 librosa 提取音频特征"""
        try:
            # 加载音频
            y, sr = librosa.load(audio_path)
            
            # 1. 提取音强特征
            hop_length = int(0.01 * sr)    # 10ms帧移
            frame_length = int(0.025 * sr) # 25ms帧长
            
            # 计算 RMS 能量
            rms = librosa.feature.rms(
                y=y,
                frame_length=frame_length,
                hop_length=hop_length
            )[0]
            
            # 转换为分贝值，使用1.0作为参考值
            volume_db = librosa.amplitude_to_db(rms, ref=1.0)
            
            # 将分贝值映射到50-100dB范围
            volume_db_adjusted = 50 + ((volume_db + 60) / 60) * 50
            volume_db_adjusted = np.clip(volume_db_adjusted, 50, 100)
            
            # 获取时间点
            times_volume = librosa.times_like(rms, sr=sr, hop_length=hop_length)
            
            # 2. 提取音高特征
            # 提取音高
            f0, voiced_flag, voiced_probs = librosa.pyin(
                y,
                fmin=50,  # 最低频率 50Hz
                fmax=500,  # 最高频率 500Hz
                sr=sr,
                frame_length=frame_length,
                hop_length=hop_length,
                center=True,
                pad_mode='constant'
            )
            
            # 使用较低的概率阈值
            valid_pitch = (voiced_probs > 0.1)  # 降低阈值到0.3
            
            # 将不满足条件的音高值设为NaN
            f0[~valid_pitch] = np.nan
            
            # 去除离群值（使用2倍标准差）
            mean_f0 = np.nanmean(f0)
            std_f0 = np.nanstd(f0)
            f0[(f0 < mean_f0 - 2*std_f0) | (f0 > mean_f0 + 2*std_f0)] = np.nan
            
            # 获取时间点
            times_pitch = librosa.times_like(f0, sr=sr, hop_length=hop_length)
            
            return (times_volume, volume_db_adjusted, times_pitch, f0)
            
        except Exception as e:
            print(f"Error extracting audio features: {str(e)}")
            return (np.array([]), np.array([]), np.array([]), np.array([]))

    def update_visualization(self):
        """更新可视化"""
        if self.y is None:
            return

        # 清除所有子图
        plt.close(self.fig)  # 关闭旧图形

        # 创建新的图形和子图，调整高度和间距以完整显示三个图
        self.fig = plt.figure(figsize=(12, 10))  # 增加宽度和高度
        gs = self.fig.add_gridspec(3, 1, height_ratios=[1, 1, 1], hspace=0.35)
        self.axes = [self.fig.add_subplot(gs[i]) for i in range(3)]

        # 重新设置画布
        self.canvas.figure = self.fig

        # 获取音频总时长
        total_duration = len(self.y) / self.sr

        # 1. 波形图
        self.axes[0].plot(np.linspace(0, total_duration, len(self.y)), self.y)
        self.axes[0].set_title("波形图")
        self.axes[0].set_xlabel("时间 (秒)")
        self.axes[0].set_ylabel("振幅")
        self.axes[0].set_xlim(0, total_duration)

        # 2. 音强图
        times_volume, volume_db, times_pitch, pitch_data = self.get_audio_features(str(self.current_file))
        if len(times_volume) > 0:
            self.axes[1].plot(times_volume, volume_db)
            self.axes[1].set_title("音强")
            self.axes[1].set_xlabel("时间 (秒)")
            self.axes[1].set_ylabel("分贝 (dB)")
            self.axes[1].set_xlim(0, total_duration)
            self.axes[1].set_ylim(50, 100)

        # 3. 语谱图和共振峰轨迹
        D = librosa.amplitude_to_db(np.abs(librosa.stft(self.y, n_fft=1024, hop_length=256)), ref=np.max)
        img = librosa.display.specshow(
            D, sr=self.sr, hop_length=256, x_axis='time', y_axis='hz', ax=self.axes[2], cmap='gray'
        )
        self.axes[2].set_title("语谱图与共振峰轨迹")
        self.axes[2].set_xlabel("时间 (秒)")
        self.axes[2].set_ylabel("频率 (Hz)")
        self.axes[2].set_ylim(0, 8000)
        self.axes[2].set_xlim(0, total_duration)

        # 添加音素和单词标注
        if self.alignment_data:
            # 获取当前选中的词对
            selection = self.pairs_listbox.curselection()
            selected_pair = None
            if selection:
                pair_str = self.pairs_listbox.get(selection[0])
                selected_words = pair_str.split(":")[0].strip()
                word1, word2 = selected_words.split("-")
                selected_pair = (word1, word2)
            
            # 只为前两个图添加标注，不为语谱图（第三个图）添加标注
            for ax in self.axes[:2]:
                # 绘制音素边界和标签
                for phoneme in self.alignment_data["phonemes"]:
                    # 音素边界线
                    ax.axvline(phoneme["start"], color='r', alpha=0.2, linestyle=':')
                    # 音素标签，只显示音素符号
                    ax.text(phoneme["start"], ax.get_ylim()[1] * 1.1, 
                           phoneme["token"],
                           rotation=45,
                           fontproperties=self.ipa_font,
                           horizontalalignment='left',
                           verticalalignment='bottom')
                
                # 绘制单词区域和标签
                for word in self.alignment_data["words"]:
                    alpha = 0.3 if selected_pair and word["word"] in selected_pair else 0.1
                    ax.axvspan(word["start"], word["end"], 
                             color='blue', alpha=alpha)
                    ax.text((word["start"] + word["end"])/2, 
                           ax.get_ylim()[0] - (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.1,
                           word["word"],
                           fontproperties=self.ipa_font,
                           horizontalalignment='center',
                           verticalalignment='top')
                
                # 标注词间间隔
                for gap in self.alignment_data["gaps"]:
                    word1_end = next(w["end"] for w in self.alignment_data["words"] 
                                   if w["word"] == gap["word1"])
                    word2_start = next(w["start"] for w in self.alignment_data["words"] 
                                     if w["word"] == gap["word2"])
                    
                    is_selected = (selected_pair and 
                                 gap["word1"] == selected_pair[0] and 
                                 gap["word2"] == selected_pair[1])
                    
                    color = 'yellow' if is_selected else 'red'
                    alpha = 0.3 if is_selected else 0.1
                    ax.axvspan(word1_end, word2_start, color=color, alpha=alpha)
                    
                    # 只为选中的间隔显示时长和共振峰分析
                    if is_selected:
                        ax.text((word1_end + word2_start)/2,
                               ax.get_ylim()[1] * 0.8,
                               f"Gap: {gap['gap']:.3f}s",
                               bbox=dict(facecolor='white', alpha=0.7),
                               horizontalalignment='center',
                               verticalalignment='bottom')
                        
                        # 在语谱图上添加共振峰提取窗口和轨迹
                        # 获取相关单词信息
                        word1_info = next(w for w in self.alignment_data["words"] if w["word"] == gap["word1"])
                        word2_info = next(w for w in self.alignment_data["words"] if w["word"] == gap["word2"])
                        
                        # 计算共振峰提取窗口
                        frame_size = int(0.02 * self.sr)  # 20ms一帧
                        phoneme1_duration = (word2_info["phonemes"][0]["start"] - word1_info["phonemes"][-1]["start"] 
                                          if word1_info["phonemes"] and word2_info["phonemes"] else None)
                        start_time = word2_start - phoneme1_duration if phoneme1_duration is not None else word2_start
                        end_time = word2_start + 4 * (frame_size / self.sr)
                        
                        # 绘制共振峰分析窗口
                        formant_start = max(0, start_time - 0.02)  # window_size=0.02
                        formant_end = end_time
                        formant_patch = self.axes[2].axvspan(formant_start, formant_end, color='r', alpha=0.1, label='共振峰分析窗口')
                        
                        # 提取并绘制共振峰轨迹
                        start_idx = int(formant_start * self.sr)
                        end_idx = int(formant_end * self.sr)
                        window_audio = self.y[start_idx:end_idx]
                        
                        # 计算共振峰
                        frame_length = int(0.025 * self.sr)  # 25ms帧长
                        hop_length = int(0.01 * self.sr)     # 10ms帧移
                        
                        f1_trajectory = []
                        f2_trajectory = []
                        f3_trajectory = []
                        time_points = []
                        
                        for i in range(0, len(window_audio) - frame_length, hop_length):
                            frame = window_audio[i:i + frame_length]
                            if len(frame) == frame_length:  # 确保帧长足够
                                # 预加重滤波
                                frame_preemph = np.append(frame[0], frame[1:] - 0.83 * frame[:-1])
                                
                                # LPC分析
                                lpc_coeffs = librosa.lpc(frame_preemph, order=12)
                                roots = np.roots(lpc_coeffs)
                                
                                # 筛选单位圆内且虚部为正的根
                                valid_roots = roots[
                                    (np.abs(roots) < 1) & 
                                    (np.imag(roots) > 0)
                                ]
                                angles = np.angle(valid_roots)
                                freqs = angles * self.sr / (2 * np.pi)
                                
                                # 按语音学范围筛选
                                valid_freqs = sorted([f for f in freqs if 200 <= f <= 3000])
                                if len(valid_freqs) >= 3:
                                    f1, f2, f3 = valid_freqs[0], valid_freqs[1], valid_freqs[2]
                                    if 200 <= f1 <= 1500 and 800 <= f2 <= 3000 and 1500 <= f3 <= 3000:
                                        f1_trajectory.append(f1)
                                        f2_trajectory.append(f2)
                                        f3_trajectory.append(f3)
                                        time_points.append(formant_start + i/self.sr)
                        
                        # 绘制共振峰轨迹
                        if len(time_points) > 0:
                            self.axes[2].plot(time_points, f1_trajectory, 'r-', linewidth=2, alpha=0.7, label='F1')
                            self.axes[2].plot(time_points, f2_trajectory, 'g-', linewidth=2, alpha=0.7, label='F2')
                            self.axes[2].plot(time_points, f3_trajectory, 'b-', linewidth=2, alpha=0.7, label='F3')
                            self.axes[2].legend()
        
        # 调整整体布局，防止标签重叠
        plt.tight_layout(rect=[0, 0, 1, 1])
        self.canvas.draw()

    def find_possible_liaisons(self):
        """查找可能的词间连读音素对"""
        self.pairs_listbox.delete(0, tk.END)
        
        if not self.alignment_data:
            logging.warning("No alignment data available")
            return
        
        # 获取单词间隔信息
        gaps = self.alignment_data["gaps"]
        words = self.alignment_data["words"]
        phonemes = self.alignment_data["phonemes"]
        
        logging.info(f"Found {len(gaps)} gaps between words")
        
        # 首先构建单词到音素的映射
        word_phonemes = {}
        for word in words:
            word_phonemes[word["word"]] = []
            word_start = word["start"]
            word_end = word["end"]
            
            # 找到这个单词的所有音素
            for phoneme in phonemes:
                if word_start <= phoneme["start"] < word_end:
                    word_phonemes[word["word"]].append(phoneme)
        
        # 遍历每个单词间隔
        for gap in gaps:
            word1 = gap["word1"]
            word2 = gap["word2"]
            gap_duration = gap["gap"]
            
            # 只考虑间隔小于0.2秒的单词对
            # if gap_duration >= 0.2:
            #     logging.debug(f"Skipping {word1}-{word2} (gap={gap_duration:.3f}s)")
            #     continue
            
            # 获取两个单词的音素
            word1_phonemes = word_phonemes.get(word1, [])
            word2_phonemes = word_phonemes.get(word2, [])
            
            if not word1_phonemes:
                logging.warning(f"No phonemes found for word: {word1}")
                continue
            if not word2_phonemes:
                logging.warning(f"No phonemes found for word: {word2}")
                continue
            
            # 获取第一个单词的最后一个音素和第二个单词的第一个音素
            last_phoneme = word1_phonemes[-1]
            first_phoneme = word2_phonemes[0]
            
            # 打印音素对信息
            logging.info(f"Checking liaison for: {word1}({last_phoneme['token']}) - "
                        f"{word2}({first_phoneme['token']})")
            
            # 使用LiaisonRules检查是否可能连读
            liaison_type = LiaisonRules.check_liaison(
                last_phoneme["token"], 
                first_phoneme["token"],
                word2=word2,
                position='middle'
            )
            
            if liaison_type:
                # 构建显示信息
                pair_str = (
                    f"{word1}-{word2}: "
                    f"{last_phoneme['token']}-{first_phoneme['token']} "
                    f"({liaison_type}, {gap_duration:.3f}s)"
                )
                logging.info(f"Found liaison: {pair_str}")
                self.pairs_listbox.insert(tk.END, pair_str)
                
                # 添加排序分数
                features = gap.get("features", {})
                f1f2_r2 = features.get("f1_f2_transition_r2", 0)
                silence_ratio = features.get("silence_ratio", 0)
                
                sort_score = (
                    -gap_duration  # 间隔越小越可能连读
                    + f1f2_r2     # 共振峰过渡越明显越可能连读
                    - silence_ratio  # 静音比例越小越可能连读
                    + (last_phoneme['score'] + first_phoneme['score'])/2  # 音素识别准确度
                )
                
                # 存储排序分数
                self.pairs_listbox.sort_scores = getattr(self.pairs_listbox, 'sort_scores', [])
                self.pairs_listbox.sort_scores.append((len(self.pairs_listbox.get(0, tk.END))-1, sort_score))
            else:
                logging.debug(f"No liaison found for: {word1}-{word2}")

    def label_liaison(self, is_liaison: bool):
        """标注连读"""
        selection = self.pairs_listbox.curselection()
        if not selection:
            messagebox.showwarning("警告", "请先选择一个词间音素对")
            return
            
        pair_str = self.pairs_listbox.get(selection[0])
        words = pair_str.split(":")[0].strip()  # 获取单词对
        word1, word2 = words.split("-")
        
        # 从alignment_data中获取对应的gap信息
        gap_info = None
        for gap in self.alignment_data["gaps"]:
            if gap["word1"] == word1 and gap["word2"] == word2:
                gap_info = gap
                break
        
        if not gap_info:
            messagebox.showerror("错误", f"未找到 {word1}-{word2} 对应的gap信息")
            return
        
        # 使用相同的音素查找逻辑
        word_phonemes = {}
        for word in self.alignment_data["words"]:
            word_phonemes[word["word"]] = []
            word_start = word["start"]
            word_end = word["end"]
            
            # 找到这个单词的所有音素
            for phoneme in self.alignment_data["phonemes"]:
                if word_start <= phoneme["start"] < word_end:
                    word_phonemes[word["word"]].append(phoneme)
        
        # 获取两个单词的音素
        word1_phonemes = word_phonemes.get(word1, [])
        word2_phonemes = word_phonemes.get(word2, [])
        
        if not word1_phonemes or not word2_phonemes:
            messagebox.showerror("错误", f"未找到 {word1}-{word2} 的音素信息")
            return
        
        # 获取第一个单词的最后一个音素和第二个单词的第一个音素
        last_phoneme = word1_phonemes[-1]
        first_phoneme = word2_phonemes[0]
        
        # 保存标注结果
        if self.current_file:
            label_file = self.current_file.parent / "labels" / f"{self.current_file.stem}_labels.json"
            label_file.parent.mkdir(exist_ok=True)
            
            # 加载现有标注
            labels = {}
            if label_file.exists():
                with open(label_file, "r", encoding="utf-8") as f:
                    labels = json.load(f)
            
            # 构建完整的标注信息
            labels[words] = {
                "is_liaison": is_liaison,
                "full_info": pair_str,
                "gap_duration": gap_info["gap"],
                "features": gap_info.get("features", {}),
                "phonemes": {
                    "word1_last": {
                        "token": last_phoneme["token"],
                        "duration": last_phoneme["duration"],
                        "score": last_phoneme["score"]
                    },
                    "word2_first": {
                        "token": first_phoneme["token"],
                        "duration": first_phoneme["duration"],
                        "score": first_phoneme["score"]
                    }
                },
                "file_info": {
                    "audio_file": str(self.current_file),
                    "speaker": self.current_file.parent.name,
                    "timestamp": pd.Timestamp.now().isoformat()
                }
            }
            
            # 保存标注
            with open(label_file, "w", encoding="utf-8") as f:
                json.dump(labels, f, ensure_ascii=False, indent=2)
            
            # 从列表中移除已标注的音素对
            self.pairs_listbox.delete(selection[0])
            
            messagebox.showinfo("成功", f"已将 {words} 标注为{'连读' if is_liaison else '不连读'}")

    def run(self):
        """运行程序"""
        self.root.mainloop()

if __name__ == "__main__":
    labeler = InteractiveLabeler()
    labeler.run()

# ====== 运行环境依赖说明 ======
# 如果遇到如下错误：
#   ImportError: DLL load failed while importing _multiarray_umath: 找不到指定的模块。
#   ImportError: numpy.core.multiarray failed to import
# 说明 numpy 及其依赖的动态库未正确安装或版本不兼容。
# 解决方法：
# 1. 推荐使用 Anaconda/Miniconda 环境，并用 conda 安装 numpy、matplotlib、scipy 等科学计算库。
#    conda install numpy matplotlib scipy
# 2. 或者尝试重新安装 numpy：
#    pip uninstall numpy
#    pip install numpy
# 3. 确保 Python 环境中没有多个 numpy 版本冲突，避免手动复制 DLL 文件。
# 4. 若仍有问题，建议删除虚拟环境并重新创建，再用 conda 安装依赖。
# 5. 参考：https://numpy.org/devdocs/user/troubleshooting-importerror.html
# =================================
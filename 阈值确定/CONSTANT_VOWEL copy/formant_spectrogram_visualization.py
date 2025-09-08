import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display
import torchaudio
from scipy.signal import medfilt
import torch
from pathlib import Path
import logging
from scipy.signal import lfilter, get_window
import os
import pandas as pd

logging.basicConfig(level=logging.INFO)

class FormantVisualizer:
    def __init__(self):
        self.sample_rate = 16000  # 采样率固定为16000Hz
        self.n_fft = 2048  # Assuming a default n_fft value
        
    def extract_formants(self, audio: np.ndarray,
                        window_length: int = 400,
                        ts_f_d: float = 200,  # 共振峰频率下限
                        ts_b_u: float = 2000,  # 共振峰带宽上限
                        ts_e: float = 0.005  # 能量阈值
                        ) -> tuple:
        """
        使用改进的Burg方法提取共振峰，参考Praat实现
        
        Args:
            audio: 音频信号
            window_length: 窗口长度(采样点)，默认400点
            ts_f_d: 共振峰频率下限(Hz)，默认200Hz
            ts_b_u: 共振峰带宽上限(Hz)，默认2000Hz
            ts_e: 能量阈值，默认0.01
            
        Returns:
            (formant_frequencies, formant_bandwidths): 共振峰频率和带宽，每个都是shape=(3, n_frames)的numpy数组
        """
        try:
            # 1. 预加重滤波 (使用固定系数0.83)
            audio_preemph = lfilter([1., 0.83], [1], audio)
            
            # 2. 计算帧参数
            frame_length = window_length  # 直接使用400点的窗长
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
                if energy[i] <= ts_e:  # 能量阈值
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
                freqs = angles * (self.sample_rate / (2 * np.pi))
                bandwidths = -(self.sample_rate / np.pi) * np.log(np.abs(roots))
                
                # 按频率排序
                indices = np.argsort(freqs)
                frequencies = freqs[indices]
                bandwidths = bandwidths[indices]
                
                # 筛选共振峰
                formant_f = []  # F1/F2/F3
                formant_b = []  # B1/B2/B3
                
                # 采用共振峰频率和带宽限制条件筛选
                for freq, bw in zip(frequencies, bandwidths):
                    if (ts_f_d < freq < self.sample_rate/2) and (bw < ts_b_u):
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
            
            return formant_frequencies, formant_bandwidths
            
        except Exception as e:
            logging.error(f"提取共振峰时出错: {str(e)}")
            return np.array([[np.nan]*n_frames]*3), np.array([[np.nan]*n_frames]*3)
    
    def save_formants_to_file(self, formant_frequencies: np.ndarray, output_path: str):
        """
        保存共振峰数据到文件
        
        Args:
            formant_frequencies: 共振峰频率数组，shape=(3, n_frames)
            output_path: 输出文件路径
        """
        try:
            # 1. 创建时间点
            n_frames = formant_frequencies.shape[1]
            time_points = np.arange(n_frames) * 160 / self.sample_rate
            
            # 2. 准备数据
            data = {
                'Time(s)': time_points,
                'F1(Hz)': formant_frequencies[0],
                'F2(Hz)': formant_frequencies[1],
                'F3(Hz)': formant_frequencies[2]
            }
            
            # 3. 创建DataFrame并保存
            df = pd.DataFrame(data)
            df.to_csv(output_path, sep='\t', index=False, float_format='%.3f')
            logging.info(f"共振峰数据已保存到: {output_path}")
            
        except Exception as e:
            logging.error(f"保存共振峰数据时出错: {str(e)}")

    def plot_formants_on_spectrogram(self, audio_file: str, output_file: str = None):
        """
        在频谱图上绘制共振峰轨迹（散点图）
        
        Args:
            audio_file: 音频文件路径
            output_file: 输出图像文件路径，如果为None则显示图像
        """
        try:
            # 1. 加载音频
            audio, _ = librosa.load(audio_file, sr=self.sample_rate)
            
            # 2. 计算频谱图
            D = librosa.stft(audio, n_fft=self.n_fft, hop_length=160, win_length=400)
            S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)
            
            # 3. 提取共振峰
            formant_frequencies, formant_bandwidths = self.extract_formants(audio)
            
            # 4. 创建时间轴
            n_frames = S_db.shape[1]
            time_points = np.arange(n_frames) * 160 / self.sample_rate
            
            # 5. 绘图
            plt.figure(figsize=(20, 3))
            
            # 绘制频谱图
            librosa.display.specshow(S_db, y_axis='hz', x_axis='time', sr=self.sample_rate,
                                   hop_length=160, cmap='viridis')
            
            # 绘制共振峰散点图
            colors = ['red', 'blue', 'white']
            labels = ['F1', 'F2', 'F3']
            
            for i, (freq, color, label) in enumerate(zip(formant_frequencies, colors, labels)):
                # 只绘制非NaN值
                valid_indices = ~np.isnan(freq)
                if np.any(valid_indices):
                    plt.scatter(time_points[valid_indices], freq[valid_indices], 
                              c=color, s=10, alpha=0.7, label=label)
            
            plt.colorbar(format='%+2.0f dB')
            plt.title('Spectrogram with Formant Trajectories')
            plt.xlabel('Time (s)')
            plt.ylabel('Frequency (Hz)')
            plt.legend(loc='upper right')
            plt.ylim(0, 5000)  # 限制频率范围到5000Hz
            
            if output_file:
                plt.savefig(output_file, dpi=300, bbox_inches='tight')
                plt.close()
            else:
                plt.show()
                
        except Exception as e:
            logging.error(f"绘制频谱图时出错: {str(e)}")

    def process_audio(self, audio_file: str, output_dir: str = None):
        """
        处理音频文件：提取共振峰，绘制频谱图，保存数据
        
        Args:
            audio_file: 音频文件路径
            output_dir: 输出目录，如果为None则使用音频文件所在目录
        """
        try:
            # 1. 准备输出目录
            if output_dir is None:
                output_dir = os.path.dirname(audio_file)
            os.makedirs(output_dir, exist_ok=True)
            
            # 2. 准备输出文件路径
            base_name = os.path.splitext(os.path.basename(audio_file))[0]
            plot_path = os.path.join(output_dir, f"{base_name}_formants.png")
            data_path = os.path.join(output_dir, f"{base_name}_formants.txt")
            
            # 3. 加载音频并提取共振峰
            audio, _ = librosa.load(audio_file, sr=self.sample_rate)
            formant_frequencies, _ = self.extract_formants(audio)
            
            # 4. 绘制并保存频谱图
            self.plot_formants_on_spectrogram(audio_file, plot_path)
            
            # 5. 保存共振峰数据
            self.save_formants_to_file(formant_frequencies, data_path)
            
            logging.info(f"处理完成: {audio_file}")
            logging.info(f"频谱图已保存到: {plot_path}")
            logging.info(f"共振峰数据已保存到: {data_path}")
            
        except Exception as e:
            logging.error(f"处理音频文件时出错: {str(e)}")

def main():
    # 使用示例
    visualizer = FormantVisualizer()
    
    # 使用原始字符串(r前缀)来处理文件路径
    audio_path = r"D:\study\研究生\研究方向\新的文件\数据集\filtered_prosodylab_corpus 2.0\annotated_output2.0\speaker0024\000240010.wav"
    
    try:
        # 检查文件是否存在
        if not Path(audio_path).exists():
            logging.error(f"音频文件不存在: {audio_path}")
            return
            
        # 检查文件扩展名
        if not audio_path.lower().endswith(('.wav', '.mp3', '.flac')):
            logging.error(f"不支持的音频文件格式: {audio_path}")
            return
            
        logging.info(f"开始处理音频文件: {audio_path}")
        
        # 可以选择分析整个音频文件
        visualizer.process_audio(audio_path)
        
        # 或者只分析特定时间段
        # visualizer.plot_spectrogram_with_formants(audio_path, start_time=1.0, end_time=2.0)
        
    except FileNotFoundError:
        logging.error(f"找不到音频文件: {audio_path}")
    except PermissionError:
        logging.error(f"没有权限访问文件: {audio_path}")
    except Exception as e:
        logging.error(f"运行过程中出错: {str(e)}")
        logging.exception("详细错误信息:")

if __name__ == "__main__":
    main() 
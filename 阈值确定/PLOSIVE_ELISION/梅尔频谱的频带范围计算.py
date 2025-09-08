import numpy as np
import matplotlib.pyplot as plt

def hz_to_mel(hz):
    return 2595 * np.log10(1 + hz / 700)

def mel_to_hz(mel):
    return 700 * (10**(mel / 2595) - 1)

def mel_band_ranges(nBands, lowFreq, highFreq, sample_rate, n_fft=512):
    low_mel = hz_to_mel(lowFreq)
    high_mel = hz_to_mel(highFreq)
    mel_points = np.linspace(low_mel, high_mel, nBands + 2)
    hz_points = mel_to_hz(mel_points)
    # 计算每个频带对应的FFT bin
    bin_points = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)
    return hz_points, bin_points

nBands = 26
lowFreq = 0
highFreq = 8000
sample_rate = 16000
n_fft = 512

hz_points, bin_points = mel_band_ranges(nBands, lowFreq, highFreq, sample_rate, n_fft)

# 可视化三角滤波器
plt.figure(figsize=(12, 6))
freqs = np.linspace(0, sample_rate // 2, n_fft // 2 + 1)
for i in range(1, nBands + 1):
    f_m_minus = hz_points[i - 1]
    f_m = hz_points[i]
    f_m_plus = hz_points[i + 1]
    # 画三角形
    tri_x = [f_m_minus, f_m, f_m_plus]
    tri_y = [0, 1, 0]
    plt.plot(tri_x, tri_y, color='b')
    # 标注频带范围
    plt.fill_between(tri_x, tri_y, alpha=0.2)
    plt.text(f_m, 0.8, f'{i}', ha='center', fontsize=8)

plt.title('梅尔滤波器组（三角形响应）')
plt.xlabel('频率 (Hz)')
plt.ylabel('幅值')
plt.xlim([0, highFreq])
plt.grid(True)
plt.show()

# 输出每个频带的范围
print("每个梅尔频带的范围（Hz）:")
for i in range(nBands):
    print(f"Band {i+1}: {hz_points[i]:.2f} Hz ~ {hz_points[i+2]:.2f} Hz")
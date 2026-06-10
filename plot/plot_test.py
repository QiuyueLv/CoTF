import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import stft

# 生成一个模拟的云工作负载序列
# 这里我们创建一个包含两个频率成分的信号，模拟云工作负载的变化
fs = 1000  # 采样频率
T = 1.0    # 信号时长
t = np.linspace(0, T, int(fs*T), endpoint=False)
f1 = 50    # 频率成分1
f2 = 120   # 频率成分2
signal = np.sin(2 * np.pi * f1 * t) + 0.5 * np.sin(2 * np.pi * f2 * t)

# 计算短时傅里叶变换（STFT）
f, t, Zxx = stft(signal, fs, nperseg=100)

# 绘制时频图
plt.figure(figsize=(10, 6))
plt.pcolormesh(t, f, np.abs(Zxx), shading='gouraud')
plt.title('STFT Magnitude of Cloud Workload Signal')
plt.ylabel('Frequency [Hz]')
plt.xlabel('Time [sec]')
plt.colorbar(label='Magnitude')
plt.tight_layout()
plt.show()

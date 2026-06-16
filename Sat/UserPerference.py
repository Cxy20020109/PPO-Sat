import numpy as np  # numerical arrays
import matplotlib.pyplot as plt  # plotting utilities
from matplotlib.font_manager import *  # font configuration helpers

# 计算服务偏好维度得分
def average_pair_by_col(Q, id):  # 按列号计算均值（
    return (Q[id] + Q[id + 1]) / 2

# 服务偏好 7 维
class Perferece:  # Service preference scoring and visualization
    def __init__(self, Q):  # 根据问卷回答生成评分
        self.PS1 = average_pair_by_col(Q, 0)
        self.PS2 = average_pair_by_col(Q, 2)
        self.PS3 = average_pair_by_col(Q, 4)
        self.PS4 = average_pair_by_col(Q, 6)
        self.PS5 = average_pair_by_col(Q, 8)
        self.PS6 = average_pair_by_col(Q, 10)
        self.PS7 = average_pair_by_col(Q, 12)
        self.vector = [self.PS1, self.PS2, self.PS3, self.PS4, self.PS5, self.PS6, self.PS7]
        
    def weight(self, model):  # project traits onto model weights
        w0 = 0  # initialize price weight
        for (v, a0) in zip(self.vector, model.A[0]):  # align traits and coefficients
            w0 += v * a0  # weighted sum for w0
        w1 = 1 - w0  # enforce w0 + w1 = 1
        return w0, w1  # return two weights

    def show(self):  # draw radar chart of traits
        size = 7  # number of dimensions
        labels = ["PS1", "PS2", "PS3", "PS4", "PS5", "PS6", "PS7", "PS1"]  # axis labels
        font = FontProperties(fname=r'C:/Windows/Fonts/simfang.ttf', size=12)  # Chinese font

        ax = plt.subplot(221, polar=True)  # polar subplot
        # ax.grid(False)

        data = np.array([self.PS1, self.PS2, self.PS3, self.PS4, self.PS5, self.PS6, self.PS7])
        data = np.append(data, data[0])  # close the loop

        theta = np.linspace(0, 2*np.pi, size, endpoint=False)  # angle positions
        theta = np.append(theta, theta[0])  # close the loop

        ax.plot(theta, data, 'r')  # draw outline
        ax.fill(theta, data, 'r', alpha=0.3)  # fill area
        ax.set_xticks(theta)  # set tick positions
        ax.set_xticklabels(labels, y=-0.2, fontproperties=font)  # set tick labels
        ax.set_yticks([-24, -12, 0, 12, 24])  # set radius ticks
        ax.yaxis.set_major_formatter(plt.NullFormatter())  # hide radial labels

        plt.show()  # render plot

import matplotlib.pyplot as plt
import numpy as np

# 设置起点和终点 - 调整为正方形范围
start = np.array([0, -8])
end = np.array([0, 8])  # 调整为正方形范围

# 通道宽度（可调节）- 增加宽度使更可见
channel_width = 2.5

# 创建网格 - 大幅减少箭头密度，调整为正方形范围
x = np.linspace(-10, 10, 12)  # 调整为正方形x范围
y = np.linspace(-10, 10, 12)  # 调整为正方形y范围
X, Y = np.meshgrid(x, y)

# 初始化力方向
U = np.zeros_like(X)
V = np.zeros_like(Y)

# 定义力场 - 通道内引导力，通道外反向力
for i in range(X.shape[0]):
    for j in range(X.shape[1]):
        dist_to_center = abs(X[i, j])  # 到通道中心的距离
        current_pos = np.array([X[i, j], Y[i, j]])
        
        if dist_to_center <= channel_width / 2:
            # 通道内：指向终点的引导力
            vec_to_end = end - current_pos
            norm = np.linalg.norm(vec_to_end)
            if norm != 0:
                vec_to_end = vec_to_end / norm
            else:
                vec_to_end = np.array([0.0, 0.0])
            U[i, j] = vec_to_end[0] * 2.0  # 水平分量
            V[i, j] = vec_to_end[1] * 2.0  # 垂直分量
        else:
            # 通道外：反向力，越远越强，指向远离通道中心
            distance_from_corridor = dist_to_center - channel_width / 2
            force_strength = min(3.0, distance_from_corridor / 2)  # 力强度随距离增加
            
            # 水平力：指向远离通道中心
            horizontal_force = np.sign(X[i, j]) * force_strength
            # 垂直力：随机或向下的反向力
            vertical_force = -force_strength * 0.5  # 向下的反向力
            
            U[i, j] = horizontal_force
            V[i, j] = vertical_force

# 创建图形 - 使用正方形比例
plt.figure(figsize=(8.4, 7.5))

# 设置背景颜色为浅蓝色，模仿示例图片
plt.gca().set_facecolor('lightblue')

# 突出通道区域 - 使用白色突出通道
plt.fill_betweenx(y, -channel_width / 2, channel_width / 2, color='white', alpha=0.8, label='Corridor')
# 添加通道边界线
plt.axvline(x=channel_width/2, color='black', linestyle='-', alpha=0.8, linewidth=2)
plt.axvline(x=-channel_width/2, color='black', linestyle='-', alpha=0.8, linewidth=2)

# 绘制力场箭头 - 模仿示例图片的简洁风格，统一黑色箭头
plt.quiver(X, Y, U, V, angles='xy', scale_units='xy', scale=2.0, 
           width=0.003, headwidth=3, headlength=4, headaxislength=3, 
           color='black', alpha=0.7)

# 起点和终点标记 - 使用星形标记，模仿示例图片
plt.plot(start[0], start[1], '*', color='green', markersize=20, markeredgecolor='darkgreen', markeredgewidth=1, label='Start')
plt.plot(end[0], end[1], '*', color='red', markersize=20, markeredgecolor='darkred', markeredgewidth=1, label='End')
plt.legend(fontsize=16, loc='upper right')  # 增大图例字体

# 图像设置 - 调整坐标轴范围使图形为正方形
plt.xlim(-10, 10)
plt.ylim(-10, 10)
plt.xlabel('X', fontsize=16)
plt.ylabel('Y', fontsize=16)
# 增大坐标轴数字字体
plt.tick_params(axis='both', which='major', labelsize=14)
# 移除标题，适合论文使用
plt.grid(True, alpha=0.2)
plt.tight_layout()
plt.show()
plt.savefig('force_field_channel_width.png', dpi=300, bbox_inches='tight')
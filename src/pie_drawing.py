import matplotlib.pyplot as plt

# 数据：总时间和训练时间（秒）
algorithms = ['Similarity Merge', 'Max', 'GP full']
total_times = [88.23, 93.48, 70.18]
train_times = [0.58, 0.1, 4.92]

# 计算非训练时间
non_train_times = [total - train for total, train in zip(total_times, train_times)]

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for i, ax in enumerate(axes):
    sizes = [train_times[i], non_train_times[i]]
    labels = ['Inference time', 'else(data collection)']
    colors = ['#66b3ff', '#ff9999']
    explode = (0.1, 0)  # 突出显示训练时间部分

    ax.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90,
           colors=colors, explode=explode, shadow=True)
    ax.set_title(algorithms[i])

# plt.suptitle('Time consumption of different algorithms', fontsize=16)
plt.tight_layout()
plt.show()
plt.savefig('pie_chart.png', dpi=300, bbox_inches='tight')  # 保存图像
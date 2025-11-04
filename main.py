import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager


# 设置中文字体
def set_chinese_font():
    try:
        # 尝试使用系统中已有的中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
    except:
        print("警告: 中文字体设置失败，图表可能显示乱码")


# 读取数据并检查结构
def load_data(filename):
    # 先读取数据看看实际结构
    data = np.loadtxt(filename, delimiter=',')
    print(f"数据形状: {data.shape}")
    print(f"前5行数据:")
    for i in range(min(5, len(data))):
        print(f"  第{i + 1}行: {data[i]}")

    # 根据实际数据结构调整
    if data.shape[1] == 3:
        # 三列：面积, 卧室数, 价格
        X = data[:, 0]  # 只取面积特征
        y = data[:, 2]  # 房价
    elif data.shape[1] == 2:
        # 两列：面积, 价格
        X = data[:, 0]  # 面积
        y = data[:, 1]  # 价格
    else:
        # 其他情况，取第一列作为特征，最后一列作为目标
        X = data[:, 0]
        y = data[:, -1]

    return X, y


# 计算成本函数
def compute_cost(X, y, theta):
    m = len(y)
    predictions = X.dot(theta)
    cost = (1 / (2 * m)) * np.sum(np.square(predictions - y))
    return cost


# 梯度下降
def gradient_descent(X, y, theta, alpha, num_iters):
    m = len(y)
    J_history = []

    for i in range(num_iters):
        predictions = X.dot(theta)
        errors = predictions - y

        # 更新参数
        theta0 = theta[0] - (alpha / m) * np.sum(errors)
        theta1 = theta[1] - (alpha / m) * np.sum(errors * X[:, 1])
        theta = np.array([theta0, theta1])

        J_history.append(compute_cost(X, y, theta))

        # 每100次迭代打印一次成本
        if i % 100 == 0:
            print(f"迭代 {i}: 成本 = {J_history[-1]:.2f}")

    return theta, J_history


# 预测函数
def predict(area, theta, X_mean, X_std):
    # 对输入面积进行标准化
    area_norm = (area - X_mean) / X_std
    return theta[0] + theta[1] * area_norm


# 主程序
def main():
    # 设置中文字体
    set_chinese_font()

    # 加载数据
    X, y = load_data('house-prices-data.txt')

    # 打印数据基本信息
    print(f"\n数据样本数量: {len(X)}")
    print(f"面积范围: {X.min():.0f} - {X.max():.0f} 平方英尺")
    print(f"价格范围: ${y.min():.0f} - ${y.max():.0f}")

    # 特征标准化 (使梯度下降更快收敛)
    X_mean = np.mean(X)
    X_std = np.std(X)
    X_norm = (X - X_mean) / X_std

    # 添加偏置项 (x0 = 1)
    X_norm = np.c_[np.ones(len(X_norm)), X_norm]

    # 初始化参数
    theta = np.zeros(2)


    # 设置梯度下降参数
    alpha = 0.1  # 学习率
    num_iters = 1000  # 迭代次数

    # 初始成本
    initial_cost = compute_cost(X_norm, y, theta)
    print(f"\n初始成本: {initial_cost:.2f}")

    # 运行梯度下降
    print("\n运行梯度下降...")
    theta, J_history = gradient_descent(X_norm, y, theta, alpha, num_iters)

    print(f"\n梯度下降完成!")
    print(f"最终参数: theta0 = {theta[0]:.2f}, theta1 = {theta[1]:.2f}")
    print(f"最终成本: {J_history[-1]:.2f}")

    # 绘制结果 - 使用英文标签避免字体问题
    plt.figure(figsize=(15, 5))

    # 1. 成本下降曲线
    plt.subplot(1, 3, 1)
    plt.plot(J_history)
    plt.xlabel('Iterations')
    plt.ylabel('Cost')
    plt.title('Cost Function Convergence')
    plt.grid(True)

    # 2. 原始数据散点图和拟合直线
    plt.subplot(1, 3, 2)
    # 绘制原始数据点
    plt.scatter(X, y, alpha=0.7, color='blue', label='Actual Data')

    # 生成拟合直线
    x_line = np.linspace(X.min(), X.max(), 100)
    y_line = predict(x_line, theta, X_mean, X_std)

    plt.plot(x_line, y_line, 'r-', linewidth=2, label='Regression Line')
    plt.xlabel('House Area (sq ft)')
    plt.ylabel('Price ($)')
    plt.title('House Area vs Price')
    plt.legend()
    plt.grid(True)

    # 3. 预测 vs 实际
    plt.subplot(1, 3, 3)
    predictions = X_norm.dot(theta)
    plt.scatter(y, predictions, alpha=0.7, color='green')
    plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
    plt.xlabel('Actual Price')
    plt.ylabel('Predicted Price')
    plt.title('Predicted vs Actual Price')
    plt.grid(True)

    plt.tight_layout()
    plt.show()

    # 进行预测示例
    print("\n=== 预测示例 ===")
    test_areas = [1500, 2000, 2500, 3000]  # 测试面积

    for area in test_areas:
        predicted_price = predict(area, theta, X_mean, X_std)
        print(f"房屋面积: {area}平方英尺 -> 预测价格: ${predicted_price:.2f}")

    # 显示回归方程
    print(f"\n=== 回归方程 ===")
    print(f"价格 = {theta[0]:.2f} + {theta[1]:.2f} × (面积 - {X_mean:.2f})/{X_std:.2f}")

    # 计算简化后的系数
    intercept = theta[0] - theta[1] * X_mean / X_std
    slope = theta[1] / X_std
    print(f"简化后: 价格 = {intercept:.2f} + {slope:.2f} × 面积")

    # 计算R²分数来评估模型
    predictions = X_norm.dot(theta)
    ss_res = np.sum((y - predictions) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r_squared = 1 - (ss_res / ss_tot)
    print(f"\n模型评估:")
    print(f"R²分数: {r_squared:.4f}")
    print(f"说明模型可以解释 {r_squared * 100:.2f}% 的价格变异")


if __name__ == "__main__":
    main()
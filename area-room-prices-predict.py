import numpy as np
import matplotlib.pyplot as plt



# 设置中文字体
def set_chinese_font():

    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False


# 读取数据 - 修改为处理两个特征
def load_data(filename):
    data = np.loadtxt(filename, delimiter=',')
    print(f"数据形状: {data.shape}")
    print(f"前5行数据:")
    for i in range(min(5, len(data))):
        print(f"  第{i + 1}行: 面积={data[i, 0]}, 卧室={data[i, 1]}, 价格=${data[i, 2]}")

    # 现在使用两个特征：面积和卧室数量
    X = data[:, :2]  # 前两列：面积和卧室数量
    y = data[:, 2]  # 第三列：价格

    return X, y


# 计算成本函数
def compute_cost(X, y, theta):
    m = len(y)
    predictions = X.dot(theta)
    cost = (1 / (2 * m)) * np.sum(np.square(predictions - y))
    return cost


# 梯度下降 - 修改为处理多个特征
def gradient_descent(X, y, theta, alpha, num_iters):
    m = len(y)
    J_history = []

    for i in range(num_iters):
        predictions = X.dot(theta)
        errors = predictions - y

        # 向量化更新所有参数
        theta = theta - (alpha / m) * (X.T.dot(errors))

        J_history.append(compute_cost(X, y, theta))

        if i % 100 == 0:
            print(f"迭代 {i}: 成本 = {J_history[-1]:.2f}")

    return theta, J_history


# 特征标准化 - 修改为处理多个特征
def feature_normalize(X):
    mu = np.mean(X, axis=0)
    sigma = np.std(X, axis=0)
    X_norm = (X - mu) / sigma
    return X_norm, mu, sigma


# 预测函数 - 修改为处理两个特征
def predict(features, theta, mu, sigma):
    # 对新特征进行相同的标准化处理
    features_norm = (features - mu) / sigma
    # 添加偏置项
    features_norm = np.insert(features_norm, 0, 1)
    return features_norm.dot(theta)


# 主程序
def main():
    # 设置中文字体
    set_chinese_font()

    # 加载数据
    X, y = load_data('house-prices-data1.txt')

    # 打印数据基本信息
    print(f"\n数据样本数量: {len(X)}")
    print(f"面积范围: {X[:, 0].min():.0f} - {X[:, 0].max():.0f} 平方英尺")
    print(f"卧室数量范围: {X[:, 1].min():.0f} - {X[:, 1].max():.0f} 个卧室")
    print(f"价格范围: ${y.min():.0f} - ${y.max():.0f}")

    # 特征标准化
    X_norm, mu, sigma = feature_normalize(X)

    # 添加偏置项 (x0 = 1)
    X_norm = np.c_[np.ones(X_norm.shape[0]), X_norm]

    # 初始化参数 - 现在有3个参数：θ₀, θ₁(面积), θ₂(卧室)
    theta = np.zeros(3)

    # 设置梯度下降参数
    alpha = 0.1
    num_iters = 1000

    # 初始成本
    initial_cost = compute_cost(X_norm, y, theta)
    print(f"\n初始成本: {initial_cost:.2f}")

    # 运行梯度下降
    print("\n运行梯度下降...")
    theta, J_history = gradient_descent(X_norm, y, theta, alpha, num_iters)

    print(f"\n梯度下降完成!")
    print(f"最终参数: θ₀ = {theta[0]:.2f}, θ₁(面积) = {theta[1]:.2f}, θ₂(卧室) = {theta[2]:.2f}")
    print(f"最终成本: {J_history[-1]:.2f}")

    # 绘制结果
    plt.figure(figsize=(15, 5))

    # 1. 成本下降曲线
    plt.subplot(1, 3, 1)
    plt.plot(J_history)
    plt.xlabel('Iterations')
    plt.ylabel('Cost')
    plt.title('Cost Function Convergence')
    plt.grid(True)

    # 2. 预测 vs 实际
    plt.subplot(1, 3, 2)
    predictions = X_norm.dot(theta)
    plt.scatter(y, predictions, alpha=0.7, color='green')
    plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
    plt.xlabel('Actual Price')
    plt.ylabel('Predicted Price')
    plt.title('Predicted vs Actual Price')
    plt.grid(True)

    # 3. 残差图
    plt.subplot(1, 3, 3)
    residuals = y - predictions
    plt.scatter(predictions, residuals, alpha=0.7, color='purple')
    plt.axhline(y=0, color='red', linestyle='--')
    plt.xlabel('Predicted Price')
    plt.ylabel('Residuals')
    plt.title('Residual Plot')
    plt.grid(True)

    plt.tight_layout()
    plt.show()

    # 进行预测示例
    print("\n=== 预测示例 ===")
    test_houses = [
        [1500, 2],  # 1500平方英尺, 2个卧室
        [2000, 3],  # 2000平方英尺, 3个卧室
        [2500, 4],  # 2500平方英尺, 4个卧室
        [3000, 3]  # 3000平方英尺, 3个卧室
    ]

    for i, house in enumerate(test_houses):
        area, bedrooms = house
        predicted_price = predict(np.array([area, bedrooms]), theta, mu, sigma)
        print(f"房屋{i + 1}: {area}平方英尺, {bedrooms}个卧室 -> 预测价格: ${predicted_price:.2f}")

    # 显示回归方程
    print(f"\n=== 回归方程 ===")
    print(
        f"价格 = {theta[0]:.2f} + {theta[1]:.2f} × (面积 - {mu[0]:.2f})/{sigma[0]:.2f} + {theta[2]:.2f} × (卧室 - {mu[1]:.2f})/{sigma[1]:.2f}")

    # 计算简化后的系数
    intercept = theta[0] - theta[1] * mu[0] / sigma[0] - theta[2] * mu[1] / sigma[1]
    slope_area = theta[1] / sigma[0]
    slope_bedrooms = theta[2] / sigma[1]
    print(f"简化后: 价格 = {intercept:.2f} + {slope_area:.2f} × 面积 + {slope_bedrooms:.2f} × 卧室")

    # 计算R²分数
    predictions = X_norm.dot(theta)
    ss_res = np.sum((y - predictions) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r_squared = 1 - (ss_res / ss_tot)
    print(f"\n模型评估:")
    print(f"R²分数: {r_squared:.4f}")
    print(f"说明模型可以解释 {r_squared * 100:.2f}% 的价格变异")

    # 与单特征模型对比
    print(f"\n=== 与单特征模型对比 ===")
    print("加入卧室数量后，模型应该能更准确地预测房价！")


if __name__ == "__main__":
    main()
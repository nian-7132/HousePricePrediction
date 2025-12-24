# House Price Prediction - 房价预测

这是一个使用机器学习进行房价预测的Python项目。
This is a Python project for predicting house prices using machine learning.

## 项目介绍 (Project Introduction)

本项目使用线性回归算法来预测房价，基于房屋面积、卧室数量等特征进行预测。
This project uses linear regression algorithms to predict house prices based on features such as house area and number of bedrooms.

### 主要文件 (Main Files)

- `main.py` - 单特征（面积）线性回归 (Single feature linear regression using area)
- `area-room-prices-predict.py` - 多特征（面积+卧室）线性回归 (Multiple feature linear regression using area and bedrooms)
- `re-area-room-prices-predict.py` - 改进的多特征回归实现 (Improved multiple feature regression implementation)
- `vectorization.py` - 向量化实现示例 (Vectorization implementation example)
- `house-prices-data.txt` - 训练数据集（面积，价格）(Training dataset: area, price)
- `house-prices-data1.txt` - 训练数据集（面积，卧室，价格）(Training dataset: area, bedrooms, price)

## 如何获取 GitHub Token (How to Get a GitHub Token)

### 中文说明

GitHub Token（个人访问令牌）用于通过 API 或命令行访问 GitHub 仓库，而无需使用密码。以下是获取 GitHub Token 的详细步骤：

#### 方法一：创建个人访问令牌 (Classic)

1. **登录 GitHub 账户**
   - 访问 https://github.com 并登录您的账户

2. **进入设置页面**
   - 点击右上角的头像
   - 在下拉菜单中选择 "Settings"（设置）

3. **访问开发者设置**
   - 在左侧边栏滚动到底部
   - 点击 "Developer settings"（开发者设置）

4. **创建新令牌**
   - 点击左侧的 "Personal access tokens"（个人访问令牌）
   - 选择 "Tokens (classic)"
   - 点击 "Generate new token"（生成新令牌）
   - 选择 "Generate new token (classic)"

5. **配置令牌**
   - **Note（备注）**: 为令牌添加描述性名称，例如 "HousePricePrediction Project"
   - **Expiration（过期时间）**: 选择令牌的有效期（建议选择有限期限以提高安全性）
   - **Select scopes（选择权限）**: 根据需要选择权限：
     - `repo` - 完整的仓库访问权限（读写）
     - `workflow` - 更新 GitHub Actions 工作流
     - `read:org` - 读取组织信息
     - `gist` - 创建和访问 gists

6. **生成并保存令牌**
   - 点击页面底部的 "Generate token"（生成令牌）
   - **重要**: 立即复制令牌并保存到安全的地方
   - 令牌只会显示一次，离开页面后将无法再次查看

#### 方法二：创建细粒度个人访问令牌 (Fine-grained)

1. **进入 Personal access tokens 设置**
   - 按照上述步骤 1-3 操作

2. **创建细粒度令牌**
   - 点击 "Fine-grained tokens"
   - 点击 "Generate new token"

3. **配置细粒度令牌**
   - **Token name（令牌名称）**: 为令牌命名
   - **Expiration（过期时间）**: 设置过期日期
   - **Repository access（仓库访问）**: 
     - 选择 "Only select repositories" 并选择特定仓库
     - 或选择 "All repositories" 以访问所有仓库
   - **Permissions（权限）**: 
     - 选择仓库权限（Repository permissions）
     - 根据需要设置具体的权限级别（读取、写入等）

4. **生成并保存令牌**
   - 点击 "Generate token"
   - 立即保存令牌到安全位置

### 使用 GitHub Token (Using GitHub Token)

#### 克隆私有仓库
```bash
git clone https://YOUR_TOKEN@github.com/username/repository.git
```

#### 设置为环境变量
```bash
# Linux/Mac
export GITHUB_TOKEN=your_token_here

# Windows
set GITHUB_TOKEN=your_token_here
```

#### 使用 Git 凭证存储
```bash
# 配置 Git 使用凭证助手
git config --global credential.helper store

# 首次推送时输入用户名和 token
git push
# Username: your_username
# Password: your_token
```

### 安全最佳实践 (Security Best Practices)

1. **永远不要提交 token 到代码仓库**
   - 使用 `.gitignore` 忽略包含 token 的文件
   - 使用环境变量或配置文件存储 token

2. **定期轮换 token**
   - 定期创建新 token 并删除旧 token
   - 建议每 3-6 个月更新一次

3. **最小权限原则**
   - 只授予必要的权限
   - 对不同项目使用不同的 token

4. **如果 token 泄露**
   - 立即在 GitHub 设置中撤销（revoke）该 token
   - 创建新的 token 替换

5. **使用 .env 文件**
   ```bash
   # .env 文件示例
   GITHUB_TOKEN=ghp_xxxxxxxxxxxxxxxxxxxx
   ```
   
   确保将 `.env` 添加到 `.gitignore`:
   ```
   .env
   *.env
   ```

---

### English Instructions

GitHub Tokens (Personal Access Tokens) allow you to access GitHub repositories via API or command line without using your password. Here's how to get one:

#### Method 1: Create a Personal Access Token (Classic)

1. **Log in to GitHub**
   - Visit https://github.com and log in to your account

2. **Go to Settings**
   - Click on your profile picture in the top-right corner
   - Select "Settings" from the dropdown menu

3. **Access Developer Settings**
   - Scroll down in the left sidebar
   - Click on "Developer settings"

4. **Create New Token**
   - Click "Personal access tokens" in the left sidebar
   - Select "Tokens (classic)"
   - Click "Generate new token"
   - Choose "Generate new token (classic)"

5. **Configure Token**
   - **Note**: Add a descriptive name, e.g., "HousePricePrediction Project"
   - **Expiration**: Choose token validity period (limited period recommended for security)
   - **Select scopes**: Choose permissions as needed:
     - `repo` - Full repository access (read/write)
     - `workflow` - Update GitHub Actions workflows
     - `read:org` - Read organization information
     - `gist` - Create and access gists

6. **Generate and Save Token**
   - Click "Generate token" at the bottom
   - **Important**: Copy the token immediately and save it securely
   - The token will only be shown once and cannot be viewed again

#### Method 2: Create Fine-grained Personal Access Token

1. **Navigate to Personal Access Tokens**
   - Follow steps 1-3 above

2. **Create Fine-grained Token**
   - Click "Fine-grained tokens"
   - Click "Generate new token"

3. **Configure Fine-grained Token**
   - **Token name**: Name your token
   - **Expiration**: Set expiration date
   - **Repository access**: 
     - Choose "Only select repositories" and select specific repos
     - Or choose "All repositories" for access to all repos
   - **Permissions**: 
     - Select repository permissions
     - Set specific permission levels (read, write, etc.)

4. **Generate and Save Token**
   - Click "Generate token"
   - Save the token immediately in a secure location

### Using GitHub Token

#### Clone Private Repository
```bash
git clone https://YOUR_TOKEN@github.com/username/repository.git
```

#### Set as Environment Variable
```bash
# Linux/Mac
export GITHUB_TOKEN=your_token_here

# Windows
set GITHUB_TOKEN=your_token_here
```

#### Use Git Credential Store
```bash
# Configure Git to use credential helper
git config --global credential.helper store

# Enter username and token on first push
git push
# Username: your_username
# Password: your_token
```

### Security Best Practices

1. **Never commit tokens to code repositories**
   - Use `.gitignore` to ignore files containing tokens
   - Use environment variables or config files to store tokens

2. **Rotate tokens regularly**
   - Create new tokens and delete old ones periodically
   - Recommended every 3-6 months

3. **Principle of least privilege**
   - Only grant necessary permissions
   - Use different tokens for different projects

4. **If token is compromised**
   - Immediately revoke the token in GitHub settings
   - Create a new token to replace it

5. **Use .env files**
   ```bash
   # .env file example
   GITHUB_TOKEN=ghp_xxxxxxxxxxxxxxxxxxxx
   ```
   
   Make sure to add `.env` to `.gitignore`:
   ```
   .env
   *.env
   ```

## 安装依赖 (Installation)

```bash
pip install numpy matplotlib
```

## 运行项目 (Running the Project)

```bash
# 单特征线性回归 (Single feature)
python main.py

# 多特征线性回归 (Multiple features)
python area-room-prices-predict.py

# 改进版多特征回归 (Improved multiple features)
python re-area-room-prices-predict.py
```

## 项目特点 (Features)

- 使用梯度下降算法优化模型参数
- 特征标准化以加速收敛
- 可视化成本函数下降过程
- R²评分评估模型性能
- 支持单特征和多特征预测

## 许可证 (License)

此项目仅用于学习和研究目的。
This project is for learning and research purposes only.

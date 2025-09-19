# 鸢尾花分类预测系统

这是一个基于Streamlit构建的鸢尾花分类预测应用，使用随机森林算法对鸢尾花的种类进行预测。

## 项目特点

- 🌸 基于经典的鸢尾花数据集
- 🧠 使用随机森林算法进行分类预测
- 📊 丰富的数据可视化功能
- 🎯 直观的用户界面和交互体验
- ☁️ 支持一键部署到Streamlit Cloud

## 功能模块

1. **主页** - 项目介绍和使用指南
2. **数据探索** - 鸢尾花数据集的统计分析和可视化
3. **模型训练** - 使用随机森林算法训练分类模型并评估性能
4. **预测** - 根据输入的特征参数预测鸢尾花品种

## 本地运行

1. 克隆或下载本项目
2. 安装依赖：
   ```bash
   pip install -r requirements.txt
   ```
3. 运行应用：
   ```bash
   streamlit run app.py
   ```

## 部署到Streamlit Cloud

1. 将代码推送到GitHub仓库
2. 访问 [Streamlit Cloud](https://streamlit.io/cloud)
3. 使用GitHub账号登录
4. 点击 "New app" 创建新应用
5. 选择你的仓库和分支
6. 设置主文件为 `app.py`
7. 点击 "Deploy!" 开始部署

## 依赖说明

- streamlit: Web应用框架
- scikit-learn: 机器学习算法库
- pandas: 数据处理和分析
- numpy: 数值计算
- plotly: 数据可视化

## 应用截图

![主页](screenshots/home.png)
![数据探索](screenshots/exploration.png)
![模型训练](screenshots/training.png)
![预测](screenshots/prediction.png)

## 许可证

本项目采用MIT许可证，详情请见 [LICENSE](LICENSE) 文件。
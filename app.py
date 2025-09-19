import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import io

# 设置页面配置
st.set_page_config(
    page_title="鸢尾花分类预测",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 页面标题
st.title("🌸 鸢尾花分类预测系统")
st.markdown("---")

# 侧边栏
st.sidebar.title("应用查看")
app_mode = st.sidebar.selectbox(
    "选择模式",
    ["主页", "数据探索", "模型训练", "预测"]
)

# 加载数据
@st.cache_data
def load_data():
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df['target'] = iris.target
    df['species'] = df['target'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
    return iris, df

# 训练模型
@st.cache_resource
def train_model():
    iris, df = load_data()
    X = df.drop(['target', 'species'], axis=1)
    y = df['target']
    
    # 分割数据
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 训练随机森林模型
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    
    # 预测测试集
    y_pred = rf_model.predict(X_test)
    
    # 模型评估
    accuracy = accuracy_score(y_test, y_pred)
    
    return rf_model, accuracy, X_test, y_test, y_pred, X.columns

if app_mode == "主页":
    st.header("欢迎使用鸢尾花分类预测系统")
    
    st.markdown("""
    <div style="background-color: #f0f8ff; padding: 20px; border-radius: 10px; border-left: 5px solid #4b9cd3;">
    <h3>关于鸢尾花数据集</h3>
    <p>鸢尾花数据集是机器学习领域中最经典的数据集之一，由 Ronald Fisher 在 1936 年发表。
    该数据集包含 150 个样本，分为 3 类不同的鸢尾花品种，每类 50 个样本：</p>
    <ul>
        <li><b>Setosa（山鸢尾）</b></li>
        <li><b>Versicolor（变色鸢尾）</b></li>
        <li><b>Virginica（维吉尼亚鸢尾）</b></li>
    </ul>
    <p>每个样本包含 4 个特征（单位：厘米）：</p>
    <ul>
        <li>花萼长度（Sepal Length）</li>
        <li>花萼宽度（Sepal Width）</li>
        <li>花瓣长度（Petal Length）</li>
        <li>花瓣宽度（Petal Width）</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.subheader("应用功能")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(
            """
            <div style="text-align: center; padding: 10px; background-color: #e8f4fd; border-radius: 10px;">
                <h3>📊 数据探索</h3>
                <p>探索鸢尾花数据集的统计信息和可视化图表</p>
            </div>
            """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(
            """
            <div style="text-align: center; padding: 10px; background-color: #e8f4fd; border-radius: 10px;">
                <h3>🧠 模型训练</h3>
                <p>使用随机森林算法训练分类模型</p>
            </div>
            """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(
            """
            <div style="text-align: center; padding: 10px; background-color: #e8f4fd; border-radius: 10px;">
                <h3>🎯 预测</h3>
                <p>输入特征值，预测鸢尾花品种</p>
            </div>
            """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(
            """
            <div style="text-align: center; padding: 10px; background-color: #e8f4fd; border-radius: 10px;">
                <h3>📈 结果分析</h3>
                <p>查看预测结果的详细分析</p>
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.subheader("开始使用")
    st.write("请使用左侧边栏选择您想要查看的功能模块。")

elif app_mode == "数据探索":
    st.header("数据探索")
    
    # 加载数据
    iris, df = load_data()
    
    st.subheader("数据集概览")
    st.write(f"数据集包含 {df.shape[0]} 行和 {df.shape[1]-2} 个特征")
    st.dataframe(df.head())
    
    st.subheader("统计信息")
    st.write(df.describe())
    
    st.subheader("各类别分布")
    species_counts = df['species'].value_counts()
    fig_species = px.pie(values=species_counts.values, names=species_counts.index, 
                         title="鸢尾花种类分布")
    st.plotly_chart(fig_species)
    
    st.subheader("特征分布")
    feature_option = st.selectbox("选择特征", iris.feature_names)
    
    fig_hist = px.histogram(df, x=feature_option, color="species", 
                            title=f"{feature_option} 分布图", 
                            marginal="box")
    st.plotly_chart(fig_hist)
    
    st.subheader("特征相关性热力图")
    corr_matrix = df.iloc[:, :-2].corr()
    fig_corr = px.imshow(corr_matrix, text_auto=True, 
                         title="特征相关性热力图")
    st.plotly_chart(fig_corr)
    
    st.subheader("特征散点图矩阵")
    fig_splom = px.scatter_matrix(df, dimensions=iris.feature_names, 
                                  color="species", 
                                  title="特征散点图矩阵")
    st.plotly_chart(fig_splom)

elif app_mode == "模型训练":
    st.header("模型训练")
    
    # 训练模型
    with st.spinner("正在训练模型..."):
        model, accuracy, X_test, y_test, y_pred, feature_names = train_model()
    
    st.success("模型训练完成！")
    
    st.subheader("模型性能")
    st.metric("准确率", f"{accuracy:.2%}")
    
    # 混淆矩阵
    st.subheader("混淆矩阵")
    cm = confusion_matrix(y_test, y_pred)
    iris, _ = load_data()
    fig_cm = px.imshow(cm, 
                       labels=dict(x="预测标签", y="真实标签"),
                       x=iris.target_names,
                       y=iris.target_names,
                       text_auto=True,
                       color_continuous_scale='Blues')
    st.plotly_chart(fig_cm)
    
    # 分类报告
    st.subheader("分类报告")
    report = classification_report(y_test, y_pred, target_names=iris.target_names, output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    st.dataframe(report_df)
    
    # 特征重要性
    st.subheader("特征重要性")
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=True)
    
    fig_importance = px.bar(importance_df, x='importance', y='feature', 
                            title="特征重要性", orientation='h')
    st.plotly_chart(fig_importance)

elif app_mode == "预测":
    st.header("鸢尾花品种预测")
    
    # 使用会话状态管理模型，避免重复加载
    if 'model' not in st.session_state:
        with st.spinner("正在加载模型..."):
            # 加载数据和模型
            iris, df = load_data()
            model, accuracy, _, _, _, feature_names = train_model()
            st.session_state.model = model
            st.session_state.accuracy = accuracy
            st.session_state.iris = iris
            st.session_state.df = df
            st.session_state.feature_names = feature_names
    else:
        model = st.session_state.model
        accuracy = st.session_state.accuracy
        iris = st.session_state.iris
        df = st.session_state.df
        feature_names = st.session_state.feature_names
    
    st.subheader("输入特征参数")
    
    # 创建输入控件
    col1, col2 = st.columns(2)
    
    with col1:
        sepal_length = st.slider("花萼长度 (cm)", 
                                 float(df[iris.feature_names[0]].min()),
                                 float(df[iris.feature_names[0]].max()),
                                 float(df[iris.feature_names[0]].mean()))
        
        sepal_width = st.slider("花萼宽度 (cm)", 
                                float(df[iris.feature_names[1]].min()),
                                float(df[iris.feature_names[1]].max()),
                                float(df[iris.feature_names[1]].mean()))
    
    with col2:
        petal_length = st.slider("花瓣长度 (cm)", 
                                 float(df[iris.feature_names[2]].min()),
                                 float(df[iris.feature_names[2]].max()),
                                 float(df[iris.feature_names[2]].mean()))
        
        petal_width = st.slider("花瓣宽度 (cm)", 
                                float(df[iris.feature_names[3]].min()),
                                float(df[iris.feature_names[3]].max()),
                                float(df[iris.feature_names[3]].mean()))
    
    # 预测按钮
    if st.button("🌸 预测鸢尾花品种"):
        # 构造输入数据，使用DataFrame确保特征名称一致
        input_data = pd.DataFrame([[sepal_length, sepal_width, petal_length, petal_width]], 
                                  columns=feature_names)
        
        # 进行预测
        prediction = model.predict(input_data)[0]
        prediction_proba = model.predict_proba(input_data)[0]
        
        # 显示预测结果
        st.subheader("预测结果")
        
        species_name = iris.target_names[prediction]
        species_dict = {'setosa': '山鸢尾', 'versicolor': '变色鸢尾', 'virginica': '维吉尼亚鸢尾'}
        chinese_name = species_dict[species_name]
        
        # 根据预测结果显示不同的颜色
        color_dict = {'setosa': '#ff6b6b', 'versicolor': '#4ecdc4', 'virginica': '#45b7d1'}
        
        st.markdown(f"""
        <div style="background-color: {color_dict[species_name]}; padding: 20px; border-radius: 10px; text-align: center;">
            <h2>预测品种: {chinese_name} ({species_name})</h2>
            <h3>置信度: {prediction_proba[prediction]:.2%}</h3>
        </div>
        """, unsafe_allow_html=True)
        
        # 显示各类别概率
        st.subheader("各类别预测概率")
        proba_df = pd.DataFrame({
            '品种': [species_dict[name] for name in iris.target_names],
            '概率': prediction_proba,
            '英文名': iris.target_names
        })
        proba_df = proba_df.sort_values('概率', ascending=False)
        
        fig_proba = px.bar(proba_df, x='概率', y='品种', color='品种',
                           text='概率', orientation='h',
                           color_discrete_map={
                               '山鸢尾': '#ff6b6b',
                               '变色鸢尾': '#4ecdc4', 
                               '维吉尼亚鸢尾': '#45b7d1'
                           })
        fig_proba.update_traces(texttemplate='%{text:.2%}', textposition='outside')
        fig_proba.update_layout(uniformtext_minsize=8, uniformtext_mode='hide')
        st.plotly_chart(fig_proba)
        
        # 雷达图显示特征
        st.subheader("特征雷达图")
        features = ['花萼长度', '花萼宽度', '花瓣长度', '花瓣宽度']
        values = [sepal_length, sepal_width, petal_length, petal_width]
        
        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(
            r=values,
            theta=features,
            fill='toself',
            name='输入特征'
        ))
        
        fig_radar.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 8]
                )),
            showlegend=False,
            title="输入特征雷达图"
        )
        st.plotly_chart(fig_radar)
        
        # 显示预测说明
        st.info(f"""
        **预测说明**:
        - 您输入的特征为：花萼长度 {sepal_length}cm, 花萼宽度 {sepal_width}cm, 
          花瓣长度 {petal_length}cm, 花瓣宽度 {petal_width}cm
        - 模型基于随机森林算法，训练准确率为 {accuracy:.2%}
        - 预测结果为 {chinese_name}，置信度为 {prediction_proba[prediction]:.2%}
        """)
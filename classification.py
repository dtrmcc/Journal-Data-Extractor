#!/usr/bin/env python3
"""
学术论文理论贡献分类器
用于区分"理论贡献"与"重复验证应用"类型的学术文章
支持主动学习和增量训练
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
import joblib
import re
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['PingFang SC', 'Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

class AcademicPaperClassifier:
    def __init__(self):
        self.models = {}
        self.vectorizer = None
        self.best_model = None
        self.feature_names = None
        self.classification_results = {}
        
    def load_data(self, excel_file, label_column='paper_type'):
        """
        加载带标注的数据
        paper_type列: 0=重复验证应用, 1=理论贡献
        """
        print("📊 加载标注数据...")
        
        try:
            self.data = pd.read_excel(excel_file)
            print(f"✅ 成功加载 {len(self.data)} 篇文章")
            
            if label_column in self.data.columns:
                # 检查标注分布
                label_counts = self.data[label_column].value_counts()
                print(f"📈 标注分布:")
                print(f"  - 重复验证应用 (0): {label_counts.get(0, 0)} 篇")
                print(f"  - 理论贡献 (1): {label_counts.get(1, 0)} 篇")
                
                # 检查类别平衡
                balance_ratio = min(label_counts) / max(label_counts)
                if balance_ratio < 0.3:
                    print(f"⚠️ 类别不平衡 (比例: {balance_ratio:.2f})，建议增加少数类样本")
                
                return True
            else:
                print(f"❌ 未找到标注列 '{label_column}'")
                print(f"可用列: {list(self.data.columns)}")
                return False
                
        except Exception as e:
            print(f"❌ 加载数据失败: {e}")
            return False
    
    def preprocess_text(self, text):
        """文本预处理"""
        if pd.isna(text):
            return ""
        
        text = str(text).lower()
        # 保留更多有意义的词汇，特别是学术术语
        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'\d+', '', text)  # 移除数字
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def create_features(self, title_col='Title', abstract_col='Abstracts', keywords_col='Keywords'):
        """创建分类特征"""
        print("🔤 创建文本特征...")
        
        # 合并文本字段
        combined_texts = []
        for idx, row in self.data.iterrows():
            # 标题权重更高（重复3次）
            title = self.preprocess_text(row.get(title_col, ''))
            abstract = self.preprocess_text(row.get(abstract_col, ''))
            keywords = self.preprocess_text(row.get(keywords_col, ''))
            
            # 理论贡献的标志词汇会在标题中更突出
            combined = f"{title} {title} {title} {abstract} {keywords}"
            combined_texts.append(combined)
        
        self.texts = combined_texts
        
        # 创建TF-IDF特征
        self.vectorizer = TfidfVectorizer(
            max_features=5000,  # 增加特征数量
            ngram_range=(1, 3),  # 包含三元组，捕捉更复杂的模式
            min_df=2,
            max_df=0.9,
            stop_words='english',
            # 自定义停用词，移除常见学术词汇
            # 保留可能区分理论vs应用的关键词
        )
        
        self.X = self.vectorizer.fit_transform(combined_texts)
        self.feature_names = self.vectorizer.get_feature_names_out()
        
        print(f"✅ 特征矩阵形状: {self.X.shape}")
        return self.X
    
    def identify_discriminative_features(self, y, top_n=20):
        """识别最有区分度的特征"""
        print("🔍 分析区分性特征...")
        
        # 计算每个特征在两类中的平均TF-IDF值
        X_dense = self.X.toarray()
        
        theoretical_mask = (y == 1)
        empirical_mask = (y == 0)
        
        theoretical_features = X_dense[theoretical_mask].mean(axis=0)
        empirical_features = X_dense[empirical_mask].mean(axis=0)
        
        # 计算特征区分度
        feature_diff = theoretical_features - empirical_features
        
        # 获取最有区分度的特征
        top_theoretical_idx = np.argsort(feature_diff)[-top_n:][::-1]
        top_empirical_idx = np.argsort(feature_diff)[:top_n]
        
        print(f"\n📈 理论贡献类特征词 (前{top_n}名):")
        for idx in top_theoretical_idx:
            feature = self.feature_names[idx]
            score = feature_diff[idx]
            print(f"  {feature}: {score:.4f}")
        
        print(f"\n📊 重复验证应用类特征词 (前{top_n}名):")
        for idx in top_empirical_idx:
            feature = self.feature_names[idx]
            score = feature_diff[idx]
            print(f"  {feature}: {score:.4f}")
        
        return {
            'theoretical_features': [(self.feature_names[idx], feature_diff[idx]) for idx in top_theoretical_idx],
            'empirical_features': [(self.feature_names[idx], feature_diff[idx]) for idx in top_empirical_idx]
        }
    
    def train_models(self, label_column='paper_type', test_size=0.2):
        """训练多个分类模型"""
        print("🤖 训练分类模型...")
        
        y = self.data[label_column].values
        
        # 分析特征
        self.discriminative_features = self.identify_discriminative_features(y)
        
        # 划分训练测试集
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # 定义模型
        models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'SVM': SVC(random_state=42, probability=True),
            'Gradient Boosting': GradientBoostingClassifier(random_state=42),
            'Naive Bayes': MultinomialNB()
        }
        
        # 训练和评估模型
        results = {}
        
        for name, model in models.items():
            print(f"\n训练 {name}...")
            
            # 交叉验证
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='f1')
            
            # 训练完整模型
            model.fit(X_train, y_train)
            
            # 预测
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            # 评估
            accuracy = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            
            results[name] = {
                'model': model,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'test_accuracy': accuracy,
                'test_f1': f1,
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba,
                'y_test': y_test
            }
            
            print(f"  CV F1: {cv_scores.mean():.3f} (±{cv_scores.std():.3f})")
            print(f"  测试 Accuracy: {accuracy:.3f}")
            print(f"  测试 F1: {f1:.3f}")
        
        self.models = results
        
        # 选择最佳模型（基于F1分数）
        best_model_name = max(results.keys(), key=lambda x: results[x]['test_f1'])
        self.best_model = results[best_model_name]['model']
        self.best_model_name = best_model_name
        
        print(f"\n🏆 最佳模型: {best_model_name} (F1: {results[best_model_name]['test_f1']:.3f})")
        
        return results
    
    def hyperparameter_tuning(self):
        """超参数调优"""
        print("🔧 进行超参数调优...")
        
        y = self.data['paper_type'].values
        
        # 为最佳模型进行超参数调优
        if self.best_model_name == 'Random Forest':
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
            base_model = RandomForestClassifier(random_state=42)
            
        elif self.best_model_name == 'Logistic Regression':
            param_grid = {
                'C': [0.1, 1, 10, 100],
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear', 'saga']
            }
            base_model = LogisticRegression(random_state=42, max_iter=1000)
            
        elif self.best_model_name == 'SVM':
            param_grid = {
                'C': [0.1, 1, 10, 100],
                'kernel': ['linear', 'rbf'],
                'gamma': ['scale', 'auto']
            }
            base_model = SVC(random_state=42, probability=True)
        
        else:
            print(f"⚠️ {self.best_model_name} 暂不支持自动调优")
            return self.best_model
        
        # 网格搜索
        grid_search = GridSearchCV(
            base_model, param_grid, cv=5, scoring='f1', n_jobs=-1
        )
        
        grid_search.fit(self.X, y)
        
        print(f"✅ 最佳参数: {grid_search.best_params_}")
        print(f"✅ 最佳CV F1分数: {grid_search.best_score_:.3f}")
        
        self.best_model = grid_search.best_estimator_
        
        return self.best_model
    
    def visualize_results(self):
        """可视化结果"""
        print("📊 创建结果可视化...")
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('学术论文分类模型评估结果', fontsize=16, fontweight='bold')
        
        # 1. 模型性能比较
        ax1 = axes[0, 0]
        model_names = list(self.models.keys())
        f1_scores = [self.models[name]['test_f1'] for name in model_names]
        
        bars = ax1.bar(model_names, f1_scores, color='skyblue', alpha=0.8)
        ax1.set_title('模型F1分数比较', fontweight='bold')
        ax1.set_ylabel('F1分数')
        ax1.tick_params(axis='x', rotation=45)
        
        # 标注数值
        for bar, score in zip(bars, f1_scores):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f'{score:.3f}', ha='center', va='bottom')
        
        # 2. 最佳模型混淆矩阵
        ax2 = axes[0, 1]
        y_test = self.models[self.best_model_name]['y_test']
        y_pred = self.models[self.best_model_name]['y_pred']
        
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax2,
                   xticklabels=['重复验证', '理论贡献'],
                   yticklabels=['重复验证', '理论贡献'])
        ax2.set_title(f'{self.best_model_name}\n混淆矩阵', fontweight='bold')
        ax2.set_ylabel('真实标签')
        ax2.set_xlabel('预测标签')
        
        # 3. 特征重要性（如果可用）
        ax3 = axes[0, 2]
        if hasattr(self.best_model, 'feature_importances_'):
            feature_importance = self.best_model.feature_importances_
            top_indices = np.argsort(feature_importance)[-15:]
            top_features = [self.feature_names[i] for i in top_indices]
            top_importance = feature_importance[top_indices]
            
            ax3.barh(range(len(top_features)), top_importance, color='lightcoral')
            ax3.set_yticks(range(len(top_features)))
            ax3.set_yticklabels(top_features, fontsize=8)
            ax3.set_title('特征重要性 (前15名)', fontweight='bold')
            ax3.set_xlabel('重要性分数')
        
        elif hasattr(self.best_model, 'coef_'):
            coef = self.best_model.coef_[0]
            top_indices = np.argsort(np.abs(coef))[-15:]
            top_features = [self.feature_names[i] for i in top_indices]
            top_coef = coef[top_indices]
            
            colors = ['red' if c < 0 else 'blue' for c in top_coef]
            ax3.barh(range(len(top_features)), np.abs(top_coef), color=colors, alpha=0.7)
            ax3.set_yticks(range(len(top_features)))
            ax3.set_yticklabels(top_features, fontsize=8)
            ax3.set_title('特征权重 (前15名)', fontweight='bold')
            ax3.set_xlabel('|权重|')
        
        # 4. 理论贡献类特征词云
        ax4 = axes[1, 0]
        theoretical_words = [word for word, score in self.discriminative_features['theoretical_features'][:20]]
        ax4.text(0.5, 0.5, '\n'.join(theoretical_words[:10]), 
                ha='center', va='center', fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue"))
        ax4.set_title('理论贡献类特征词', fontweight='bold')
        ax4.axis('off')
        
        # 5. 重复验证类特征词云  
        ax5 = axes[1, 1]
        empirical_words = [word for word, score in self.discriminative_features['empirical_features'][:20]]
        ax5.text(0.5, 0.5, '\n'.join(empirical_words[:10]),
                ha='center', va='center', fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen"))
        ax5.set_title('重复验证应用类特征词', fontweight='bold')
        ax5.axis('off')
        
        # 6. 预测概率分布
        ax6 = axes[1, 2]
        y_pred_proba = self.models[self.best_model_name]['y_pred_proba']
        
        # 分别绘制两类的概率分布
        empirical_proba = y_pred_proba[y_test == 0]
        theoretical_proba = y_pred_proba[y_test == 1]
        
        ax6.hist(empirical_proba, bins=20, alpha=0.7, label='重复验证应用', color='orange')
        ax6.hist(theoretical_proba, bins=20, alpha=0.7, label='理论贡献', color='green')
        ax6.set_title('预测概率分布', fontweight='bold')
        ax6.set_xlabel('理论贡献概率')
        ax6.set_ylabel('文章数量')
        ax6.legend()
        ax6.axvline(x=0.5, color='red', linestyle='--', alpha=0.7, label='决策边界')
        
        plt.tight_layout()
        plt.savefig('academic_classification_results.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_model(self, model_path='academic_classifier.joblib'):
        """保存训练好的模型"""
        print(f"💾 保存模型到 {model_path}...")
        
        model_data = {
            'model': self.best_model,
            'vectorizer': self.vectorizer,
            'model_name': self.best_model_name,
            'feature_names': self.feature_names,
            'discriminative_features': self.discriminative_features
        }
        
        joblib.dump(model_data, model_path)
        print("✅ 模型保存完成")
    
    def load_model(self, model_path='academic_classifier.joblib'):
        """加载训练好的模型"""
        print(f"📁 加载模型从 {model_path}...")
        
        model_data = joblib.load(model_path)
        self.best_model = model_data['model']
        self.vectorizer = model_data['vectorizer']
        self.best_model_name = model_data['model_name']
        self.feature_names = model_data['feature_names']
        self.discriminative_features = model_data['discriminative_features']
        
        print("✅ 模型加载完成")
    
    def predict_papers(self, papers_df, title_col='Title', abstract_col='Abstracts', keywords_col='Keywords'):
        """对新文章进行分类预测"""
        print(f"🔮 对 {len(papers_df)} 篇文章进行分类预测...")
        
        # 预处理文本
        combined_texts = []
        for idx, row in papers_df.iterrows():
            title = self.preprocess_text(row.get(title_col, ''))
            abstract = self.preprocess_text(row.get(abstract_col, ''))
            keywords = self.preprocess_text(row.get(keywords_col, ''))
            
            combined = f"{title} {title} {title} {abstract} {keywords}"
            combined_texts.append(combined)
        
        # 特征提取
        X_new = self.vectorizer.transform(combined_texts)
        
        # 预测
        predictions = self.best_model.predict(X_new)
        probabilities = self.best_model.predict_proba(X_new)
        
        # 添加结果到DataFrame
        results_df = papers_df.copy()
        results_df['predicted_type'] = predictions
        results_df['theoretical_probability'] = probabilities[:, 1]
        results_df['confidence'] = np.max(probabilities, axis=1)
        
        # 添加分类标签
        results_df['type_label'] = results_df['predicted_type'].map({
            0: '重复验证应用',
            1: '理论贡献'
        })
        
        # 统计结果
        type_counts = results_df['predicted_type'].value_counts()
        print(f"📊 预测结果:")
        print(f"  - 理论贡献: {type_counts.get(1, 0)} 篇 ({type_counts.get(1, 0)/len(results_df)*100:.1f}%)")
        print(f"  - 重复验证应用: {type_counts.get(0, 0)} 篇 ({type_counts.get(0, 0)/len(results_df)*100:.1f}%)")
        
        return results_df
    
    def generate_active_learning_samples(self, unlabeled_df, n_samples=50):
        """生成主动学习样本（选择最不确定的样本）"""
        print(f"🎯 选择 {n_samples} 个最需要标注的样本...")
        
        predictions_df = self.predict_papers(unlabeled_df)
        
        # 计算不确定性（距离决策边界的距离）
        uncertainty = np.abs(predictions_df['theoretical_probability'] - 0.5)
        
        # 选择最不确定的样本
        most_uncertain_idx = uncertainty.nsmallest(n_samples).index
        active_samples = unlabeled_df.loc[most_uncertain_idx].copy()
        
        # 添加不确定性分数
        active_samples['uncertainty_score'] = uncertainty.loc[most_uncertain_idx]
        active_samples['predicted_probability'] = predictions_df.loc[most_uncertain_idx, 'theoretical_probability']
        
        print(f"✅ 已选择最不确定的 {len(active_samples)} 个样本")
        
        return active_samples

# 使用示例和工作流程
def main():
    """主工作流程"""
    
    classifier = AcademicPaperClassifier()
    
    # 第一阶段：训练分类器
    print("="*60)
    print("第一阶段：模型训练")
    print("="*60)
    
    # 假设你已经有了标注数据
    # labeled_file = "labeled_papers.xlsx"  # 包含paper_type列的文件
    # 
    # if classifier.load_data(labeled_file):
    #     classifier.create_features()
    #     classifier.train_models()
    #     classifier.hyperparameter_tuning()
    #     classifier.visualize_results()
    #     classifier.save_model()
    
    print("\n" + "="*60)
    print("第二阶段：预测新文章")
    print("="*60)
    
    # 预测新文章
    # unlabeled_file = "Linguistics Journal Scoping Review.xlsx"
    # unlabeled_df = pd.read_excel(unlabeled_file)
    # 
    # classifier.load_model()  # 加载训练好的模型
    # results = classifier.predict_papers(unlabeled_df)
    # results.to_excel("classified_papers.xlsx", index=False)
    
    print("\n" + "="*60)
    print("第三阶段：主动学习")
    print("="*60)
    
    # 主动学习
    # active_samples = classifier.generate_active_learning_samples(unlabeled_df, n_samples=100)
    # active_samples.to_excel("active_learning_samples.xlsx", index=False)
    
    print("\n🎯 完整工作流程:")
    print("1. 手动标注200-400篇文章作为训练数据")
    print("2. 训练和评估分类模型")
    print("3. 对未标注文章进行预测")
    print("4. 使用主动学习选择最需要标注的样本")
    print("5. 人工标注选定样本，重新训练模型")
    print("6. 重复步骤4-5直到达到满意的准确率")

if __name__ == "__main__":
    main()

# 标注指南生成器
def create_annotation_guidelines():
    """生成人工标注指南"""
    guidelines = """
# 学术论文分类标注指南

## 分类标准

### 理论贡献 (标记为1)
包含以下特征的文章：
- **新理论框架**: 提出新的理论模型或概念框架
- **理论创新**: 对现有理论进行重要修正或扩展
- **概念发展**: 引入新的概念或重新定义现有概念
- **元分析**: 系统性综述并提出新的理论洞察

**关键词指标**: 
theory, theoretical, framework, model, conceptual, propose, develop, 
construct, paradigm, meta-analysis, synthesis

**标题特征**:
- "A Theory of..."
- "Towards a Framework for..."
- "Conceptualizing..."
- "Rethinking..."

### 重复验证应用 (标记为0)
包含以下特征的文章：
- **实证验证**: 验证已有理论在新情境中的适用性
- **应用研究**: 将现有方法应用到新的教学情境
- **比较研究**: 比较不同方法的教学效果
- **案例研究**: 描述特定情境下的教学实践

**关键词指标**:
empirical, experimental, case study, comparative, application, 
implementation, effectiveness, intervention, classroom

**标题特征**:
- "The Effect of..."
- "A Comparative Study of..."
- "Implementing... in..."
- "Case Study of..."

## 标注流程
1. 仔细阅读标题和摘要
2. 识别关键词和研究目的
3. 判断主要贡献类型
4. 记录判断理由
5. 标记0或1

## 边界情况处理
- 理论与应用并重：看主要贡献，理论创新优先
- 新应用情境但有理论洞察：判断洞察的原创性
- 不确定时：标记为需要讨论
"""
    
    with open('annotation_guidelines.md', 'w', encoding='utf-8') as f:
        f.write(guidelines)
    
    print("📋 标注指南已生成: annotation_guidelines.md")

if __name__ == "__main__":
    # 生成标注指南
    create_annotation_guidelines()
    main()
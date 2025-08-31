import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import OneHotEncoder
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
import linear_regression

class RegionLinearFit(linear_regression.LinearFit):
    """包含地区信息的线性回归模型"""
    
    def __init__(self, add_bias=True):
        super().__init__(add_bias)
        self.onehot_encoder = None
        self.region_feature_names = []
        self.original_feature_names = []
        
    def encode_regions(self, regions):
        """对地区进行编码"""
        # 直接使用OneHotEncoder进行独热编码
        if self.onehot_encoder is None:
            self.onehot_encoder = OneHotEncoder(sparse_output=False, drop='first')
            region_features = self.onehot_encoder.fit_transform(regions.reshape(-1, 1))
            # 生成地区特征名称
            region_names = self.onehot_encoder.categories_[0][1:]  # 去掉第一个类别（作为基准）
            self.region_feature_names = [f'region_{name}' for name in region_names]
        else:
            region_features = self.onehot_encoder.transform(regions.reshape(-1, 1))
        
        return region_features
    
    def prepare_features(self, X_numeric, regions):
        """准备包含地区信息的特征矩阵"""
        # 编码地区信息
        region_features = self.encode_regions(regions)
        
        # 合并数值特征和地区特征
        X_combined = np.column_stack([X_numeric, region_features])
        
        return X_combined
    
    def train_with_regions(self, X_numeric, regions, Y):
        """训练包含地区信息的模型"""
        # 准备特征
        X_combined = self.prepare_features(X_numeric, regions)
        
        # 调用父类的训练方法
        return super().train(X_combined, Y)
    
    def predict_with_regions(self, X_numeric, regions):
        """使用包含地区信息的模型进行预测"""
        # 准备特征
        X_combined = self.prepare_features(X_numeric, regions)
        
        # 调用父类的预测方法
        return super().predict(X_combined)
    
    def get_feature_names(self, original_features):
        """获取所有特征名称（包括地区特征）"""
        return original_features + self.region_feature_names
    
    def analyze_region_effects(self, original_features):
        """分析地区效应"""
        if self.Parameters is None:
            print("模型尚未训练")
            return
        
        # 获取原始特征权重
        n_original = len(original_features)
        original_weights = self.Parameters[1:n_original+1] if self.add_bias else self.Parameters[:n_original]
        
        # 获取地区特征权重
        region_weights = self.Parameters[n_original+1:] if self.add_bias else self.Parameters[n_original:]
        
        print("\n=== 地区效应分析 ===")
        print(f"{'地区':<15} {'权重':<10} {'效应':<20}")
        print("-" * 45)
        
        # 基准地区（被drop掉的第一个地区）
        baseline_region = self.onehot_encoder.categories_[0][0]
        print(f"{baseline_region:<15} {'0.0000':<10} {'基准地区':<20}")
        
        # 其他地区的效应，按权重排序
        region_effects = []
        for i, region_name in enumerate(self.onehot_encoder.categories_[0][1:]):
            weight = region_weights[i]
            region_effects.append((region_name, weight))
        
        # 按权重数值大小排序（从大到小）
        region_effects.sort(key=lambda x: x[1], reverse=True)
        
        # 显示排序后的地区效应
        for region_name, weight in region_effects:
            effect = "正效应" if weight > 0 else "负效应"
            print(f"{region_name:<15} {weight:<10.4f} {effect:<20}")

csv_data = r'基于回归分析的大学综合得分预测\cwurData.csv'
data_df = pd.read_csv(csv_data, sep=',')
data_df = data_df.dropna()
print(f"数据量: {len(data_df)}")

print(f"\n=== 地区分布 ===")
region_counts = data_df['region'].value_counts()
print(region_counts)
print(f"总共有 {len(region_counts)} 个不同地区")


feature_cols = ['quality_of_faculty', 'publications', 'citations', 'alumni_employment', 
                'influence', 'quality_of_education', 'broad_impact', 'patents']
X_numeric = data_df[feature_cols].values
regions = data_df['region'].values
Y = data_df['score'].values


from sklearn.model_selection import StratifiedShuffleSplit

stratified_split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=41)

for train_idx, test_idx in stratified_split.split(X_numeric, regions):
    X_train_numeric = X_numeric[train_idx]
    X_test_numeric = X_numeric[test_idx]
    regions_train = regions[train_idx]
    regions_test = regions[test_idx]
    y_train = Y[train_idx]
    y_test = Y[test_idx]

print(f"\n训练集大小: {X_train_numeric.shape[0]}")
print(f"测试集大小: {X_test_numeric.shape[0]}")




print("\n=== 包含地区信息的线性回归 ===")
region_model = RegionLinearFit(add_bias=True)
region_model.train_with_regions(X_train_numeric, regions_train, y_train)
region_predictions = region_model.predict_with_regions(X_test_numeric, regions_test)

region_r2 = r2_score(y_test, region_predictions)
region_mse = mean_squared_error(y_test, region_predictions)
region_rmse = np.sqrt(region_mse)





print(f"{'R²':<10} {'MSE':<10} {'RMSE':<10}")
print("-" * 30)
print(f"{region_r2:<10.4f} {region_mse:<10.4f} {region_rmse:<10.4f}")


def view():
    """可视化函数"""
    plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
    plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
    
    # 创建子图
    fig = plt.figure(figsize=(20, 15))
    
    # 1. 预测值 vs 真实值散点图
    plt.subplot(2, 3, 1)
    plt.scatter(y_test, region_predictions, alpha=0.6, color='blue')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('真实值')
    plt.ylabel('预测值')
    plt.title('预测值 vs 真实值')
    plt.grid(True, alpha=0.3)
    
    # 2. 残差图
    plt.subplot(2, 3, 2)
    residuals = y_test - region_predictions
    plt.scatter(region_predictions, residuals, alpha=0.6, color='green')
    plt.axhline(y=0, color='r', linestyle='--')
    plt.xlabel('预测值')
    plt.ylabel('残差')
    plt.title('残差图')
    plt.grid(True, alpha=0.3)
    
    # 3. 特征权重条形图
    plt.subplot(2, 3, 3)
    numeric_weights = [(feature, weight) for feature, weight in region_weights if not feature.startswith('region_')]
    features, weights = zip(*numeric_weights)
    colors = ['red' if w < 0 else 'blue' for w in weights]
    plt.barh(features, weights, color=colors, alpha=0.7)
    plt.xlabel('权重值')
    plt.title('数值特征权重')
    plt.grid(True, alpha=0.3)
    
    # 4. 地区效应条形图
    plt.subplot(2, 3, 4)
    region_effects = [(feature.replace('region_', ''), weight) for feature, weight in region_weights if feature.startswith('region_')]
    regions, effects = zip(*region_effects)
    colors = ['red' if e < 0 else 'blue' for e in effects]
    plt.barh(regions, effects, color=colors, alpha=0.7)
    plt.xlabel('效应值')
    plt.title('地区效应')
    plt.grid(True, alpha=0.3)
    
    # 5. 地区分布饼图
    plt.subplot(2, 3, 5)
    region_counts = data_df['region'].value_counts()
    plt.pie(region_counts.values, labels=region_counts.index, autopct='%1.1f%%', startangle=90)
    plt.title('地区分布')
    
    # 6. 预测误差分布直方图
    plt.subplot(2, 3, 6)
    plt.hist(residuals, bins=30, alpha=0.7, color='orange', edgecolor='black')
    plt.xlabel('残差')
    plt.ylabel('频数')
    plt.title('残差分布')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    

    
print(f"R²: {region_r2:.4f}")
print(f"MSE: {region_mse:.4f}")
print(f"RMSE: {region_rmse:.4f}")   
# 模型权重
region_model.analyze_region_effects(feature_cols)
all_feature_names = region_model.get_feature_names(feature_cols)
region_weights = list(zip(all_feature_names, region_model.Parameters[1:]))
region_weights.sort(key=lambda x: abs(x[1]), reverse=True)

print("数值特征权重:")
for feature, weight in region_weights:
    if not feature.startswith('region_'):
        print(f"  {feature}: {weight:.4f}")



# ==================== 可视化 ====================
print("\n" + "="*60)
print("可视化分析")
print("="*60)

# 调用可视化函数
view()
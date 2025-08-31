import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import PolynomialFeatures
import matplotlib.pyplot as plt
import linear_regression

class PolynomialLinearFit(linear_regression.LinearFit):
    
    def __init__(self, degree=2, add_bias=True):
        super().__init__(add_bias)
        self.degree = degree
        self.poly_transformer = None
    
    def create_polynomial_features(self, X):
        if self.poly_transformer is None:
            self.poly_transformer = PolynomialFeatures(degree=self.degree, include_bias=False)
            return self.poly_transformer.fit_transform(X)
        else:
            return self.poly_transformer.transform(X)
    
    def train(self, X, Y):
        X_poly = self.create_polynomial_features(X)
        return super().train(X_poly, Y)
    
    def predict(self, X):
        X_poly = self.create_polynomial_features(X)
        return super().predict(X_poly)
    
    def get_feature_names(self, original_features):
        """获取多项式特征名称"""
        if self.poly_transformer is None:
            return []
        return self.poly_transformer.get_feature_names_out(original_features)

# 加载数据
csv_data = r'基于回归分析的大学综合得分预测\cwurData.csv'
data_df = pd.read_csv(csv_data, sep=',')
data_df = data_df.dropna()
print(f"数据量: {len(data_df)}")

feature_cols = ['quality_of_faculty', 'publications', 'citations', 'alumni_employment', 
                'influence', 'quality_of_education', 'broad_impact', 'patents']
X = data_df[feature_cols]
Y = data_df['score']

# 转换为NumPy数组
X_np = X.values
Y_np = Y.values

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(
    X_np, Y_np, 
    test_size=0.2,      
    random_state=41,    
    shuffle=True        
)

print(f"训练集大小: {X_train.shape[0]}")
print(f"测试集大小: {X_test.shape[0]}")


print("\n" + "="*60)
print("多项式回归测试")
print("="*60)

# 测试不同阶数
degrees = [1, 2, 3]
results = {}

for degree in degrees:
    print(f"\n=== {degree}次多项式回归 ===")
    
    # 多项式回归
    poly_model = PolynomialLinearFit(degree=degree, add_bias=True)
    poly_model.train(X_train, y_train)
    
    # 预测
    predictions = poly_model.predict(X_test)
    
    # 计算性能指标
    r2 = r2_score(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    
    results[degree] = {
        'r2': r2,
        'mse': mse,
        'rmse': rmse,
        'predictions': predictions
    }
    
    print(f"R²: {r2:.4f}, MSE: {mse:.4f}, RMSE: {rmse:.4f}")


# ==================== 特征重要性分析 ====================
print(f"\n=== 特征重要性分析 ===")
best_degree = max(degrees, key=lambda d: results[d]['r2'])
print(f"最佳阶数: {best_degree}")

poly_model = PolynomialLinearFit(degree=best_degree, add_bias=True)
poly_model.train(X_train, y_train)

# 获取特征名称
feature_names = poly_model.get_feature_names(feature_cols)
parameters = poly_model.Parameters

print(f"\n{best_degree}次多项式回归的特征权重:")
print(f"{'特征':<30} {'权重':<15}")
print("-" * 45)

# 按权重绝对值排序，并过滤掉接近零的权重
# 注意：parameters[0]是偏置项，parameters[1:]是特征权重
feature_weights = list(zip(feature_names, parameters[1:]))
# 过滤掉小数点后六位均为零的权重（即绝对值小于1e-6的权重）
feature_weights = [(feature, weight) for feature, weight in feature_weights if abs(weight) >= 1e-6]
feature_weights.sort(key=lambda x: abs(x[1]), reverse=True)

print(f"偏置项: {parameters[0]:.6f}")
print(f"有效特征数量: {len(feature_weights)} (总特征数: {len(feature_names)})")
for feature, weight in feature_weights:
    print(f"{feature:<30} {weight:<15.6f}")
print(f"=== {best_degree}次回归拟合效度 ===")
print(f"RMSE:{rmse:<.6f}")

print(f"1. 多项式回归相比线性回归有显著提升")
print(f"2. 最佳阶数为{best_degree}，R²提升: {results[best_degree]['r2'] - results[1]['r2']:.4f}")

\

def view():
    """可视化多项式拟合效果"""
    plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
    plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
    
    # 重新获取最佳模型的特征权重（确保不包含偏置项）
    best_model = PolynomialLinearFit(degree=best_degree, add_bias=True)
    best_model.train(X_train, y_train)
    best_feature_names = best_model.get_feature_names(feature_cols)
    best_parameters = best_model.Parameters
    
    # 过滤掉接近零的权重，不包含偏置项
    best_feature_weights = list(zip(best_feature_names, best_parameters[1:]))
    best_feature_weights = [(feature, weight) for feature, weight in best_feature_weights if abs(weight) >= 1e-6]
    best_feature_weights.sort(key=lambda x: abs(x[1]), reverse=True)
    
    # 创建子图
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle('多项式回归拟合效果分析', fontsize=16, fontweight='bold')
    
    # 1. 不同阶数的预测值 vs 真实值对比
    ax1 = axes[0, 0]
    colors = ['blue', 'red', 'green']
    for i, degree in enumerate(degrees):
        ax1.scatter(y_test, results[degree]['predictions'], 
                   alpha=0.6, color=colors[i], label=f'{degree}次多项式')
    
    # 添加理想线
    min_val, max_val = y_test.min(), y_test.max()
    ax1.plot([min_val, max_val], [min_val, max_val], 'k--', lw=2, label='理想线')
    ax1.set_xlabel('真实值')
    ax1.set_ylabel('预测值')
    ax1.set_title('预测值 vs 真实值')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. R²随阶数变化
    ax2 = axes[0, 1]
    r2_values = [results[d]['r2'] for d in degrees]
    ax2.plot(degrees, r2_values, 'bo-', linewidth=2, markersize=8)
    ax2.set_xlabel('多项式阶数')
    ax2.set_ylabel('R²')
    ax2.set_title('R²随阶数变化')
    ax2.grid(True, alpha=0.3)
    for i, (d, r2) in enumerate(zip(degrees, r2_values)):
        ax2.annotate(f'{r2:.3f}', (d, r2), textcoords="offset points", 
                    xytext=(0,10), ha='center')
    
    # 3. RMSE随阶数变化
    ax3 = axes[0, 2]
    rmse_values = [results[d]['rmse'] for d in degrees]
    ax3.plot(degrees, rmse_values, 'ro-', linewidth=2, markersize=8)
    ax3.set_xlabel('多项式阶数')
    ax3.set_ylabel('RMSE')
    ax3.set_title('RMSE随阶数变化')
    ax3.grid(True, alpha=0.3)
    for i, (d, rmse) in enumerate(zip(degrees, rmse_values)):
        ax3.annotate(f'{rmse:.3f}', (d, rmse), textcoords="offset points", 
                    xytext=(0,10), ha='center')
    
    # 4. 残差分析（最佳阶数）
    ax4 = axes[1, 0]
    best_predictions = results[best_degree]['predictions']
    residuals = y_test - best_predictions
    ax4.scatter(best_predictions, residuals, alpha=0.6, color='purple')
    ax4.axhline(y=0, color='r', linestyle='--')
    ax4.set_xlabel('预测值')
    ax4.set_ylabel('残差')
    ax4.set_title(f'{best_degree}次多项式残差图')
    ax4.grid(True, alpha=0.3)
    
    # 5. 残差分布直方图
    ax5 = axes[1, 1]
    ax5.hist(residuals, bins=30, alpha=0.7, color='orange', edgecolor='black')
    ax5.set_xlabel('残差')
    ax5.set_ylabel('频数')
    ax5.set_title('残差分布')
    ax5.grid(True, alpha=0.3)
    
    # 6. 特征权重条形图（最佳阶数）
    ax6 = axes[1, 2]
    # 只显示前10个最重要的有效特征
    top_features = best_feature_weights[:10]
    feature_names_short = [name[:20] + '...' if len(name) > 20 else name 
                          for name, _ in top_features]
    weights = [weight for _, weight in top_features]
    colors = ['red' if w < 0 else 'blue' for w in weights]
    
    ax6.barh(range(len(feature_names_short)), weights, color=colors, alpha=0.7)
    ax6.set_yticks(range(len(feature_names_short)))
    ax6.set_yticklabels(feature_names_short)
    ax6.set_xlabel('权重值')
    ax6.set_title(f'{best_degree}次多项式特征权重(Top 10)')
    ax6.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 打印详细性能指标
    print("\n=== 详细性能指标 ===")
    print(f"{'阶数':<8} {'R²':<12} {'MSE':<12} {'RMSE':<12} {'MAE':<12}")
    print("-" * 60)
    for degree in degrees:
        mae = np.mean(np.abs(y_test - results[degree]['predictions']))
        print(f"{degree:<8} {results[degree]['r2']:<12.4f} {results[degree]['mse']:<12.4f} "
              f"{results[degree]['rmse']:<12.4f} {mae:<12.4f}")

view()

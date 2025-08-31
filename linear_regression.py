import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
from scipy.stats import pearsonr



class LinearFit(object): 
    
    def __init__(self, add_bias=True):
        self.add_bias = add_bias
        self.__Parameters = None
    
    def add_bias_term(self, X):
        """添加偏置项（常数项）"""
        if self.add_bias:
            return np.column_stack([np.ones(X.shape[0]), X])
        return X
    
    def train(self, X, Y):
        # 添加偏置项
        X_with_bias = self.add_bias_term(X)
        
        # 计算 X^T * X
        XtX = np.matmul(X_with_bias.T, X_with_bias)
        
        # 计算 X^T * Y
        XtY = np.matmul(X_with_bias.T, Y)
        
        # 计算参数: β = (X^T * X)^(-1) * X^T * Y
        try:
            self.__Parameters = np.matmul(np.linalg.inv(XtX), XtY)
        except np.linalg.LinAlgError:
            # 如果矩阵不可逆，使用伪逆
            print("警告: 矩阵不可逆，使用伪逆")
            self.__Parameters = np.matmul(np.linalg.pinv(XtX), XtY)
        
        return self.__Parameters

    @property
    def Parameters(self):
        return self.__Parameters

    def predict(self, X):
        if self.__Parameters is None:
            raise ValueError("模型尚未训练，请先调用train方法")
        
        X_with_bias = self.add_bias_term(X)
        
    
        Y_hat = np.matmul(X_with_bias, self.__Parameters)
        return Y_hat
    
    def effect(self, X, Y):
        """
        计算决定系数 (R²)
        """
        Y_hat = self.predict(X)
        
        # 计算残差平方和 (SS_res)
        SS_res = np.sum((Y - Y_hat) ** 2)
        
        # 计算总平方和 (SS_tot)
        SS_tot = np.sum((Y - np.mean(Y)) ** 2)
        
        # 计算决定系数
        R_squared = 1 - (SS_res / SS_tot)
        
        return R_squared
    
    def correlation(self, X, Y):
        """
        计算相关系数
        """
        
        mean_x = np.mean(X)
        mean_y = np.mean(Y)
        
        
        s_x = np.std(X, ddof=1)  
        s_y = np.std(Y, ddof=1)
        
        
        n = len(X)
        
        
        correlation =  np.sum((X - mean_x) * (Y - mean_y)) / (n * s_x * s_y)
        
        return correlation
    
    def feature_correlations(self, X, Y):
        """
        计算每个特征与目标变量的相关系数
        """
        correlations = {}
        for i, feature_name in enumerate(feature_cols):
            if X.ndim > 1:
                feature_values = X[:, i]
            else:
                feature_values = X
            corr = self.correlation(feature_values, Y)
            correlations[feature_name] = corr
        
        return correlations
    
    def evaluate_model(self, X, Y):
        """
        综合评估模型性能
        """
        Y_hat = self.predict(X)
        
        # 计算各种指标
        R_squared = self.effect(X, Y)
        
        # 计算均方误差 (MSE)
        MSE = np.mean((Y - Y_hat) ** 2)
        
        # 计算均方根误差 (RMSE)
        RMSE = np.sqrt(MSE)
        
        return {
            'R_squared': R_squared,
            'MSE': MSE,
            'RMSE': RMSE,

        }

csv_data = r'基于回归分析的大学综合得分预测\cwurData.csv'
data_df=pd.read_csv(csv_data,sep=',')
data_df = data_df.dropna()
print(f"datas:{len(data_df)}")

feature_cols = ['quality_of_faculty', 'publications', 'citations', 'alumni_employment', 
                'influence', 'quality_of_education', 'broad_impact', 'patents']
X = data_df[feature_cols]
Y = data_df['score']

view=X.head(5)
print (view)


# 将DataFrame转换为NumPy数组
X_np = X.values
Y_np = Y.values

X_train, X_test, y_train, y_test = train_test_split(
    X_np, Y_np, 
    test_size=0.2,      
    random_state=41,    
    shuffle=True        
)


print("\n=== 测试线性回归模型 ===")

model = LinearFit(add_bias=True)

print("训练模型...")
parameters = model.train(X_train, y_train)
print(f"训练完成！参数数量: {len(parameters)}")


# 修复特征权重排序
if model.add_bias:
    print(f"偏置项 (截距): {parameters[0]:.4f}")
    print("特征权重:")
    # 按权重绝对值排序（只对特征权重排序，不包括截距）
    feature_weights = list(zip(feature_cols, parameters[1:]))  # 使用parameters[1:]
    feature_weights.sort(key=lambda x: abs(x[1]), reverse=True)
    for feature, weight in feature_weights:
        print(f"  {feature}: {weight:.4f}")
else:
    print("特征权重:")
    for col, weight in zip(feature_cols, parameters):
        print(f"  {col}: {weight:.4f}")


print(f"\n=== 决定系数 (R²) ===")
train_r2 = model.effect(X_train, y_train)
test_r2 = model.effect(X_test, y_test)
print(f"训练集 R²: {train_r2:.4f}")
print(f"测试集 R²: {test_r2:.4f}")

# 
print(f"\n=== 特征与目标变量的相关系数 ===")
feature_corrs = model.feature_correlations(X_train, y_train)
for feature, corr in feature_corrs.items():
    print(f"{feature}: {corr:.4f}")

# 测试综合评估方法
print(f"\n=== 模型综合评估 ===")
train_metrics = model.evaluate_model(X_train, y_train)
test_metrics = model.evaluate_model(X_test, y_test)

print("训练集性能:")
for metric, value in train_metrics.items():
    print(f"  {metric}: {value:.4f}")

print("\n测试集性能:")
for metric, value in test_metrics.items():
    print(f"  {metric}: {value:.4f}")


print(f"我们的模型 R²: {test_r2:.4f}")

# ==================== 与sklearn线性回归对比 ====================
print("\n" + "="*60)
print("与sklearn线性回归模型对比")
print("="*60)

# 创建sklearn线性回归模型
sklearn_model = LinearRegression(fit_intercept=True)

print("\n训练sklearn模型...")
sklearn_model.fit(X_train, y_train)

# 预测
our_predictions = model.predict(X_test)
sklearn_predictions = sklearn_model.predict(X_test)

# 计算性能指标
our_r2 = r2_score(y_test, our_predictions)
sklearn_r2 = r2_score(y_test, sklearn_predictions)

our_mse = mean_squared_error(y_test, our_predictions)
sklearn_mse = mean_squared_error(y_test, sklearn_predictions)

our_rmse = np.sqrt(our_mse)
sklearn_rmse = np.sqrt(sklearn_mse)

print(f"\n=== 性能对比 ===")
print(f"{'指标':<15} {'我们的模型':<15} {'sklearn模型':<15} {'差异':<15}")
print("-" * 60)
print(f"{'R²':<15} {our_r2:<15.4f} {sklearn_r2:<15.4f} {abs(our_r2-sklearn_r2):<15.4f}")
print(f"{'MSE':<15} {our_mse:<15.4f} {sklearn_mse:<15.4f} {abs(our_mse-sklearn_mse):<15.4f}")
print(f"{'RMSE':<15} {our_rmse:<15.4f} {sklearn_rmse:<15.4f} {abs(our_rmse-sklearn_rmse):<15.4f}")

# 参数对比
print(f"\n=== 参数对比 ===")
print(f"{'特征':<20} {'我们的模型':<15} {'sklearn模型':<15} {'差异':<15}")
print("-" * 65)

# 获取sklearn模型的参数
sklearn_intercept = sklearn_model.intercept_
sklearn_coef = sklearn_model.coef_

# 我们的模型参数
our_intercept = parameters[0] if model.add_bias else 0
our_coef = parameters[1:] if model.add_bias else parameters

print(f"{'截距':<20} {our_intercept:<15.4f} {sklearn_intercept:<15.4f} {abs(our_intercept-sklearn_intercept):<15.4f}")

for i, feature in enumerate(feature_cols):
    our_weight = our_coef[i]
    sklearn_weight = sklearn_coef[i]
    diff = abs(our_weight - sklearn_weight)
    print(f"{feature:<20} {our_weight:<15.4f} {sklearn_weight:<15.4f} {diff:<15.4f}")


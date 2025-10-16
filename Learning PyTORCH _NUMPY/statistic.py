import torch
import numpy as np

# 设置随机种子以便结果可重现
torch.manual_seed(42)

print("=== PyTorch 统计学函数示例 ===\n")

# 创建测试数据
data = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0],
                     [2.0, 3.0, 4.0, 5.0, 6.0],
                     [5.0, 1.0, 3.0, 7.0, 2.0]], dtype=torch.float32)

print("原始数据:")
print(data)
print(f"数据形状: {data.shape}\n")

## 1. 基本统计量
print("--- 基本统计量 ---")

# 均值
mean_all = torch.mean(data)           # 所有元素的均值
mean_dim0 = torch.mean(data, dim=0)   # 沿第0维（行）求均值
mean_dim1 = torch.mean(data, dim=1)   # 沿第1维（列）求均值

print(f"全局均值: {mean_all:.4f}")
print(f"沿dim=0均值（每列均值）: {mean_dim1}")
print(f"沿dim=1均值（每行均值）: {mean_dim0}")

# 中位数
median_all = torch.median(data)           # 所有元素的中位数
median_dim0 = torch.median(data, dim=0)   # 沿第0维求中位数
print(f"\n全局中位数: {median_all.values:.4f}")
print(f"沿dim=0中位数: {median_dim0.values}")

# 众数 (返回值和出现次数)
mode_result = torch.mode(data.flatten())  # 需要先将数据展平
print(f"众数: {mode_result.values.item()} (出现{mode_result.indices.item()}次)")

## 2. 离散程度度量
print("\n--- 离散程度度量 ---")

# 方差和标准差
var_all = torch.var(data)                    # 总体方差
std_all = torch.std(data)                    # 总体标准差
var_dim0 = torch.var(data, dim=0)            # 沿第0维的方差
std_dim1 = torch.std(data, dim=1)            # 沿第1维的标准差

print(f"全局方差: {var_all:.4f}")
print(f"全局标准差: {std_all:.4f}")
print(f"沿dim=0方差: {var_dim0}")
print(f"沿dim=1标准差: {std_dim1}")

# 无偏估计 (样本方差)
var_unbiased = torch.var(data, unbiased=True)  # 无偏方差 (除以n-1)
print(f"无偏方差: {var_unbiased:.4f}")

## 3. 极值与范围
print("\n--- 极值与范围 ---")

# 最大值和最小值
max_all = torch.max(data)                    # 全局最大值
min_all = torch.min(data)                    # 全局最小值
max_dim0 = torch.max(data, dim=0)           # 沿第0维的最大值
min_dim1 = torch.min(data, dim=1)           # 沿第1维的最小值

print(f"全局最大值: {max_all:.4f}")
print(f"全局最小值: {min_all:.4f}")
print(f"沿dim=0最大值: {max_dim0.values}")
print(f"沿dim=1最小值: {min_dim1.values}")

# 极值索引
max_idx = torch.argmax(data)                # 全局最大值索引
min_idx = torch.argmin(data)                # 全局最小值索引
print(f"全局最大值索引(展平后): {max_idx.item()}")
print(f"全局最小值索引(展平后): {min_idx.item()}")

## 4. 分位数与百分位数
print("\n--- 分位数与百分位数 ---")

# 分位数
quantiles = torch.quantile(data, torch.tensor([0.25, 0.5, 0.75]))  # 25%, 50%, 75%分位数
print(f"25%, 50%, 75%分位数: {quantiles}")

# 中位数 (与50%分位数相同)
median_quantile = torch.quantile(data, 0.5)
print(f"中位数(通过分位数): {median_quantile:.4f}")

## 5. 求和与计数
print("\n--- 求和与计数 ---")

# 求和
sum_all = torch.sum(data)                   # 所有元素求和
sum_dim0 = torch.sum(data, dim=0)          # 沿第0维求和
sum_dim1 = torch.sum(data, dim=1)          # 沿第1维求和

print(f"全局求和: {sum_all:.4f}")
print(f"沿dim=0求和: {sum_dim0}")
print(f"沿dim=1求和: {sum_dim1}")

# 非零元素计数
nonzero_count = torch.count_nonzero(data)   # 非零元素个数
print(f"非零元素个数: {nonzero_count}")

## 6. 累积统计量
print("\n--- 累积统计量 ---")

# 累积和
cumsum_result = torch.cumsum(data.flatten(), dim=0)  # 累积和
print(f"累积和: {cumsum_result}")

# 累积乘积
cumprod_result = torch.cumprod(data.flatten(), dim=0)  # 累积乘积
print(f"累积乘积: {cumprod_result}")

## 7. 高级统计函数
print("\n--- 高级统计函数 ---")

# 直方图
hist = torch.histc(data, bins=5, min=1, max=7)  # 计算直方图
print(f"直方图(5个区间, 范围1-7): {hist}")

# 唯一值
unique_values = torch.unique(data)          # 唯一值
print(f"唯一值: {unique_values}")

# 排序
sorted_values, indices = torch.sort(data.flatten())  # 排序
print(f"排序后的值: {sorted_values}")
print(f"排序后的索引: {indices}")

## 8. 协方差与相关性
print("\n--- 协方差与相关性 ---")

# 创建相关性数据
x = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
y = torch.tensor([2.0, 4.0, 6.0, 8.0, 10.0])  # y = 2x (完全正相关)

# 协方差矩阵
cov_matrix = torch.cov(torch.stack([x, y]))
print(f"协方差矩阵:\n{cov_matrix}")

# 相关性矩阵 (需要更多数据点)
data_for_corr = torch.randn(5, 10)  # 5个变量，10个观测值
corr_matrix = torch.corrcoef(data_for_corr)
print(f"相关性矩阵形状: {corr_matrix.shape}")

## 9. 分布函数
print("\n--- 分布函数 ---")

# 正态分布相关
normal_tensor = torch.randn(1000)  # 标准正态分布采样

# 正态分布CDF (需要scipy.stats.norm)
from scipy.stats import norm
cdf_value = norm.cdf(0)  # 标准正态分布在0处的CDF
print(f"标准正态分布在0处的CDF: {cdf_value:.4f}")

## 10. 实用统计示例
print("\n=== 实用统计示例 ===")

# 示例1: 数据标准化 (Z-score标准化)
def standardize_data(tensor):
    mean = torch.mean(tensor)
    std = torch.std(tensor)
    return (tensor - mean) / std

standardized_data = standardize_data(data)
print("标准化后的数据:")
print(standardized_data)
print(f"标准化后数据的均值: {torch.mean(standardized_data):.6f}")
print(f"标准化后数据的标准差: {torch.std(standardized_data):.6f}")

# 示例2: 异常值检测 (基于Z-score)
def detect_outliers(tensor, threshold=2.0):
    z_scores = standardize_data(tensor)
    outlier_mask = torch.abs(z_scores) > threshold
    return outlier_mask

outliers = detect_outliers(data)
print(f"\n异常值检测结果(Z-score > 2):")
print(f"异常值位置: {torch.nonzero(outliers)}")
print(f"异常值: {data[outliers]}")

# 示例3: 数据分布统计摘要
def data_summary(tensor, name="数据"):
    print(f"\n{name}统计摘要:")
    print(f"  形状: {tensor.shape}")
    print(f"  均值: {torch.mean(tensor):.4f}")
    print(f"  标准差: {torch.std(tensor):.4f}")
    print(f"  最小值: {torch.min(tensor):.4f}")
    print(f"  25%分位数: {torch.quantile(tensor, 0.25):.4f}")
    print(f"  中位数: {torch.median(tensor):.4f}")
    print(f"  75%分位数: {torch.quantile(tensor, 0.75):.4f}")
    print(f"  最大值: {torch.max(tensor):.4f}")

data_summary(data.flatten(), "原始数据")

print("\n=== PyTorch统计学函数总结完成 ===")
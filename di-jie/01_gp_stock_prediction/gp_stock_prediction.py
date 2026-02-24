#!/usr/bin/env python3
"""
高斯过程股价预测 - 完整可运行示例

⚠️ 重要声明：
- 使用模拟数据，非真实股票数据
- 仅供学习算法思路，不构成任何投资建议
- 股市有风险，投资需谨慎

依赖安装：
pip install numpy matplotlib scikit-learn
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体（根据系统可用字体）
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'Noto Sans CJK CN', 'Droid Sans Fallback', 'WenQuanYi Micro Hei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 验证字体是否可用
import matplotlib.font_manager as fm
def get_chinese_font():
    """获取可用的中文字体"""
    chinese_fonts = ['Noto Sans CJK SC', 'Noto Sans CJK CN', 'Droid Sans Fallback',
                     'WenQuanYi Micro Hei', 'AR PL UKai CN', 'AR PL UMing CN']
    available_fonts = [f.name for f in fm.fontManager.ttflist]

    for font in chinese_fonts:
        if font in available_fonts:
            return font
    return None

chinese_font = get_chinese_font()
if chinese_font:
    plt.rcParams['font.sans-serif'] = [chinese_font] + plt.rcParams['font.sans-serif']
    print(f"使用中文字体: {chinese_font}")
else:
    print("警告: 未找到中文字体，图表中文可能显示为方框")


def generate_simulated_stock_data(n_days=200, seed=42):
    """
    生成模拟股价数据

    参数：
        n_days: 天数
        seed: 随机种子

    返回：
        dates: 日期序列（0, 1, 2, ...）
        prices: 模拟股价
    """
    np.random.seed(seed)

    # 生成时间序列
    dates = np.arange(n_days).reshape(-1, 1)

    # 股价组成：基础价格 + 趋势 + 周期性波动 + 随机噪声
    base_price = 100  # 基础价格

    # 线性趋势（缓慢上涨）
    trend = 0.15 * np.arange(n_days)

    # 长周期波动（类似经济周期）
    long_cycle = 15 * np.sin(2 * np.pi * np.arange(n_days) / 60)

    # 短周期波动（类似市场情绪）
    short_cycle = 8 * np.sin(2 * np.pi * np.arange(n_days) / 20)

    # 随机噪声
    noise = np.random.normal(0, 3, n_days)

    # 合成股价
    prices = base_price + trend + long_cycle + short_cycle + noise

    # 确保价格为正
    prices = np.maximum(prices, 10)

    return dates.flatten(), prices


def train_gp_model(X_train, y_train):
    """
    训练高斯过程模型

    参数：
        X_train: 训练数据的时间点
        y_train: 训练数据的股价

    返回：
        训练好的GP模型
    """
    # 定义核函数组合
    # RBF核：捕捉平滑变化
    # ConstantKernel：控制整体方差
    # WhiteKernel：处理噪声
    kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(10.0, (1e-1, 1e2)) + WhiteKernel(1.0, (1e-5, 1e1))

    # 创建高斯过程回归模型
    gp = GaussianProcessRegressor(
        kernel=kernel,
        n_restarts_optimizer=10,  # 优化器重启次数
        normalize_y=True,         # 标准化目标值
        random_state=42
    )

    # 训练模型
    gp.fit(X_train.reshape(-1, 1), y_train)

    print(f"模型训练完成！")
    print(f"优化后的核函数: {gp.kernel_}")
    print(f"对数边际似然: {gp.log_marginal_likelihood_value_:.2f}")

    return gp


def predict_with_uncertainty(gp_model, X_pred):
    """
    使用GP模型进行预测，包含不确定性

    参数：
        gp_model: 训练好的GP模型
        X_pred: 预测的时间点

    返回：
        y_pred: 预测均值
        y_std: 预测标准差（不确定性）
    """
    y_pred, y_std = gp_model.predict(X_pred.reshape(-1, 1), return_std=True)
    return y_pred, y_std


def plot_results(dates, prices, split_idx, y_pred, y_std, save_path=None):
    """
    绘制预测结果

    参数：
        dates: 所有日期
        prices: 真实股价
        split_idx: 训练/测试分割点
        y_pred: 预测值
        y_std: 预测标准差
        save_path: 保存路径（可选）
    """
    plt.figure(figsize=(14, 8))

    # 训练数据
    train_dates = dates[:split_idx]
    train_prices = prices[:split_idx]

    # 测试数据
    test_dates = dates[split_idx:]
    test_prices = prices[split_idx:]

    # 绘制训练数据
    plt.plot(train_dates, train_prices, 'b-', linewidth=2, label='训练数据（历史）', alpha=0.8)

    # 绘制测试数据（真实值）
    plt.plot(test_dates, test_prices, 'g-', linewidth=2, label='测试数据（真实未来）', alpha=0.8)

    # 绘制预测值
    plt.plot(dates, y_pred, 'r--', linewidth=2, label='GP预测值', alpha=0.8)

    # 绘制95%置信区间（±1.96个标准差）
    plt.fill_between(
        dates.flatten(),
        y_pred - 1.96 * y_std,
        y_pred + 1.96 * y_std,
        color='orange',
        alpha=0.3,
        label='95%置信区间'
    )

    # 绘制分割线
    plt.axvline(x=split_idx, color='red', linestyle=':', linewidth=2, label='训练/测试分割线')

    # 添加标注
    plt.xlabel('时间（天）', fontsize=12)
    plt.ylabel('股价（模拟）', fontsize=12)
    plt.title('高斯过程股价预测 - 模拟数据演示\n（非真实股票，仅供学习）', fontsize=14, fontweight='bold')

    # 添加警告文字
    plt.figtext(0.5, 0.02, '⚠️ 使用模拟数据，不构成投资建议！股市有风险，投资需谨慎！',
                ha='center', fontsize=11, color='red', fontweight='bold')

    plt.legend(loc='upper left', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout(rect=[0, 0.05, 1, 1])

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"图表已保存到: {save_path}")

    plt.show()


def calculate_metrics(y_true, y_pred):
    """
    计算预测指标

    参数：
        y_true: 真实值
        y_pred: 预测值

    返回：
        指标字典
    """
    # 均方误差
    mse = np.mean((y_true - y_pred) ** 2)

    # 均方根误差
    rmse = np.sqrt(mse)

    # 平均绝对误差
    mae = np.mean(np.abs(y_true - y_pred))

    # 平均绝对百分比误差
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100

    # R² 分数
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (ss_res / ss_tot)

    return {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'MAPE': mape,
        'R2': r2
    }


def main():
    """主函数"""
    print("=" * 60)
    print("高斯过程股价预测 - 模拟数据演示")
    print("=" * 60)
    print("\n⚠️ 重要声明：")
    print("  - 本程序使用模拟数据，非真实股票")
    print("  - 仅供学习算法思路，不构成投资建议")
    print("  - 股市有风险，投资需谨慎")
    print("=" * 60)

    # 1. 生成模拟数据
    print("\n[1] 生成模拟股价数据...")
    dates, prices = generate_simulated_stock_data(n_days=200, seed=42)
    print(f"  生成天数: {len(dates)}")
    print(f"  价格范围: {prices.min():.2f} - {prices.max():.2f}")

    # 2. 分割训练集和测试集（80%训练，20%测试）
    split_ratio = 0.8
    split_idx = int(len(dates) * split_ratio)

    X_train = dates[:split_idx]
    y_train = prices[:split_idx]

    X_test = dates[split_idx:]
    y_test = prices[split_idx:]

    print(f"\n[2] 数据分割...")
    print(f"  训练集: {len(X_train)} 天 (前{split_ratio*100:.0f}%)")
    print(f"  测试集: {len(X_test)} 天 (后{(1-split_ratio)*100:.0f}%)")

    # 3. 训练高斯过程模型
    print("\n[3] 训练高斯过程模型...")
    gp_model = train_gp_model(X_train, y_train)

    # 4. 对所有数据进行预测
    print("\n[4] 进行预测...")
    y_pred, y_std = predict_with_uncertainty(gp_model, dates)

    # 5. 计算测试集上的指标
    print("\n[5] 预测性能指标（测试集）:")
    test_pred = y_pred[split_idx:]
    metrics = calculate_metrics(y_test, test_pred)
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")

    # 6. 绘制结果
    print("\n[6] 绘制预测结果...")
    plot_results(dates, prices, split_idx, y_pred, y_std,
                 save_path='gp_prediction_result.png')

    # 7. 输出结论
    print("\n" + "=" * 60)
    print("结论：")
    print("=" * 60)
    print("1. 高斯过程能够捕捉数据的基本趋势")
    print("2. 置信区间随预测时间增加而变宽（不确定性增加）")
    print("3. 这只是简单模拟数据，真实股市远比这复杂！")
    print("\n再次提醒：不构成任何投资建议！")
    print("=" * 60)

    return gp_model, dates, prices, y_pred, y_std


if __name__ == "__main__":
    gp_model, dates, prices, y_pred, y_std = main()

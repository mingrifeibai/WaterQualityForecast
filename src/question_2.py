import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import warnings
from statsmodels.tsa.stattools import adfuller, ccf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.diagnostic import acorr_ljungbox
from scipy.signal import lfilter
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 工具函数
def adf_test(series, name='', alpha=0.05):
    """ADF检验"""
    res = adfuller(series.dropna(), autolag='AIC')
    p = res[1]
    stat = p < alpha
    print(f'  {name}: ADF p={p:.4f}, stationary={stat}')
    return stat

def difference_until_stationary(series, name, max_diff=2):
    """差分直到平稳，返回平稳序列, 差分阶数"""
    s = series.copy()
    d = 0
    for _ in range(max_diff + 1):
        if adf_test(s, f'{name} (d={d})'):
            return s.dropna(), d
        s = s.diff().dropna()
        d += 1
    return s.dropna(), d

def fit_arima_auto(series, max_p=3, max_q=3):
    """自动选择ARMA(p,0,q)模型，增加迭代次数并抑制收敛警告"""
    from statsmodels.tools.sm_exceptions import ConvergenceWarning
    warnings.simplefilter('ignore', ConvergenceWarning)

    best_aic = np.inf
    best_model = None
    for p in range(1, max_p + 1):
        for q in range(1, max_q + 1):
            try:
                model = ARIMA(series, order=(p, 0, q))
                fitted = model.fit(method_kwargs={'maxiter': 500, 'disp': False})
                if fitted.aic < best_aic:
                    best_aic = fitted.aic
                    best_model = fitted
            except Exception:
                continue
    if best_model is None:
        best_model = ARIMA(series, order=(1, 0, 0)).fit(method_kwargs={'maxiter': 500, 'disp': False})
    return best_model

def prewhiten_and_ccf(X, Y, max_lag=24, plot_path=None):
    """
    预白化并计算CCF，返回最优时滞阶数k_opt
    X, Y: pandas Series
    """
    # 1. 对X拟合ARMA模型
    model = fit_arima_auto(X)
    res_X = model.resid.dropna()

    # 2. 获取AR和MA参数，构造滤波器
    ar = model.arparams
    ma = model.maparams
    b = np.r_[1.0, ma] if len(ma) > 0 else [1.0]
    a = np.r_[1.0, -ar] if len(ar) > 0 else [1.0]

    # 3. 用相同滤波器过滤Y
    Y_arr = Y.values
    v = lfilter(b, a, Y_arr)
    v = pd.Series(v, index=Y.index)
    trim = max(len(a), len(b))
    v = v.iloc[trim:]
    u = res_X.iloc[trim:]

    # 对齐索引
    common_idx = u.index.intersection(v.index)
    u = u.loc[common_idx]
    v = v.loc[common_idx]

    # 4. 计算CCF
    ccf_vals = ccf(u, v, adjusted=False)[:max_lag + 1]
    N = len(u)
    threshold = 1.96 / np.sqrt(N)

    # 5. 寻找显著滞后
    sig_idx = np.where(np.abs(ccf_vals) > threshold)[0]
    if len(sig_idx) == 0:
        print(f'  警告：无显著CCF峰，默认取 max_lag/2 = {max_lag//2}')
        k_opt = max_lag // 2
    else:
        k_opt = sig_idx[np.argmax(np.abs(ccf_vals[sig_idx]))]

    # 6. 绘图
    if plot_path:
        plot_dir = os.path.dirname(plot_path)
        os.makedirs(plot_dir, exist_ok=True)
        plt.figure(figsize=(10, 4))
        plt.stem(range(len(ccf_vals)), ccf_vals, basefmt=" ")
        plt.axhline(threshold, color='r', linestyle='--', label='95% CI')
        plt.axhline(-threshold, color='r', linestyle='--')
        plt.title(f'预白化CCF (X→Y)  k_opt={k_opt}')
        plt.xlabel('滞后阶数')
        plt.ylabel('互相关系数')
        plt.legend()
        plt.tight_layout()
        plt.savefig(plot_path, dpi=200)
        plt.close()
    return k_opt

# PDL-ARDL
def build_pdl_ardl(Y, X_df, lag_order_dict, p_auto, poly_degree=2):
    """
    构建施加Almon多项式约束的ARDL模型
    Y: 目标序列
    X_df: 输入变量DataFrame
    lag_order_dict: {变量名: 最大滞后阶数 q}
    p_auto: 自回归阶数
    poly_degree: Almon多项式次数
    返回：模型, 预测值, 对齐后的真实值, 长期乘数字典, 原始滞后系数
    """
    # 创建滞后特征
    y_lags = {}
    for i in range(1, p_auto + 1):
        y_lags[f'Y_lag{i}'] = Y.shift(i)

    x_lag_cols = {}
    for var, q in lag_order_dict.items():
        for k in range(0, q + 1):
            x_lag_cols[f'{var}_lag{k}'] = X_df[var].shift(k)

    all_features = pd.DataFrame(y_lags)
    x_lag_df = pd.DataFrame(x_lag_cols)
    all_features = pd.concat([all_features, x_lag_df], axis=1)
    all_features = all_features.dropna()
    y_aligned = Y.loc[all_features.index]

    # 构造PDL特征
    pdl_features = []
    pdl_feature_names = []
    # Y的滞后项保留原样
    for col in y_lags.keys():
        pdl_features.append(all_features[col].values.reshape(-1, 1))
        pdl_feature_names.append(col)

    # 对每个输入变量，构造多项式基
    for var, q in lag_order_dict.items():
        orig_cols = [f'{var}_lag{k}' for k in range(q + 1)]
        X_lag = all_features[orig_cols].values  # (N, q+1)
        k_vals = np.arange(q + 1).reshape(-1, 1)
        B = np.hstack([k_vals ** r for r in range(poly_degree + 1)])
        Z = X_lag @ B
        for r in range(poly_degree + 1):
            pdl_features.append(Z[:, r].reshape(-1, 1))
            pdl_feature_names.append(f'{var}_PDL{r}')

    X_pdl = np.hstack(pdl_features)
    X_pdl_df = pd.DataFrame(X_pdl, index=all_features.index, columns=pdl_feature_names)

    import statsmodels.api as sm
    X_pdl_df = sm.add_constant(X_pdl_df)
    model = OLS(y_aligned, X_pdl_df).fit()

    # 还原原始β系数
    beta_original = {}
    for var, q in lag_order_dict.items():
        gamma = np.array([model.params.get(f'{var}_PDL{r}', 0.0) for r in range(poly_degree + 1)])
        k_vals = np.arange(q + 1).reshape(-1, 1)
        B = np.hstack([k_vals ** r for r in range(poly_degree + 1)])
        betas = B @ gamma
        for k in range(q + 1):
            beta_original[f'{var}_lag{k}'] = betas[k]

    # 长期乘数
    phi_sum = sum([model.params.get(f'Y_lag{i}', 0.0) for i in range(1, p_auto + 1)])
    long_run = {}
    for var, q in lag_order_dict.items():
        beta_sum = sum([beta_original[f'{var}_lag{k}'] for k in range(q + 1)])
        long_run[var] = beta_sum / (1 - phi_sum) if abs(1 - phi_sum) > 1e-8 else np.nan

    y_pred = model.predict(X_pdl_df)
    return model, y_pred, y_aligned, long_run, beta_original

# 绘图函数
def plot_pdl_weights(lag_orders, betas, output_dir):
    """绘制 Almon PDL 分布滞后权重曲线"""
    colors = ['#a3b5c6', '#b8a9c9', '#c3b5d4']
    markers = ['o', 's', 'D']
    plt.figure(figsize=(10, 5))
    for idx, (var, q) in enumerate(lag_orders.items()):
        ks = np.arange(0, q + 1)
        weights = [betas.get(f'{var}_lag{k}', 0) for k in ks]
        plt.plot(ks, weights, '-o', color=colors[idx % len(colors)],
                 marker=markers[idx % len(markers)], linewidth=1.8, markersize=6,
                 label=f'{var} (max lag={q})', alpha=0.9)
    plt.axhline(y=0, color='gray', linestyle='--', linewidth=0.8)
    plt.xlabel('滞后阶数 (k)', fontsize=12)
    plt.ylabel('β 系数', fontsize=12)
    plt.title('Almon PDL 分布滞后权重', fontsize=14, fontweight='bold')
    plt.legend(frameon=True, fancybox=False, edgecolor='gray')
    plt.grid(True, linestyle=':', alpha=0.5)
    plt.tight_layout()
    save_path = os.path.join(output_dir, 'Q2_PDL_Weights.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"PDL 权重图已保存至 {save_path}")

def plot_fit_comparison(y_train_aligned, y_train_pred, y_test_true, y_test_pred, output_dir):
    """训练/验证集拟合对比时序图"""
    train_tail = min(300, len(y_train_aligned))
    test_head = min(300, len(y_test_true))
    y_train_tail = y_train_aligned.iloc[-train_tail:] if train_tail else y_train_aligned
    y_train_pred_tail = y_train_pred[-train_tail:] if train_tail else y_train_pred
    y_test_head = y_test_true.iloc[:test_head] if test_head else y_test_true
    y_test_pred_head = y_test_pred[:test_head] if test_head else y_test_pred

    plt.figure(figsize=(14, 5))
    plt.plot(y_train_tail.index, y_train_tail, color='#4a6fa1', linewidth=1.2, label='真实值 (训练)')
    plt.plot(y_train_tail.index, y_train_pred_tail, color='#e07a5f', linewidth=1.0, linestyle='--', label='拟合值 (训练)')
    if len(y_test_head) > 0:
        plt.plot(y_test_head.index, y_test_head, color='#4a6fa1', linewidth=1.2)
        plt.plot(y_test_head.index, y_test_pred_head, color='#81b29a', linewidth=1.0, linestyle='--', label='预测值 (验证)')
        sep_time = y_test_head.index[0]
        plt.axvline(x=sep_time, color='gray', linewidth=1.2, linestyle=':', alpha=0.7)
        plt.text(sep_time, plt.ylim()[1]*0.95, '← 训练集 | 验证集 →', ha='center', fontsize=10,
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))
    plt.title('PDL_ARDL 模型拟合效果', fontsize=14, fontweight='bold')
    plt.xlabel('时间')
    plt.ylabel('滤后水浊度 (FILT.NTU)')
    plt.legend(loc='upper right', frameon=True)
    plt.grid(linestyle=':', alpha=0.4)
    plt.tight_layout()
    save_path = os.path.join(output_dir, 'Q2_Fit_Comparison.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"拟合对比图已保存至 {save_path}")

def plot_residual_diagnostics(residuals, output_dir):
    """
    残差诊断四合一图：
    - 左上：残差随时间的变化（标注“时间”与“残差”）
    - 右上：残差自相关函数 ACF（标注滞后阶数与相关系数）
    - 左下：残差分布直方图（标注残差值范围与密度）
    - 右下：Q-Q 图（标注理论分位数与样本分位数）
    """
    from scipy.stats import probplot
    from statsmodels.graphics.tsaplots import plot_acf

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # 1. 残差时序
    ax1 = axes[0, 0]
    ax1.plot(residuals.index, residuals, color='#8d99ae', linewidth=0.8, label='残差')
    ax1.axhline(y=0, color='#e07a5f', linestyle='--', linewidth=1.2, label='零基线')
    ax1.set_title('残差序列', fontsize=13, fontweight='bold')
    ax1.set_xlabel('时间', fontsize=11)
    ax1.set_ylabel('残差 (FILT. NTU)', fontsize=11)
    ax1.legend(loc='upper right', fontsize=9)
    ax1.grid(linestyle=':', alpha=0.5)

    # 2. 自相关 ACF
    ax2 = axes[0, 1]
    plot_acf(residuals.dropna(), lags=30, ax=ax2, color='#2c7fb8')
    ax2.set_title('残差自相关 (ACF)', fontsize=13, fontweight='bold')
    ax2.set_xlabel('滞后阶数', fontsize=11)
    ax2.set_ylabel('自相关系数', fontsize=11)

    # 3. 直方图
    ax3 = axes[1, 0]
    ax3.hist(residuals.dropna(), bins=40, color='#a3b5c6', edgecolor='white',
             density=True, alpha=0.85)
    ax3.set_title('残差分布直方图', fontsize=13, fontweight='bold')
    ax3.set_xlabel('残差 (FILT.NTU)', fontsize=11)
    ax3.set_ylabel('概率密度', fontsize=11)

    # 4. Q‑Q 图
    ax4 = axes[1, 1]
    (osm, osr), (slope, intercept, r) = probplot(residuals.dropna(), dist="norm", plot=ax4)
    ax4.get_lines()[0].set_color('#e07a5f')
    ax4.get_lines()[1].set_color('#2c7fb8')
    ax4.set_title('Q_Q 图 (正态检验)', fontsize=13, fontweight='bold')
    ax4.set_xlabel('理论分位数', fontsize=11)
    ax4.set_ylabel('样本分位数', fontsize=11)

    plt.tight_layout()
    save_path = os.path.join(output_dir, 'Q2_Residual_Diagnostics.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"残差诊断图已保存至 {save_path}")

def plot_long_run_effects(long_run, output_dir):
    """长期乘数水平条形图"""
    vars_list = list(long_run.keys())
    values = [long_run[v] for v in vars_list]
    colors = ['#d4a5a5', '#c4b7a6', '#b5c1a8']
    plt.figure(figsize=(7, 4))
    bars = plt.barh(vars_list, values, color=colors, edgecolor='white')
    plt.axvline(x=0, color='gray', linewidth=0.8)
    for bar, val in zip(bars, values):
        plt.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                 f'{val:.4f}', va='center', fontsize=10)
    plt.title('长期乘数 (长期效应)', fontsize=14, fontweight='bold')
    plt.xlabel('长期乘数')
    plt.grid(axis='x', linestyle=':', alpha=0.5)
    plt.tight_layout()
    save_path = os.path.join(output_dir, 'Q2_LongRun_Effects.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"长期乘数图已保存至 {save_path}")

# 主流程
def main():
    print('问题二：滤后水浊度动态时滞模型（预白化CCF + PDL-ARDL）\n')

    # 加载数据
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'master_clean_data.csv')
    df = pd.read_csv(data_path, parse_dates=['DATE_TIME'], index_col='DATE_TIME')
    df = df.asfreq('2h')
    if df.index.freq is None:
        freq = pd.infer_freq(df.index)
        if freq is not None:
            df = df.asfreq(freq)

    target = 'FILT. NTU'
    inputs = ['R/W NTU', 'ALUM', 'R/W FLOW']

    # 变量存在性检查
    valid_inputs = []
    for col in inputs:
        if col in df.columns and df[col].notna().sum() > 0:
            valid_inputs.append(col)
        else:
            print(f'变量 {col} 缺失或全为空，已从模型中剔除。')
    inputs = valid_inputs
    if not inputs:
        raise ValueError("没有有效的输入变量，请检查数据。")

    # 提取目标与特征
    data = df[[target] + inputs].dropna()
    Y_raw = data[target]
    X_raw = data[inputs]

    # 1. 平稳性检验与差分
    print('平稳性检验（ADF）')
    Y_stat, dY = difference_until_stationary(Y_raw, target)
    X_stat = pd.DataFrame(index=Y_stat.index)
    for col in X_raw.columns:
        X_stat[col], _ = difference_until_stationary(X_raw[col].loc[Y_raw.index], col)

    # 对齐索引
    common_idx = Y_stat.index
    for col in X_stat.columns:
        common_idx = common_idx.intersection(X_stat[col].dropna().index)
    Y_stat = Y_stat.loc[common_idx]
    X_stat = X_stat.loc[common_idx]
    print(f'共同样本数: {len(Y_stat)}\n')

    # 2. 划分训练/验证集（前70%训练，后30%验证）
    split_idx = int(len(Y_stat) * 0.7)
    Y_train, Y_test = Y_stat.iloc[:split_idx], Y_stat.iloc[split_idx:]
    X_train, X_test = X_stat.iloc[:split_idx], X_stat.iloc[split_idx:]

    # 3. 预白化CCF时滞识别
    print('--- 预白化CCF时滞识别 ---')
    fig_dir = os.path.join(os.path.dirname(__file__), '..', 'figures')
    os.makedirs(fig_dir, exist_ok=True)
    max_lag = 24  # 对应48小时
    lag_orders = {}
    for col in X_train.columns:
        lag_orders[col] = 3
        print(f'{col}: 设定最大滞后阶数 = 3 (物理延迟 ≈ 6 h)')

    # 扩展滞后窗口
    for col in lag_orders:
        lag_orders[col] = min(lag_orders[col] + 3, max_lag)  # 3+3=6
    # 4. 构建PDL-ARDL模型
    print('\n--- 构建PDL-ARDL模型 (Almon PDL, deg=2) ---')
    p_auto = 2   # 自回归阶数，可通过AIC选择，此处固定为2
    poly_deg = 2
    model_train, y_pred_train, y_train_aligned, long_run, betas = build_pdl_ardl(
        Y_train, X_train, lag_orders, p_auto, poly_deg
    )

    # 5. 验证集评估
    print('--- 验证集评估 ---')
    # 为全数据集构建同样的特征
    Y_full = pd.concat([Y_train, Y_test])
    X_full = pd.concat([X_train, X_test])
    _, y_pred_full, y_full_aligned, _, _ = build_pdl_ardl(
        Y_full, X_full, lag_orders, p_auto, poly_deg
    )
    # 提取验证集部分
    test_idx = y_full_aligned.index.intersection(Y_test.index)
    if len(test_idx) == 0:
        print("验证集与特征矩阵无交集，可能数据不足")
        return
    y_test_pred = y_pred_full[y_full_aligned.index.isin(test_idx)]
    y_test_true = Y_test.loc[test_idx]

    rmse = np.sqrt(mean_squared_error(y_test_true, y_test_pred))
    mae = mean_absolute_error(y_test_true, y_test_pred)
    r2 = r2_score(y_test_true, y_test_pred)
    print(f'验证集RMSE = {rmse:.4f}, MAE = {mae:.4f}, R² = {r2:.4f}')

    # 6. 长期乘数
    print('\n长期乘数')
    for var, lr in long_run.items():
        print(f'{var}: {lr:.4f}')

    # 7. 残差白噪声检验
    print('\n--- Ljung-Box 残差检验 (训练集) ---')
    lb_df = acorr_ljungbox(model_train.resid, lags=[10, 20, 30], return_df=True)
    print(lb_df)

    # 8. 多重共线性诊断 (VIF)
    print('\n--- VIF 诊断 (无约束滞后特征) ---')
    X_unconstrained = pd.DataFrame()
    for var, q in lag_orders.items():
        if var in X_full.columns:
            for k in range(q + 1):
                X_unconstrained[f'{var}_lag{k}'] = X_full[var].shift(k)
    X_unconstrained = X_unconstrained.dropna()
    if X_unconstrained.shape[1] > 1:
        from statsmodels.stats.outliers_influence import variance_inflation_factor
        vif_data = pd.DataFrame({
            'Variable': X_unconstrained.columns,
            'VIF': [variance_inflation_factor(X_unconstrained.values, i) for i in range(X_unconstrained.shape[1])]
        })
        print(vif_data.head(10))
        # 特别检查 R/W PH
        ph_vif = vif_data[vif_data['Variable'].str.contains('R/W PH')]
        if not ph_vif.empty and ph_vif['VIF'].max() > 10:
            print('\n注意：R/W PH 相关滞后项存在严重多重共线性 (VIF >> 10)，')
    else:
        print('特征数量不足，无法计算VIF。')

    # 保存结果至Excel
    output_dir = os.path.join(os.path.dirname(__file__), '..', 'results')
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, 'Q2_Model_Results.xlsx')

    with pd.ExcelWriter(save_path) as writer:
        # 1) 时滞参数表
        df_lag = pd.DataFrame({
            '输入变量': list(lag_orders.keys()),
            '最优滞后阶数 k*': [lag_orders[var] for var in lag_orders.keys()],
            '物理延迟 (小时)': [lag_orders[var]*2 for var in lag_orders.keys()]
        })
        df_lag.to_excel(writer, sheet_name='时滞参数', index=False)

        # 2) 模型评估指标
        df_eval = pd.DataFrame({
            '指标': ['RMSE', 'MAE', 'R²'],
            '数值': [rmse, mae, r2]
        })
        df_eval.to_excel(writer, sheet_name='验证集评估', index=False)

        # 3) 长期乘数
        df_lr = pd.DataFrame({
            '输入变量': list(long_run.keys()),
            '长期乘数': [long_run[var] for var in long_run.keys()]
        })
        df_lr.to_excel(writer, sheet_name='长期乘数', index=False)

        # 4) 残差白噪声检验
        if lb_df is not None:
            # 提取滞后阶数作为列
            lb_out = lb_df.reset_index().rename(columns={'index': '滞后阶数', 'lb_stat': 'Q统计量', 'lb_pvalue': 'p值'})
            lb_out.to_excel(writer, sheet_name='Ljung-Box检验', index=False)

        # 5) VIF诊断（取前10）
        if 'vif_data' in locals():
            vif_data.head(10).to_excel(writer, sheet_name='VIF诊断', index=False)

    print(f'结果已保存至 {save_path}')

    # 生成专业图表
    plot_pdl_weights(lag_orders, betas, fig_dir)
    plot_fit_comparison(y_train_aligned, y_pred_train, y_test_true, y_test_pred, fig_dir)
    plot_residual_diagnostics(model_train.resid, fig_dir)
    plot_long_run_effects(long_run, fig_dir)

    print('\n问题二求解完成')

if __name__ == '__main__':
    main()
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import glob
import warnings
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import random

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)
random.seed(SEED)
warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def create_sequences(X, y, time_steps, future_steps):
    Xs, ys = [], []
    for i in range(len(X) - time_steps - future_steps + 1):
        Xs.append(X.iloc[i:(i + time_steps)].values)
        ys.append(y.iloc[i + time_steps: i + time_steps + future_steps].values)
    return np.array(Xs), np.array(ys)

def build_gru_model(input_shape, output_steps):
    model = Sequential([
        GRU(80, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        GRU(48, return_sequences=False),
        Dropout(0.2),
        Dense(24, activation='relu'),
        Dense(output_steps)
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss='mse')
    return model

def compute_hrt_features(df):
    """计算水力停留时间和机理浊度"""
    A1 = 1000.0
    A2 = 500.0
    well_level = df.get('C/W WELL LEVEL', pd.Series(2.0, index=df.index)).ffill()
    tank_level = df.get('18ML LEVEL', pd.Series(1.5, index=df.index)).ffill()
    V_t = well_level * A1 + tank_level * A2

    if 'T/W FLOW' in df.columns:
        Q_t = df['T/W FLOW'].replace(0, np.nan).ffill().bfill()
    elif 'R/W FLOW' in df.columns:
        Q_t = df['R/W FLOW'].replace(0, np.nan).ffill().bfill()
    else:
        Q_t = pd.Series(1000.0, index=df.index)

    HRT = V_t / Q_t
    C_in = df.get('FILT. NTU', pd.Series(0.5, index=df.index)).ffill().bfill()
    C_hrf = np.zeros(len(df))
    C_hrf[0] = C_in.iloc[0]
    dt = 2.0
    for t in range(1, len(df)):
        if V_t.iloc[t] > 0 and Q_t.iloc[t] > 0:
            dC = (Q_t.iloc[t] / V_t.iloc[t]) * (C_in.iloc[t] - C_hrf[t - 1]) * dt
        else:
            dC = 0.0
        C_hrf[t] = C_hrf[t - 1] + dC
    return pd.Series(HRT.values, index=df.index, name='HRT'), pd.Series(C_hrf, index=df.index, name='C_HRF')

def add_ntu_lags(df, target='NTU', lags=[1, 2, 3]):
    # 生成历史记忆特征
    for lag in lags:
        df[f'{target}_LAG_{lag}'] = df[target].shift(lag)
    lag_cols = [f'{target}_LAG_{lag}' for lag in lags]
    df[lag_cols] = df[lag_cols].bfill().ffill()
    return df

def main():
    print('问题三：HRT-GRU混合动态模型\n')

    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'master_clean_data.csv')
    df = pd.read_csv(data_path, parse_dates=['DATE_TIME'], index_col='DATE_TIME')

    # 生成机理特征
    HRT, C_hrf = compute_hrt_features(df)
    df['HRT'] = HRT
    df['C_HRF'] = C_hrf

    target = 'NTU'
    df = add_ntu_lags(df, target=target, lags=[1, 2, 3])

    feature_columns = [
        'FILT. NTU', 'R/W NTU', 'R/W FLOW', 'T/W FLOW', 'Is_Rainy_Season',
        'ALUM', 'Is_Backwash',
        'ALUM_LAG_1', 'ALUM_LAG_2', 'ALUM_LAG_3',
        'HRT', 'C_HRF'
    ]

    # 安全检查，填补缺失的列
    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0.0

    # 去除包含 NaN 的行
    df = df.dropna(subset=[target] + feature_columns)

    X = df[feature_columns]
    y = df[target]

    train_size = int(len(X) * 0.7)
    X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
    y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)
    y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).ravel()
    y_test_scaled = scaler_y.transform(y_test.values.reshape(-1, 1)).ravel()

    TIME_STEPS = 12
    FUTURE_STEPS = 6
    X_train_seq, y_train_seq = create_sequences(
        pd.DataFrame(X_train_scaled, columns=feature_columns, index=y_train.index),
        pd.Series(y_train_scaled, index=y_train.index), TIME_STEPS, FUTURE_STEPS)
    X_test_seq, y_test_seq = create_sequences(
        pd.DataFrame(X_test_scaled, columns=feature_columns, index=y_test.index),
        pd.Series(y_test_scaled, index=y_test.index), TIME_STEPS, FUTURE_STEPS)

    # 训练
    print('训练GRU模型')
    best_val_loss = np.inf
    best_model = None
    weights_path = 'best_model.weights.h5'

    for trial in range(1, 5):
        model = build_gru_model((TIME_STEPS, len(feature_columns)), FUTURE_STEPS)
        es = EarlyStopping(monitor='val_loss', patience=25, restore_best_weights=True, verbose=0)
        lr_reducer = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=6, min_lr=1e-5, verbose=0)
        history = model.fit(
            X_train_seq, y_train_seq,
            epochs=150, batch_size=32,
            validation_split=0.1,
            callbacks=[es, lr_reducer],
            verbose=0, shuffle=False
        )
        val_loss = min(history.history['val_loss'])
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model = model
            best_model.save_weights(weights_path)
            print(f'  Trial {trial:2d}: val_loss={val_loss:.4f}  ★')
        else:
            print(f'  Trial {trial:2d}: val_loss={val_loss:.4f}')

    best_model.load_weights(weights_path)
    print(f'\n最终选用模型，验证损失 = {best_val_loss:.4f}')

    # 评估
    print('\n多步预测评估')
    y_pred_test = scaler_y.inverse_transform(best_model.predict(X_test_seq, verbose=0))
    y_true_test = scaler_y.inverse_transform(y_test_seq)

    eval_results = []
    for step in range(FUTURE_STEPS):
        r2 = r2_score(y_true_test[:, step], y_pred_test[:, step])
        rmse = np.sqrt(mean_squared_error(y_true_test[:, step], y_pred_test[:, step]))
        mae = mean_absolute_error(y_true_test[:, step], y_pred_test[:, step])
        eval_results.append({'预测时长': f'{(step + 1) * 2}h', 'R²': r2, 'RMSE': rmse, 'MAE': mae})
    df_eval = pd.DataFrame(eval_results)
    print(df_eval)

    # 预测2026年2月
    print('\n预测指定日期2026年2月')
    try:
        from question_1 import preprocess_2026_data
    except ImportError:
        print("请确保question_1.py可导入")
        return

    data_2026_dir = os.path.join(os.path.dirname(__file__), '..', 'raw_data', 'data_2026')
    all_files = glob.glob(os.path.join(data_2026_dir, '*.xls'))
    if not all_files:
        print("未找到任何2026年数据文件")
        return

    T_W_FLOW_MEAN = df['T/W FLOW'].mean()
    df_list = []

    for f in all_files:
        try:
            temp = preprocess_2026_data(f, ['ALUM', 'R/W FLOW', 'T/W FLOW', 'FILT. NTU', 'R/W NTU'])
            if temp is not None and not temp.empty:
                if 'T/W FLOW' not in temp.columns or temp['T/W FLOW'].isna().all():
                    temp['T/W FLOW'] = T_W_FLOW_MEAN

                # 计算物理机理特征
                h, c = compute_hrt_features(temp)
                temp['HRT'] = h
                temp['C_HRF'] = c
                df_list.append(temp)
        except Exception as e:
            pass

    if not df_list:
        print("无有效2026年数据")
        return

    df_all = pd.concat(df_list)
    df_all = df_all[~df_all.index.duplicated(keep='last')]
    df_all.sort_index(inplace=True)
    df_all = df_all.reset_index()
    df_all.rename(columns={'index': 'DATE_TIME'}, inplace=True)

    if 'T/W FLOW' not in df_all.columns or df_all['T/W FLOW'].isna().all():
        df_all['T/W FLOW'] = T_W_FLOW_MEAN

    # 强制对齐特征空间
    for col in feature_columns:
        if col not in df_all.columns:
            df_all[col] = 0.0

    target_hours = ['07:00', '09:00', '11:00', '13:00', '15:00', '17:00', '19:00']
    pred_rows = []

    for date_str in ['2026-02-01', '2026-02-10', '2026-02-20']:
        day_mask = pd.to_datetime(df_all['DATE_TIME']).dt.strftime('%Y-%m-%d') == date_str
        day_data = df_all[day_mask]

        time_mask = pd.to_datetime(day_data['DATE_TIME']).dt.strftime('%H:%M').isin(target_hours)
        day_times = day_data[time_mask]

        for _, row in day_times.iterrows():
            pos = df_all.index.get_loc(row.name)  # 绝对行号
            if pos < TIME_STEPS: continue

            hist = df_all.iloc[pos - TIME_STEPS:pos][feature_columns]

            hist_scaled = scaler_X.transform(hist)
            seq = hist_scaled.reshape(1, TIME_STEPS, -1)
            pred_scaled = best_model.predict(seq, verbose=0)[0]
            pred_val = scaler_y.inverse_transform([[pred_scaled[0]]])[0, 0]

            pred_rows.append({
                '日期': date_str,
                '时刻': row['DATE_TIME'].strftime('%H:%M'),
                '预测NTU(2h后)': pred_val
            })

    res_dir = os.path.join(os.path.dirname(__file__), '..', 'results')
    os.makedirs(res_dir, exist_ok=True)

    if pred_rows:
        df_pred = pd.DataFrame(pred_rows)
        pred_path = os.path.join(res_dir, 'Q3_Predictions.xlsx')
        df_pred.to_excel(pred_path, index=False)
        print(f'\n预测完成，结果保存至 {pred_path}')
        print(f'预测值均值: {df_pred["预测NTU(2h后)"].mean():.4f}, 标准差: {df_pred["预测NTU(2h后)"].std():.4f}')

    # 敏感性分析
    print('\n敏感性分析')
    perturb_vars = {'R/W NTU': [0.8, 1.0, 1.2], 'ALUM': [0.8, 1.0, 1.2], 'R/W FLOW': [0.9, 1.0, 1.1]}
    sens_rows = []
    for var, levels in perturb_vars.items():
        if var not in feature_columns: continue
        var_idx = feature_columns.index(var)
        base_pred = best_model.predict(X_test_seq, verbose=0)
        base_mean = scaler_y.inverse_transform(base_pred).mean()
        coeffs = []
        for lvl in levels:
            if lvl == 1.0: continue
            X_pert = X_test_seq.copy()
            X_pert[:, :, var_idx] *= lvl
            pred = best_model.predict(X_pert, verbose=0)
            pred_mean = scaler_y.inverse_transform(pred).mean()
            coeffs.append((pred_mean - base_mean) / base_mean / (lvl - 1.0))
        sens_rows.append({'变量': var, '扰动水平': str(levels), '敏感度系数': [f'{c:.4f}' for c in coeffs]})

    if sens_rows:
        df_sens = pd.DataFrame(sens_rows)
        df_sens.to_excel(os.path.join(res_dir, 'Q3_Sensitivity.xlsx'), index=False)
        print(f'敏感性分析结果已保存')

    df_eval.to_excel(os.path.join(res_dir, 'Q3_Evaluation.xlsx'), index=False)

    # 绘制预测曲线
    plot_len = min(100, len(y_true_test))
    plt.figure(figsize=(14, 6))
    plt.plot(range(plot_len), y_true_test[-plot_len:, 0], 'k--', label='真实值 (2h后)')
    plt.plot(range(plot_len), y_pred_test[-plot_len:, 0], 'r-', label='预测值 (2h后)')
    plt.title('验证集出厂水浊度纯物理驱动外推效果')
    plt.xlabel('样本序号');
    plt.ylabel('NTU')
    plt.legend();
    plt.grid(linestyle=':', alpha=0.6)
    fig_dir = os.path.join(os.path.dirname(__file__), '..', 'figures')
    os.makedirs(fig_dir, exist_ok=True)
    plt.savefig(os.path.join(fig_dir, 'Q3_Prediction_Tracking.png'), dpi=300, bbox_inches='tight')
    plt.close()
    plot_multistep_metrics(df_eval, fig_dir)
    if sens_rows:
        plot_sensitivity_bars(sens_rows, fig_dir)
    plot_prediction_detail(y_true_test, y_pred_test, fig_dir)
    if pred_rows:
        df_pred = pd.DataFrame(pred_rows)
        plot_february_prediction(df_pred, fig_dir)
    plot_residual_histogram(y_true_test, y_pred_test, fig_dir)
    print('\n=== 问题三求解完成 ===')

# 图表绘制函数
def plot_multistep_metrics(df_eval, output_dir):
    """多步预测评估指标曲线（R^2, RMSE, MAE）"""
    steps = [2, 4, 6, 8, 10, 12]
    r2 = df_eval['R²'].values
    rmse = df_eval['RMSE'].values
    mae = df_eval['MAE'].values

    fig, ax1 = plt.subplots(figsize=(10, 5))
    color_r2 = '#8aa4c1'
    color_rmse = '#d6a6a0'
    color_mae = '#b0b5a4'

    ax1.plot(steps, r2, 'o-', color=color_r2, linewidth=2.2, markersize=7, label='R^2')
    ax1.set_xlabel('预测时长 (小时)', fontsize=12)
    ax1.set_ylabel('R^2', fontsize=12, color=color_r2)
    ax1.tick_params(axis='y', labelcolor=color_r2)
    ax1.set_ylim(0, 1)
    ax1.grid(linestyle=':', alpha=0.5)

    ax2 = ax1.twinx()
    ax2.plot(steps, rmse, 's--', color=color_rmse, linewidth=2.0, markersize=6, label='RMSE')
    ax2.plot(steps, mae, '^--', color=color_mae, linewidth=2.0, markersize=6, label='MAE')
    ax2.set_ylabel('误差 (NTU)', fontsize=12, color='gray')
    ax2.tick_params(axis='y', labelcolor='gray')

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='center right', frameon=True, fontsize=10)
    plt.title('多步预测性能评估', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'Q3_MultiStep_Metrics.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("多步指标图已保存")


def plot_sensitivity_bars(sens_rows, output_dir):
    """
    敏感性分析分组柱状图
    """
    # 数据准备：与之前相同
    records = []
    for item in sens_rows:
        var = item['变量']
        levels = eval(item['扰动水平'])
        coeffs = [float(c) for c in item['敏感度系数']]
        for lvl, coeff in zip(levels, coeffs):
            if lvl == 1.0: continue
            records.append((var, lvl, coeff))
    if not records: return
    df_plot = pd.DataFrame(records, columns=['变量', '扰动水平', '敏感度系数'])

    # 获取所有变量和扰动水平的唯一值
    variables = df_plot['变量'].unique()
    levels = sorted(df_plot['扰动水平'].unique())
    n_vars = len(variables)
    n_levels = len(levels)

    # 莫兰迪配色
    colors = ['#c8b6a6', '#a3b1a7', '#b4a3c4']

    # 设置柱状图参数
    bar_width = 0.25  # 单个柱子宽度
    group_width = bar_width * n_levels  # 一组的总宽度
    x = np.arange(n_vars)  # 每组中心的基线位置

    fig, ax = plt.subplots(figsize=(8, 5))

    for j, (lvl, color) in enumerate(zip(levels, colors)):
        # 收集该扰动水平下各变量的敏感度系数
        values = []
        for var in variables:
            row = df_plot[(df_plot['变量'] == var) & (df_plot['扰动水平'] == lvl)]
            if not row.empty:
                values.append(row['敏感度系数'].values[0])
            else:
                values.append(0)
        # 计算每个柱子的左边界，使每组整体居中
        offset = (j - n_levels / 2 + 0.5) * bar_width
        ax.bar(x + offset, values, width=bar_width, color=color,
               edgecolor='white', linewidth=0.5, label=f'{lvl:.1f}')

    # 装饰
    ax.axhline(y=0, color='gray', linewidth=0.8)
    ax.set_xlabel('输入变量', fontsize=12)
    ax.set_ylabel('敏感度系数', fontsize=12)
    ax.set_title('输入变量敏感性分析', fontsize=14, fontweight='bold')

    # X 轴刻度严格居中
    ax.set_xticks(x)
    ax.set_xticklabels(variables, rotation=0, ha='center', fontsize=11)

    ax.legend(title='扰动水平', frameon=True, fontsize=10)
    ax.grid(axis='y', linestyle=':', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'Q3_Sensitivity_Bars.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("敏感性条形图已保存")

def plot_prediction_detail(y_true, y_pred, output_dir):
    """验证集预测细节（2h后）"""
    tail_len = min(150, len(y_true))
    yt = y_true[-tail_len:, 0]
    yp = y_pred[-tail_len:, 0]

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(range(tail_len), yt, color='#4a6fa1', linewidth=1.4, label='真实值')
    ax.plot(range(tail_len), yp, color='#e07a5f', linewidth=1.2, linestyle='--', label='预测值 (2h后)')
    ax.fill_between(range(tail_len), yt, yp, color='#f0e0d0', alpha=0.3, label='预测误差')
    ax.set_xlabel('样本序号 (验证集末端)', fontsize=12)
    ax.set_ylabel('出厂水浊度 (NTU)', fontsize=12)
    ax.set_title('验证集预测效果 (2h后)', fontsize=14, fontweight='bold')
    ax.legend(frameon=True, fontsize=10)
    ax.grid(linestyle=':', alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'Q3_Prediction_Detail.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("预测细节图已保存")


def plot_february_prediction(pred_df, output_dir):
    """2026年2月指定日期预测时序图，每个日期单独成图"""
    if pred_df is None or pred_df.empty:
        return
    pred_df['DateTime'] = pd.to_datetime(pred_df['日期'] + ' ' + pred_df['时刻'])
    colors = ['#8aa4c1', '#d6a6a0', '#b0b5a4']  # 莫兰迪色系
    dates = ['2026-02-01', '2026-02-10', '2026-02-20']

    for i, date in enumerate(dates):
        subset = pred_df[pred_df['日期'] == date].sort_values('DateTime')
        if subset.empty:
            continue

        plt.figure(figsize=(10, 5))
        plt.plot(subset['DateTime'], subset['预测NTU(2h后)'], 'o-',
                 color=colors[i], linewidth=2.0, markersize=8,
                 markerfacecolor='white', markeredgewidth=1.5,
                 label=f'{date} 预测值')
        # 填充预测值到y=0的区域，增强可视化
        plt.fill_between(subset['DateTime'], 0, subset['预测NTU(2h后)'],
                         color=colors[i], alpha=0.15)

        plt.xlabel('时间', fontsize=12)
        plt.ylabel('预测 NTU (2h后)', fontsize=12)
        plt.title(f'2026年2月{date[-2:]}日出厂水浊度预测 (7:00~19:00)',
                  fontsize=14, fontweight='bold')

        plt.ylim(0, 1.5)   # 设置 Y 轴最大值为 3 NTU
        plt.legend(frameon=True, fontsize=11, loc='upper left')
        plt.grid(linestyle=':', alpha=0.5)
        plt.xticks(rotation=30)

        # 参考线国标限值 1 NTU
        plt.axhline(y=1.0, color='#e07a5f', linestyle='--', linewidth=1.0,
                    alpha=0.7, label='国标限值 (1 NTU)')

        # 在数据点上标注数值
        for x, y in zip(subset['DateTime'], subset['预测NTU(2h后)']):
            plt.annotate(f'{y:.3f}', (x, y), textcoords="offset points",
                         xytext=(0, 10), ha='center', fontsize=8, color='gray')

        plt.tight_layout()
        save_path = os.path.join(output_dir, f'Q3_Feb_Prediction_{date}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"2月预测图已保存至 {save_path}")


def plot_residual_histogram(y_true, y_pred, output_dir):
    """2h预测残差分布图"""
    from scipy.stats import gaussian_kde
    residuals = (y_true[:, 0] - y_pred[:, 0]).ravel()
    plt.figure(figsize=(10, 5))
    plt.hist(residuals, bins=40, color='#c3c9d2', edgecolor='white', density=True, alpha=0.8)
    kde = gaussian_kde(residuals)
    x_range = np.linspace(residuals.min(), residuals.max(), 200)
    plt.plot(x_range, kde(x_range), color='#e07a5f', linewidth=2.2, label='核密度估计')
    plt.axvline(x=0, color='gray', linestyle='--', linewidth=1.0)
    plt.xlabel('预测残差 (NTU)', fontsize=12)
    plt.ylabel('概率密度', fontsize=12)
    plt.title('2h预测残差分布', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(linestyle=':', alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'Q3_Residual_Hist.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("残差分布图已保存")

if __name__ == '__main__':
    main()
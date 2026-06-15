import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os, glob, tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Dropout
from question_1 import preprocess_2026_data
import warnings

# 风险等级标签映射
RISK_LABELS = {0: '安全', 1: '低风险', 2: '中风险', 3: '高风险'}

warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def compute_hrt_features(df):
    A1, A2 = 1000.0, 500.0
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
    C_in = df.get('FILT. NTU', pd.Series(0.5, index=df.index)).ffill()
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


def generate_full_predictions():
    print("正在自动生成2026年1-3月预测数据，请稍候...")
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_weights_path = os.path.join(current_dir, 'best_model.weights.h5')
    if not os.path.exists(model_weights_path):
        raise FileNotFoundError(f"未找到训练好的模型权重 {model_weights_path}，请先运行 question_3.py。")

    from sklearn.preprocessing import StandardScaler
    feature_columns = [
        'FILT. NTU', 'R/W NTU', 'R/W FLOW', 'T/W FLOW', 'Is_Rainy_Season',
        'ALUM', 'Is_Backwash', 'ALUM_LAG_1', 'ALUM_LAG_2', 'ALUM_LAG_3',
        'HRT', 'C_HRF'
    ]

    data_path = os.path.join(current_dir, '..', 'data', 'master_clean_data.csv')
    df_train = pd.read_csv(data_path, parse_dates=['DATE_TIME'], index_col='DATE_TIME')

    # 提取历史统计基准 (供 DRRI 使用)
    mu = df_train['NTU'].mean()
    sigma = df_train['NTU'].std()
    print(f"[*] 提取2025年历史基准: mu = {mu:.4f}, sigma = {sigma:.4f}")

    HRT_series, C_hrf_series = compute_hrt_features(df_train)
    df_train['HRT'] = HRT_series
    df_train['C_HRF'] = C_hrf_series
    for col in feature_columns:
        if col not in df_train.columns: df_train[col] = 0.0
    df_train = df_train.dropna(subset=feature_columns)

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    scaler_X.fit(df_train[feature_columns])
    scaler_y.fit(df_train[['NTU']])

    model = Sequential([
        GRU(80, return_sequences=True, input_shape=(12, len(feature_columns))),
        Dropout(0.2),
        GRU(48, return_sequences=False),
        Dropout(0.2),
        Dense(24, activation='relu'),
        Dense(6)
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss='mse')
    model.load_weights(model_weights_path)

    data_dir = os.path.join(current_dir, '..', 'raw_data', 'data_2026')
    all_files = glob.glob(os.path.join(data_dir, '*.xls'))
    dfs = []
    for f in all_files:
        temp = preprocess_2026_data(f, ['ALUM', 'R/W FLOW', 'T/W FLOW', 'FILT. NTU', 'R/W NTU'])
        if temp is not None and not temp.empty:
            if 'T/W FLOW' not in temp.columns or temp['T/W FLOW'].isna().all():
                temp['T/W FLOW'] = df_train['T/W FLOW'].mean() if 'R/W FLOW' not in temp.columns else temp['R/W FLOW']
            h, c = compute_hrt_features(temp)
            temp['HRT'] = h
            temp['C_HRF'] = c
            for col in ['Is_Backwash', 'Is_Rainy_Season']:
                if col not in temp.columns: temp[col] = 0
            dfs.append(temp)

    df_all = pd.concat(dfs)
    df_all = df_all[~df_all.index.duplicated(keep='last')]
    df_all.sort_index(inplace=True)
    df_all = df_all.reset_index().rename(columns={'index': 'DATE_TIME'})
    for col in feature_columns:
        if col not in df_all.columns: df_all[col] = 0.0
    df_all = df_all[feature_columns + ['DATE_TIME']]

    TIME_STEPS = 12
    target_hours = ['07:00', '09:00', '11:00', '13:00', '15:00', '17:00', '19:00']
    pred_series = []
    for date_str in pd.date_range('2026-01-01', '2026-03-31').strftime('%Y-%m-%d'):
        day_mask = pd.to_datetime(df_all['DATE_TIME']).dt.strftime('%Y-%m-%d') == date_str
        day_data = df_all[day_mask]
        if day_data.empty: continue
        time_mask = pd.to_datetime(day_data['DATE_TIME']).dt.strftime('%H:%M').isin(target_hours)
        day_times = day_data[time_mask]
        for _, row in day_times.iterrows():
            pos = df_all.index.get_loc(row.name)
            if pos < TIME_STEPS: continue
            hist = df_all.iloc[pos - TIME_STEPS:pos][feature_columns]
            hist_scaled = scaler_X.transform(hist)
            seq = hist_scaled[-TIME_STEPS:].reshape(1, TIME_STEPS, -1)
            pred = model.predict(seq, verbose=0)[0]
            pred_val = scaler_y.inverse_transform([[pred[0]]])[0, 0]
            pred_series.append((row['DATE_TIME'], pred_val))

    result = pd.DataFrame(pred_series, columns=['DateTime', 'NTU'])
    result.set_index('DateTime', inplace=True)
    result = result['NTU'].sort_index()
    print(f"全量预测数据生成完成，共 {len(result)} 个时间点。")
    return result, mu, sigma


def calculate_drri_and_classify(ntu_series, mu, sigma):
    """
    终极版：完全闭环！用 DRRI 公式自身计算的结果来指定阈值
    """
    df = pd.DataFrame({'NTU': ntu_series})
    df['Date'] = df.index.date

    # =========================================================
    # ★ 核心亮点：利用公式计算结果，反推自适应阈值
    # =========================================================
    # 1. 确定物理安全余量 (国标限值 1.0 减去 历史均值 mu)
    margin = 1.0 - mu

    # 2. 定义物理状态上的三个临界点 (分别消耗 25%, 50%, 75% 的安全余量)
    y_critical_safe = mu + 0.25 * margin
    y_critical_low = mu + 0.50 * margin
    y_critical_mid = mu + 0.75 * margin

    # 3. 封装 DRRI 计算公式 (复用)
    def calc_drri(y_hat):
        return 0.5 * (y_hat / 1.0) + 0.5 * max(0, (y_hat - mu)) / (3 * sigma)

    # 4. 将物理临界点代入公式，算出来的结果直接作为分级阈值！
    th_safe = calc_drri(y_critical_safe)
    th_low = calc_drri(y_critical_low)
    th_mid = calc_drri(y_critical_mid)

    print(f"\n[*] 公式反推算出的自适应阈值: 安全<{th_safe:.4f}, 低风险<{th_low:.4f}, 中风险<{th_mid:.4f}")
    # =========================================================

    daily_results = []

    # 按天分组计算每天的实际 DRRI
    for date, group in df.groupby('Date'):
        N = len(group)
        if N == 0: continue

        y_mean = group['NTU'].mean()
        y_max = group['NTU'].max()

        # 计算异常点个数 m 和持续时长占比 tau
        anomaly_threshold = mu + sigma
        m = (group['NTU'] > anomaly_threshold).sum()
        tau = m / N

        # 计算等效评价浊度 y_hat
        y_hat = y_mean + tau * (y_max - y_mean)

        # 调用同一个公式计算实际 DRRI
        drri = calc_drri(y_hat)

        # ★ 使用算出来的公式阈值进行分级，再也不是写死的 0.25 了！
        if drri < th_safe:
            level, label = 0, '安全'
        elif drri < th_low:
            level, label = 1, '低风险'
        elif drri < th_mid:
            level, label = 2, '中风险'
        else:
            level, label = 3, '高风险'

        daily_results.append({
            '日期': pd.to_datetime(date),
            'DRRI': drri,
            '风险等级': level,
            '风险等级标签': label,
            '当天平均浊度': y_mean,
            '当天最高浊度': y_max,
            '等效浊度': y_hat
        })

    risk_df = pd.DataFrame(daily_results).set_index('日期')
    return risk_df

# 画图函数
def plot_drri_timeseries(risk_df, output_dir):
    """DRRI 时间序列 + 风险等级背景色带"""
    fig, ax = plt.subplots(figsize=(14, 5))

    # 风险等级背景色带
    for date, row in risk_df.iterrows():
        if row['风险等级'] == 0:
            color = '#e8f5e9'  # 安全淡绿
        elif row['风险等级'] == 1:
            color = '#fff8e1'  # 低风险淡黄
        elif row['风险等级'] == 2:
            color = '#fff3e0'  # 中风险淡橙
        else:
            color = '#ffebee'  # 高风险淡红
        ax.axvspan(date, date + pd.Timedelta(days=1), facecolor=color, alpha=0.6, zorder=0)

    # DRRI 曲线
    ax.plot(risk_df.index, risk_df['DRRI'], color='#2c3e50', linewidth=1.8, marker='o', markersize=3, zorder=3)
    # 阈值线
    for th, label, color in zip([0.25, 0.5, 0.75], ['安全上限', '低风险上限', '中风险上限'],
                                ['#27ae60', '#f39c12', '#e74c3c']):
        ax.axhline(y=th, color=color, linestyle='--', linewidth=1.2, alpha=0.7, label=label)

    ax.set_xlabel('日期', fontsize=12)
    ax.set_ylabel('DRRI', fontsize=12)
    ax.set_title('每日动态风险指数 (DRRI) 演化趋势', fontsize=14, fontweight='bold')
    ax.legend(loc='upper left', frameon=True, fontsize=10)
    ax.grid(axis='y', linestyle=':', alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'Q4_DRRI_TimeSeries.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("DRRI 时间序列图已保存")


def plot_risk_level_stair(risk_df, output_dir):
    """每日风险等级阶梯图（离散等级随时间变化）"""
    plt.figure(figsize=(14, 4))
    levels = risk_df['风险等级'].values
    dates = risk_df.index
    colors = ['#a3c4a3', '#f7e3a8', '#f0b27a', '#e07a5f']  # 莫兰迪色

    # 绘制阶梯线
    plt.step(dates, levels, where='mid', color='#2c3e50', linewidth=1.5, alpha=0.8)

    # 散点着色
    for lvl, color in enumerate(colors):
        mask = levels == lvl
        if mask.sum() > 0:
            plt.scatter(dates[mask], [lvl] * mask.sum(), color=color, s=25, zorder=3,
                        label=RISK_LABELS[lvl])

    plt.yticks([0, 1, 2, 3], [RISK_LABELS[i] for i in range(4)], fontsize=11)
    plt.xlabel('日期', fontsize=12)
    plt.ylabel('风险等级', fontsize=12)
    plt.title('2026年1-3月每日风险等级变化', fontsize=14, fontweight='bold')
    plt.legend(loc='upper right', frameon=True, fontsize=10, ncol=4)
    plt.grid(axis='x', linestyle=':', alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'Q4_Risk_Level_Stair.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("风险等级阶梯图已保存")


def plot_equivalent_ntu_drri(risk_df, output_dir):
    """等效浊度与 DRRI 关系散点图"""
    plt.figure(figsize=(8, 6))
    colors = ['#a3c4a3', '#f7e3a8', '#f0b27a', '#e07a5f']
    for lvl, color in enumerate(colors):
        subset = risk_df[risk_df['风险等级'] == lvl]
        if subset.empty: continue
        plt.scatter(subset['等效浊度'], subset['DRRI'], c=color, s=30, edgecolors='white',
                    linewidth=0.5, label=RISK_LABELS[lvl])
    # 拟合趋势线
    from numpy.polynomial.polynomial import polyfit
    x = risk_df['等效浊度'].values
    y = risk_df['DRRI'].values
    idx = np.isfinite(x) & np.isfinite(y)
    if idx.sum() > 1:
        b, m = polyfit(x[idx], y[idx], 1)
        x_range = np.linspace(x.min(), x.max(), 100)
        plt.plot(x_range, b + m * x_range, '--', color='gray', alpha=0.6, label='线性趋势')

    plt.xlabel('等效评价浊度 (NTU)', fontsize=12)
    plt.ylabel('DRRI', fontsize=12)
    plt.title('等效浊度与风险指数关系', fontsize=14, fontweight='bold')
    plt.legend(frameon=True, fontsize=10)
    plt.grid(linestyle=':', alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'Q4_Equivalent_NTU_DRRI.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("等效浊度-DRRI 散点图已保存")


def plot_pie_chart(risk_df, output_dir):
    """莫兰迪配色饼图，带外部详细图例"""
    counts = risk_df['风险等级标签'].value_counts()
    total_days = len(risk_df)

    color_map = {'安全': '#a3c4a3', '低风险': '#f7e3a8', '中风险': '#f0b27a', '高风险': '#e07a5f'}
    chart_colors = [color_map[label] for label in counts.index]

    # 画布加宽，给右侧的详细图例留出足够空间
    plt.figure(figsize=(9, 6))

    # 占比小于2%的扇形，直接隐藏内部文字
    def my_autopct(pct):
        return f'{pct:.1f}%' if pct >= 2.0 else ''

    wedges, texts, autotexts = plt.pie(
        counts.values,
        autopct=my_autopct,
        colors=chart_colors,
        startangle=90,
        textprops={'fontsize': 12, 'fontweight': 'bold', 'color': '#2c3e50'}
    )

    # 构造图例
    legend_labels = [
        f'{label}: {count}天 ({(count / total_days) * 100:.1f}%)'
        for label, count in zip(counts.index, counts.values)
    ]

    # 图例放置在饼图外部的右侧
    plt.legend(
        wedges, legend_labels,
        title="风险等级与天数统计",
        loc="center left",
        bbox_to_anchor=(1, 0.5),  # 锚点放在图形右侧垂直居中位置
        fontsize=12,
        title_fontsize=13
    )

    plt.title('2026年一季度各风险等级占比', fontsize=15, fontweight='bold', pad=20)

    # bbox_inches='tight' 极其关键：防止保存图片时右侧图例被切掉
    plt.savefig(os.path.join(output_dir, 'Q4_Pie_Chart.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("风险等级饼图已保存")


def plot_march_calendar(risk_df, output_dir):
    march = risk_df[risk_df.index.month == 3]
    if march.empty: return
    march = march.copy()

    march['weekday'] = march.index.weekday
    march['week'] = march.index.isocalendar().week - march.index.isocalendar().week.min()

    n_weeks = march['week'].max() + 1
    cal = np.full((n_weeks, 7), np.nan)
    for _, row in march.iterrows():
        cal[int(row['week']), int(row['weekday'])] = row['风险等级']

    plt.figure(figsize=(10, 4))
    plt.imshow(cal, cmap=plt.cm.RdYlGn_r, vmin=0, vmax=3, aspect='auto')

    for i in range(n_weeks):
        for j in range(7):
            if not np.isnan(cal[i, j]):
                plt.text(j, i, f'{int(cal[i, j])}', ha='center', va='center', fontsize=12, fontweight='bold')

    plt.title('2026年3月 每日风险预警日历 (基于 DRRI)')
    plt.xticks(range(7), ['周一', '周二', '周三', '周四', '周五', '周六', '周日'])
    plt.yticks(range(n_weeks), [f'第{w + 1}周' for w in range(n_weeks)])
    cbar = plt.colorbar(ticks=[0, 1, 2, 3], label='风险等级')
    cbar.ax.set_yticklabels(['0:安全', '1:低风险', '2:中风险', '3:高风险'])
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'Q4_March_Calendar.png'), dpi=300)
    plt.close()


def save_excel(risk_df, output_dir):
    counts = risk_df['风险等级标签'].value_counts()
    pct = (counts / len(risk_df) * 100).round(2)
    summary = pd.DataFrame({'风险等级': counts.index, '天数': counts.values, '占比(%)': pct.values})

    march_detail = risk_df[risk_df.index.month == 3].reset_index()
    if not march_detail.empty:
        march_detail['日期'] = march_detail['日期'].dt.date
        march_detail = march_detail[['日期', '等效浊度', 'DRRI', '风险等级标签']]

    path = os.path.join(output_dir, 'Q4_Risk_Classification_DRRI.xlsx')
    with pd.ExcelWriter(path) as writer:
        summary.to_excel(writer, sheet_name='各等级天数占比', index=False)
        if not march_detail.empty:
            march_detail.to_excel(writer, sheet_name='3月预警日历表', index=False)
    print(f"[*] 风险分类结果已保存至: {path}")


def main():
    print('问题四：水质风险评价模型\n')
    current_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else os.getcwd()
    output_dir = os.path.join(current_dir, '..', 'results')
    fig_dir = os.path.join(current_dir, '..', 'figures')
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    # 1. 生成预测并获取历史统计基准
    ntu_series, mu, sigma = generate_full_predictions()

    # 2. 调用 PDF 的公式进行 DRRI 计算与分级
    risk_df = calculate_drri_and_classify(ntu_series, mu, sigma)
    print(f"\n[*] DRRI 全局统计: 均值={risk_df['DRRI'].mean():.4f}, 最大值={risk_df['DRRI'].max():.4f}")
    print("\n[*] 各风险等级天数统计:\n", risk_df['风险等级标签'].value_counts())
    # 3. 生成所有可视化图表
    plot_drri_timeseries(risk_df, fig_dir)
    plot_risk_level_stair(risk_df, fig_dir)
    plot_equivalent_ntu_drri(risk_df, fig_dir)
    plot_pie_chart(risk_df, fig_dir)
    plot_march_calendar(risk_df, fig_dir)
    save_excel(risk_df, output_dir)
    print('\n问题四求解完成')


if __name__ == '__main__':
    main()
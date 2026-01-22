import pandas as pd
import matplotlib.pyplot as plt
import sys
import baostock as bs

sys.path.append("../")
from model import Kronos, KronosTokenizer, KronosPredictor


def plot_prediction(kline_df, pred_df):
    """
    绘制预测结果与真实数据的对比图，包括收盘价和成交量。
    """
    # 将预测数据的索引对齐到历史数据的最后一段
    pred_df.index = kline_df.index[-pred_df.shape[0]:]

    # 提取真实收盘价和预测收盘价
    sr_close = kline_df['close']
    sr_pred_close = pred_df['close']
    sr_close.name = 'Ground Truth'
    sr_pred_close.name = "Prediction"

    # 提取真实成交量和预测成交量
    sr_volume = kline_df['volume']
    sr_pred_volume = pred_df['volume']
    sr_volume.name = 'Ground Truth'
    sr_pred_volume.name = "Prediction"

    # 合并真实值和预测值用于绘图
    close_df = pd.concat([sr_close, sr_pred_close], axis=1)
    volume_df = pd.concat([sr_volume, sr_pred_volume], axis=1)

    # 创建两个子图：一个用于收盘价，一个用于成交量
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

    # 绘制收盘价对比图
    ax1.plot(close_df['Ground Truth'], label='Ground Truth', color='blue', linewidth=1.5)
    ax1.plot(close_df['Prediction'], label='Prediction', color='red', linewidth=1.5)
    ax1.set_ylabel('Close Price', fontsize=14)
    ax1.legend(loc='lower left', fontsize=12)
    ax1.grid(True)

    # 绘制成交量对比图
    ax2.plot(volume_df['Ground Truth'], label='Ground Truth', color='blue', linewidth=1.5)
    ax2.plot(volume_df['Prediction'], label='Prediction', color='red', linewidth=1.5)
    ax2.set_ylabel('Volume', fontsize=14)
    ax2.legend(loc='upper left', fontsize=12)
    ax2.grid(True)

    # 调整布局并显示图表
    plt.tight_layout()
    plt.show()


# 1. 加载模型和分词器
tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
model = Kronos.from_pretrained("NeoQuasar/Kronos-small")

# 2. 实例化预测器
predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=512)

# 3. 从 Baostock API 准备数据
# 登录 Baostock
lg = bs.login()
if lg.error_code != '0':
    print("登录失败：", lg.error_msg)
    sys.exit(1)

# 获取分钟级 K 线数据
# 示例股票代码：sh.600977（中国电影）
rs = bs.query_history_k_data_plus("sh.600977",
                                  "date,time,code,open,high,low,close,volume,amount,adjustflag",
                                  start_date='2025-12-25', end_date='2025-12-29',
                                  frequency="5", adjustflag="2")

if rs.error_code != '0':
    print("查询失败：", rs.error_msg)
    bs.logout()
    sys.exit(1)

# 将查询结果转换为 DataFrame
data_list = []
while (rs.error_code == '0') & rs.next():
    data_list.append(rs.get_row_data())

df = pd.DataFrame(data_list, columns=rs.fields)

# 登出 Baostock
bs.logout()

# 数据预处理
# 转换数值列的数据类型
numeric_columns = ['open', 'high', 'low', 'close', 'volume', 'amount']
for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors='coerce')


# 创建时间戳列，处理 Baostock 的时间格式
# Baostock 的 time 字段格式为 'YYYYMMDDHHMMSSSSS'，需要转换为标准时间格式
def parse_baostock_time(date_str, time_str):
    """
    将 Baostock 的日期和时间字段解析为标准时间戳格式。
    """
    if len(time_str) >= 15:
        hour = time_str[8:10]
        minute = time_str[10:12]
        second = time_str[12:14]
        return pd.to_datetime(f"{date_str} {hour}:{minute}:{second}")
    else:
        return pd.to_datetime(date_str)


df['timestamps'] = df.apply(lambda row: parse_baostock_time(row['date'], row['time']), axis=1)

# 按时间排序
df = df.sort_values('timestamps').reset_index(drop=True)

# 定义回看天数和预测天数
lookback = 400
pred_len = 120

# 提取回看数据和时间戳
x_df = df.loc[:lookback - 1, ['open', 'high', 'low', 'close', 'volume', 'amount']]
x_timestamp = df.loc[:lookback - 1, 'timestamps']
y_timestamp = df.loc[lookback:lookback + pred_len - 1, 'timestamps']

# 4. 进行预测
pred_df = predictor.predict(
    df=x_df,
    x_timestamp=x_timestamp,
    y_timestamp=y_timestamp,
    pred_len=pred_len,
    T=1.0,  # 温度参数，控制预测随机性
    top_p=0.1,  # 核采样概率
    sample_count=10,  # 采样次数
    verbose=True
)

# 5. 可视化预测结果
print("预测数据预览：")
print(pred_df.head())

# 合并历史数据和预测数据用于绘图
kline_df = df.loc[:lookback + pred_len - 1]

# 绘制预测结果
plot_prediction(kline_df, pred_df)
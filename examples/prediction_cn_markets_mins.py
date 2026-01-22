# -*- coding: utf-8 -*-
"""
prediction_cn_markets_mins.py

Description:
    Predicts future 5-minute K-line data for A-share markets using Kronos model and baostock.
    The script automatically downloads the latest historical minute data, cleans it, and runs model inference.

Usage:
    python prediction_cn_markets_mins.py --symbol 000001

Arguments:
    --symbol     Stock code (e.g. 002594 or sz.002594 for BYD, 000001 or sh.000001 for SSE Index)

Output:
    - Saves the prediction results to ./outputs/pred_<symbol>_data.csv and ./outputs/pred_<symbol>_chart.png
    - Logs and progress are printed to console

Example:
    bash> python prediction_cn_markets_mins.py --symbol 000001
    python3 prediction_cn_markets_mins.py --symbol 002594
    python3 prediction_cn_markets_mins.py --symbol sz.002594

Dependencies:
    - baostock: For fetching Chinese stock market data
    - torch: For model inference
    - pandas: For data processing
    - matplotlib: For visualization
    - huggingface_hub: For downloading pre-trained models

Author: Kronos Team
License: MIT
"""
"""
@misc{shi2025kronos,
      title={Kronos: A Foundation Model for the Language of Financial Markets}, 
      author={Yu Shi and Zongliang Fu and Shuo Chen and Bohan Zhao and Wei Xu and Changshui Zhang and Jian Li},
      year={2025},
      eprint={2508.02739},
      archivePrefix={arXiv},
      primaryClass={q-fin.ST},
      url={https://arxiv.org/abs/2508.02739}, 
}
"""

### 模型镜像站：https://hf-mirror.com/
import os
import argparse
import time
import pandas as pd
import baostock as bs
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from mplfinance.original_flavor import candlestick_ohlc
import sys

sys.path.append("../")
from model import Kronos, KronosTokenizer, KronosPredictor
import datetime

# 创建输出目录
data_t = datetime.datetime.now().strftime("%Y%m%d")
save_dir = "./outputs/" + data_t
os.makedirs(save_dir, exist_ok=True)
# 将预测摘要写入 report.csv
report_file = os.path.join(save_dir, data_t + "_report.csv")
if not os.path.exists(report_file):
    print(f"📝 Creating report file: {report_file}")
    with open(report_file, "w") as f:
        f.write("code,name,Last historical close,Predicted close range,Predicted change,pre days\n")
        f.close()


def load_data(symbol: str) -> pd.DataFrame:
    """
    从baostock获取股票分钟级历史数据并进行数据清洗

    Args:
        symbol (str): 股票代码，如 "sh.000001"（上证指数）或 "sz.002594"（比亚迪）

    Returns:
        pd.DataFrame: 清洗后的股票分钟数据，包含 ['timestamps', 'open', 'high', 'low', 'close', 'volume', 'amount'] 列

    功能说明：
        1. 使用baostock获取分钟线数据，支持重试机制
        2. 处理baostock的时间格式，转换为标准timestamps
        3. 数据类型转换和缺失值处理
        4. 修复异常的开盘价数据
        5. 计算缺失的成交额数据
    """
    print(f"📥 Fetching {symbol} minute data from baostock ...")

    # ================================
    # 格式化股票代码为baostock格式
    # ================================
    # 如果输入是纯数字，需要添加交易所前缀
    if not symbol.startswith(('sh.', 'sz.')):
        if symbol.startswith('00') or symbol.startswith('30'):
            symbol = f"sz.{symbol}"
        elif symbol.startswith('60') or symbol.startswith('688'):
            symbol = f"sh.{symbol}"
        else:
            # 默认假设为深圳股票
            symbol = f"sz.{symbol}"

    print(f"🔍 Formatted symbol: {symbol}")

    max_retries = 3  # 最大重试次数
    df = None

    # 登录baostock
    lg = bs.login()
    if lg.error_code != '0':
        print(f"❌ Baostock login failed: {lg.error_msg}")
        sys.exit(1)
    socket_basic_info = bs.query_stock_basic(code=symbol).get_row_data()
    global STOCK_NAME
    STOCK_NAME = socket_basic_info[1]

    # ================================
    # 数据获取重试机制
    # ================================
    for attempt in range(1, max_retries + 1):
        try:
            # 使用baostock获取分钟级数据，不复权
            print(f"📊 Attempt {attempt}/{max_retries}: Fetching minute data for {symbol}")
            end_date = datetime.datetime.now().strftime('%Y-%m-%d')
            # end_date = '2025-6-19'
            start_date = (datetime.datetime.now() - datetime.timedelta(days=LOOKBACK_DAYS)).strftime('%Y-%m-%d')

            # 获取分钟级历史数据
            rs = bs.query_history_k_data_plus(
                code=symbol,
                start_date=start_date,
                end_date=end_date,  # 当前日期
                frequency="5",  # 5分钟K线
                fields="date,time,code,open,high,low,close,volume,amount",
                adjustflag="2"  # 2：前复权
            )

            if rs.error_code == '0':
                data_list = []
                while (rs.error_code == '0') & rs.next():
                    data_list.append(rs.get_row_data())

                if data_list:
                    df = pd.DataFrame(data_list, columns=rs.fields)
                    print(f"✅ Data fetched successfully: {len(df)} rows")
                    break
                else:
                    print(f"⚠️ No data received")
                    df = None
            else:
                print(f"⚠️ API error: {rs.error_msg}")
                df = None

        except Exception as e:
            print(f"⚠️ Attempt {attempt}/{max_retries} failed: {e}")
            df = None

        if attempt < max_retries:
            retry_delay = min(2.0 ** attempt, 5.0)  # 指数退避，最大5秒
            print(f"⏳ Waiting {retry_delay:.1f}s before retry...")
            time.sleep(retry_delay)

    # 登出baostock
    bs.logout()

    # 如果重试后仍无法获取数据
    if df is None or df.empty:
        print(f"❌ Failed to fetch data for {symbol} after {max_retries} attempts. Exiting.")
        sys.exit(1)

    print(f"✅ Raw data loaded: {len(df)} rows")

    # ================================
    # 数据类型处理和清洗
    # ================================
    print("🔧 Processing minute data...")

    # 转换数值列数据类型
    numeric_columns = ['open', 'high', 'low', 'close', 'volume', 'amount']
    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # 创建timestamps列，处理baostock的时间格式
    # baostock的time字段格式为'YYYYMMDDHHMMSSSSS'，需要转换为标准格式
    def parse_baostock_time(date_str, time_str):
        # date_str: '2024-01-02'
        # time_str: '20240102093500000'
        # 提取时间部分：HHMMSS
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

    # ================================
    # 异常数据修复
    # ================================
    # 修复开盘价为0或NaN的情况：使用前一期的收盘价
    open_bad = (df["open"] == 0) | (df["open"].isna())
    if open_bad.any():
        print(f"⚠️  Fixed {open_bad.sum()} invalid open values.")
        df.loc[open_bad, "open"] = df["close"].shift(1)  # 用前一期收盘价填充
        df["open"].fillna(df["close"], inplace=True)  # 第一期如果还是NaN，用当期收盘价

    # 修复缺失的成交额数据：成交额 = 收盘价 × 成交量
    if df["amount"].isna().all() or (df["amount"] == 0).all():
        df["amount"] = df["close"] * df["volume"]

    # 检查并处理缺失值
    if df.isnull().values.any():
        print(f"⚠️ Detected missing values in data. Filling or dropping NaN values...")
        df = df.dropna()  # 删除包含NaN的行

    # ================================
    # 数据质量报告
    # ================================
    print(f"✅ Data loaded: {len(df)} rows, range: {df['timestamps'].min()} ~ {df['timestamps'].max()}")
    print(f"📊 Data summary: Missing values - {df.isnull().sum().sum()}")

    # 选择需要的列
    df = df[['timestamps', 'open', 'high', 'low', 'close', 'volume', 'amount']]

    return df


def prepare_inputs(df):
    """
    准备模型输入数据

    Args:
        df (pd.DataFrame): 完整的历史股票分钟数据

    Returns:
        tuple: (x_df, x_timestamp, y_timestamp)
            - x_df: 历史特征数据（LOOKBACK个时间点×6列）
            - x_timestamp: 历史数据的时间戳
            - y_timestamp: 预测目标时间戳（未来PRED_LEN个时间点）

    说明：
        - x_df: 取最近LOOKBACK个时间点的OHLCV数据作为模型输入
        - y_timestamp: 生成未来PRED_LEN个时间点的时间序列（按5分钟间隔）
    """
    # ================================
    # 准备历史输入数据（模型上下文）
    # ================================
    x_df = df.iloc[-LOOKBACK:][["open", "high", "low", "close", "volume", "amount"]]
    x_timestamp = df.iloc[-LOOKBACK:]["timestamps"]

    # ================================
    # 生成预测目标时间戳
    # ================================
    # 从最后一个历史数据的下一个时间点开始，生成PRED_LEN个时间点（5分钟间隔）
    last_timestamp = df["timestamps"].iloc[-1]
    y_timestamp = pd.date_range(
        start=last_timestamp + pd.Timedelta(minutes=5),
        periods=PRED_LEN,
        freq='5min'
    )

    print(f"📋 Input prepared: {len(x_df)} historical points → {len(y_timestamp)} predicted points")
    print(f"🗓️  Historical range: {x_timestamp.min()} ~ {x_timestamp.max()}")
    print(f"🗓️  Prediction range: {y_timestamp.min()} ~ {y_timestamp.max()}")

    return x_df, pd.Series(x_timestamp), pd.Series(y_timestamp)


def apply_price_limits(pred_df, last_close, limit_rate=0.1):
    """
    应用涨跌停限制（A股规则）

    Args:
        pred_df (pd.DataFrame): 预测结果数据框
        last_close (float): 最后一日收盘价（作为涨跌停计算基准）
        limit_rate (float): 涨跌停幅度，默认0.1（10%）

    Returns:
        pd.DataFrame: 应用涨跌停限制后的预测结果

    说明：
        - A股主板/中小板/创业板涨跌停限制为±10%
        - 科创板/北交所为±20%（可通过修改limit_rate调整）
        - 逐日计算涨跌停价格，确保预测价格在合理范围内
        - 开盘价、最高价、最低价、收盘价都需要遵守涨跌停限制
    """
    print(f"🔒 Applying ±{limit_rate * 100:.0f}% price limit ...")

    # ================================
    # 数据预处理
    # ================================
    # 重置索引确保连续整数索引
    pred_df = pred_df.reset_index(drop=True)

    # 确保价格列为float64类型，避免数值溢出
    cols = ["open", "high", "low", "close"]
    pred_df[cols] = pred_df[cols].astype("float64")

    # ================================
    # 逐日应用涨跌停限制
    # ================================
    for i in range(len(pred_df)):
        # 计算当日涨跌停价格（基于前一日的收盘价）
        limit_up = last_close * (1 + limit_rate)  # 涨停价
        limit_down = last_close * (1 - limit_rate)  # 跌停价

        # 对所有价格列应用涨跌停限制
        for col in cols:
            value = pred_df.at[i, col]
            if pd.notna(value):
                # 将价格限制在[跌停价, 涨停价]区间内
                clipped = max(min(value, limit_up), limit_down)
                pred_df.at[i, col] = float(clipped)

        # 更新基准收盘价为当日预测收盘价（用于下一日的涨跌停计算）
        last_close = float(pred_df.at[i, "close"])

    # 统计被限制的数据点数量
    total_clipped = 0
    for col in cols:
        # 这里简化处理，实际可以更精确统计被限制的点数
        total_clipped += len(pred_df[col])

    print(f"✅ Price limits applied to {total_clipped} price points")
    return pred_df


def plot_result_candlestick(df_hist, df_pred, symbol):
    """
    绘制历史数据和预测结果的蜡烛图，适用于分钟级数据

    Args:
        df_hist (pd.DataFrame): 历史数据，包含 timestamps, open, high, low, close 列
        df_pred (pd.DataFrame): 预测数据，包含 timestamps, open, high, low, close 列
        symbol (str): 股票代码
    """
    # 提取最后50个历史数据点（若不足50个则全取）
    hist_display = df_hist.tail(50)

    # 预测数据通常较短，直接使用全部数据
    pred_display = df_pred

    # 合并历史和预测数据并按时间戳排序
    combined = pd.concat([hist_display, pred_display]).sort_values('timestamps')

    # 创建连续的整数索引
    combined['index'] = range(len(combined))

    # 创建蜡烛图所需的数据结构
    ohlc = []
    for i, row in combined.iterrows():
        ohlc.append((
            row['index'],  # 使用连续的整数索引
            row['open'],  # 开盘价
            row['high'],  # 最高价
            row['low'],  # 最低价
            row['close']  # 收盘价
        ))

    # 创建图表
    fig, ax = plt.subplots(figsize=(16, 8))  # 增大图表尺寸

    # 绘制蜡烛图
    candlestick_ohlc(ax, ohlc, width=0.6,
                     colorup='red', colordown='green', alpha=0.8)

    # 设置x轴为时间格式，仅显示有数据的时间点
    ax.set_xticks(combined['index'])
    ax.set_xticklabels(combined['timestamps'].dt.strftime('%m-%d %H:%M'), rotation=45)

    # 添加分界线（历史与预测的分界点）
    if not hist_display.empty and not pred_display.empty:
        last_hist_idx = len(hist_display) - 1
        ax.axvline(x=last_hist_idx, color='gray', linestyle=':', alpha=1, label='预测起点')

    # 添加标题和标签
    plt.title(f"Kronos股票价格预测- {symbol}-{STOCK_NAME} -最新50个时间点+预测", fontsize=16, pad=20)
    plt.xlabel("时间", fontsize=12)
    plt.ylabel("收盘价 (元)", fontsize=12)

    # 添加图例
    legend_elements = [
        plt.Rectangle((0, 0), 1, 1, color='red', label='上涨'),
        plt.Rectangle((0, 0), 1, 1, color='green', label='下跌'),
        plt.Line2D([0], [0], color='black', lw=4, label='历史数据'),
        plt.Line2D([0], [0], color='red', lw=4, ls='--', label='预测数据')
    ]
    plt.legend(handles=legend_elements, loc='upper left', fontsize=10)

    # 优化布局
    plt.tight_layout()

    # 保存图片
    plot_path = os.path.join(save_dir, f"pred_{symbol.replace('.', '_')}_{STOCK_NAME}_candlestick_min.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"📊 Candlestick chart saved: {plot_path}")


def plot_result(df_hist, df_pred, symbol):
    """
    绘制历史数据和预测结果的可视化图表

    Args:
        df_hist (pd.DataFrame): 历史数据，包含 date 和 close 列
        df_pred (pd.DataFrame): 预测数据，包含 date 和 close 列
        symbol (str): 股票代码

    功能：
        - 绘制历史收盘价（蓝色实线）
        - 绘制预测收盘价（红色虚线）
        - 保存为PNG格式图片
        - 中文支持，显示股票代码和预测信息
    """
    # ---------- 关键配置：指定中文字体 ----------
    plt.rcParams['font.sans-serif'] = ['SimHei']  # 选系统已安装的中文字体（如 SimHei/微软雅黑）
    plt.rcParams['axes.unicode_minus'] = False  # 解决坐标轴负号“-”显示为方框的问题
    # ------------------------------------------
    # ================================
    # 创建图表
    # ================================
    plt.figure(figsize=(12, 6))

    # 绘制历史数据（显示最近100个点）
    hist_display = df_hist.tail(100)
    plt.plot(hist_display["timestamps"], hist_display["close"],
             label="历史数据", color="blue", linewidth=1.5, alpha=0.8)

    # 绘制预测数据
    plt.plot(df_pred["timestamps"], df_pred["close"],
             label="预测数据", color="red", linestyle="--", linewidth=2, alpha=0.9)

    # 添加分界线（历史与预测的分界点）
    last_hist_timestamp = hist_display["timestamps"].iloc[-1]
    last_hist_close = hist_display["close"].iloc[-1]
    plt.axvline(x=last_hist_timestamp, color='gray', linestyle=':', alpha=0.7, label='预测起点')

    # ================================
    # 图表美化
    # ================================
    plt.title(f"Kronos 股票价格预测 - {symbol} {STOCK_NAME} (5分钟线)", fontsize=14, fontweight='bold')
    plt.xlabel("时间", fontsize=12)
    plt.ylabel("收盘价 (元)", fontsize=12)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    # 格式化x轴日期显示
    plt.gcf().autofmt_xdate()  # 自动旋转日期标签

    # ================================
    # 保存图片
    # ================================
    plot_path = os.path.join(save_dir, f"pred_{symbol.replace('.', '_')}_{STOCK_NAME}_chart_min.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"📊 Chart saved: {plot_path}")
    print(f"📈 Prediction stats: Last hist price={last_hist_close:.2f}, "
          f"Pred range=[{df_pred['close'].min():.2f}, {df_pred['close'].max():.2f}]")


def predict_future(symbol):
    """
    执行股票价格预测的主函数

    Args:
        symbol (str): 股票代码

    流程：
        1. 加载预训练的Kronos模型和分词器
        2. 获取和清洗历史股票数据
        3. 准备模型输入数据
        4. 生成未来价格预测
        5. 应用A股涨跌停限制
        6. 保存预测结果和可视化图表
    """
    # ================================
    # 步骤1: 加载预训练模型
    # ================================
    print(f"🚀 Loading Kronos tokenizer:{TOKENIZER_PRETRAINED} model:{MODEL_PRETRAINED} ...")

    # 加载分词器（将连续的OHLCV数据转换为离散tokens）
    print("加载分词器（将连续的OHLCV数据转换为离散tokens）")
    try:
        tokenizer = KronosTokenizer.from_pretrained(TOKENIZER_PRETRAINED)
        print(f"✅ Tokenizer loaded from hub")
    except Exception as e:
        print(f"⚠️ Failed to load tokenizer from hub: {e}")
        print("🔧 Using default tokenizer configuration...")
        # 使用默认配置参数
        tokenizer = KronosTokenizer(
            d_in=6,  # OHLCV + amount
            d_model=256,  # 模型维度
            n_heads=4,  # 注意力头数
            ff_dim=512,  # 前馈网络维度
            n_enc_layers=4,  # 编码器层数
            n_dec_layers=4,  # 解码器层数
            ffn_dropout_p=0.1,  # 前馈网络dropout
            attn_dropout_p=0.1,  # 注意力dropout
            resid_dropout_p=0.1,  # 残差连接dropout
            s1_bits=8,  # 预量化位数
            s2_bits=8,  # 后量化位数
            beta=1.0,  # BSQuantizer参数
            gamma0=1.0,  # BSQuantizer参数
            gamma=1.1,  # BSQuantizer参数
            zeta=1.2,  # BSQuantizer参数
            group_size=4  # BSQuantizer参数
        )

    # 加载主模型（基于Transformer的自回归模型）
    print("加载主模型（基于Transformer的自回归模型）")
    try:
        model = Kronos.from_pretrained(MODEL_PRETRAINED)
        print(f"✅ Model loaded from hub")
    except Exception as e:
        print(f"⚠️ Failed to load model from hub: {e}")
        print("🔧 Using default model configuration...")
        # 使用默认配置参数
        model = Kronos(
            s1_bits=8,  # 预token位数
            s2_bits=8,  # 后token位数
            n_layers=6,  # Transformer层数
            d_model=256,  # 模型维度
            n_heads=4,  # 注意力头数
            ff_dim=512,  # 前馈网络维度
            ffn_dropout_p=0.1,  # 前馈网络dropout
            attn_dropout_p=0.1,  # 注意力dropout
            resid_dropout_p=0.1,  # 残差连接dropout
            token_dropout_p=0.1,  # token dropout
            learn_te=True  # 学习时间嵌入
        )

    # 创建预测器（封装了数据预处理、预测和后处理）
    print("创建预测器（封装了数据预处理、预测和后处理）")
    predictor = KronosPredictor(model, tokenizer, device=DEVICE, max_context=MAX_CONTEXT)
    print(f"✅ Model loaded successfully on {DEVICE}")

    # ================================
    # 步骤2: 获取和处理历史数据
    # ================================
    for code in symbol:
        df = load_data(code)

        # ================================
        # 步骤3: 准备模型输入
        # ================================
        x_df, x_timestamp, y_timestamp = prepare_inputs(df)

        # ================================
        # 步骤4: 生成预测
        # ================================
        print("🔮 Generating predictions ...")
        print(f"📊 Prediction parameters: pred_len={PRED_LEN}, T={T}, top_p={TOP_P}, samples={SAMPLE_COUNT}")

        pred_df = predictor.predict(
            df=x_df,  # 历史OHLCV数据
            x_timestamp=x_timestamp,  # 历史时间戳
            y_timestamp=y_timestamp,  # 预测目标时间戳
            pred_len=PRED_LEN,  # 预测长度
            T=T,  # 温度参数（控制随机性）
            top_p=TOP_P,  # 核采样概率
            sample_count=SAMPLE_COUNT,  # 采样次数
        )

        # 添加预测时间戳列
        pred_df["timestamps"] = y_timestamp.values
        print(f"📈 Raw prediction generated: {len(pred_df)} days")

        # ================================
        # 步骤5: 应用A股涨跌停限制
        # ================================
        last_close = df["close"].iloc[-1]  # 最后一日收盘价作为基准
        if code[0:2] == "30":
            limit_rate = 0.2
        else:
            limit_rate = 0.1
        pred_df = apply_price_limits(pred_df, last_close, limit_rate)

        # ================================
        # 步骤6: 合并历史和预测数据
        # ================================
        df_out = pd.concat([
            df[["timestamps", "open", "high", "low", "close", "volume", "amount"]],  # 历史数据
            pred_df[["timestamps", "open", "high", "low", "close", "volume", "amount"]]  # 预测数据
        ]).reset_index(drop=True)

        # ================================
        # 步骤7: 保存结果
        # ================================
        # 保存CSV文件
        out_file = os.path.join(save_dir, f"pred_{code.replace('.', '_')}_{STOCK_NAME}_data_min.csv")
        df_out.to_csv(out_file, index=False)
        print(f"✅ Prediction completed and saved: {out_file}")
        print(f"📁 Output file size: {os.path.getsize(out_file) / 1024:.1f} KB")

        # 绘制可视化图表
        try:
            plot_result(df, pred_df, code)
            plot_result_candlestick(df, pred_df, code)
        except Exception as e:
            print(f"⚠️ Failed to plot result: {e}")

        # ================================
        # 输出预测摘要
        # ================================
        print("\n" + "=" * 50)
        print("📊 PREDICTION SUMMARY")
        print("=" * 50)
        print(f"📈 Stock: {code}")
        print(f"📅 Historical data: {len(df)} time points ({df['timestamps'].min()} ~ {df['timestamps'].max()})")
        print(f"🔮 Prediction period: {len(pred_df)} time points ({y_timestamp.min()} ~ {y_timestamp.max()})")
        print(f"💰 Last historical close: {last_close:.2f}")
        print(f"📊 Predicted close range: {pred_df['close'].min():.2f} ~ {pred_df['close'].max():.2f}")
        print(f"📈 Predicted change: {((pred_df['close'].iloc[-1] - last_close) / last_close * 100):+.2f}%")
        print("=" * 50)
        with open(report_file, "a", encoding="utf-8") as f:
            f.write(f"{code},{STOCK_NAME}_min,{last_close:.2f},{pred_df['close'].max():.2f},{((pred_df['close'].iloc[-1] - last_close) / last_close * 100):+.2f},{len(pred_df)}\n")


def read_csv_preserve_leading_zeros(file_path):
    """
    读取 CSV 并保留 symbol 列的前导零
    """
    # 方法1.1：指定 dtype 参数，强制 symbol 列为字符串
    df = pd.read_csv(file_path, dtype={'symbol': str})
    for row in df.itertuples(index=False):
        row_dict = {
            'symbol': row.symbol,  # 现在会保留原始字符串格式
            'lookback_days': int(row.lookback_days),
            'pred_days': int(row.pred_days)
        }
        yield row_dict


# ================================
# 模型和预测参数配置
# ================================
TOKENIZER_PRETRAINED = "NeoQuasar/Kronos-Tokenizer-base"  # 分词器预训练模型路径
MODEL_PRETRAINED = "NeoQuasar/Kronos-base"  # 主模型预训练模型路径
DEVICE = "cpu"  # 计算设备: "cpu" 或 "cuda:0"
MAX_CONTEXT = 512  # 模型最大上下文长度（token数量）
LOOKBACK = 240  # 历史数据回看时间点数量（5分钟K线）
PRED_LEN = 24  # 预测未来时间点数量（5分钟K线，共10小时）
LOOKBACK_DAYS = 5  # 获取多少天的历史数据
T = 0.1  # 温度参数，控制预测随机性（越高越随机）
TOP_P = 0.1  # 核采样概率，控制词汇选择范围
SAMPLE_COUNT = 5  # 采样次数，多次采样结果取平均提高稳定性

if __name__ == "__main__":
    code_list = ["300346"]
    parser = argparse.ArgumentParser(
        description="Kronos A股预测工具 - 基于深度学习的股票价格预测",
        epilog="""
                使用示例:
                  python prediction_cn_markets_day.py --symbol 000001    # 预测上证指数
                  python prediction_cn_markets_day.py --symbol 002594    # 预测比亚迪
                  python prediction_cn_markets_day.py --symbol 000858   # 预测五粮液
                """,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument(
        "--symbol",
        type=str,
        default=code_list,
        help="股票代码 (例如: 000001=上证指数, 002594=比亚迪, 000858=五粮液)"
    )

    args = parser.parse_args()

    # ================================
    # 执行预测
    # ================================
    print("🎯 Kronos 股票价格预测工具启动")
    print(f"📋 目标股票: {args.symbol}")
    print(f"🕐 执行时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    try:
        predict_future(symbol=args.symbol)
        print("\n🎉 预测任务完成！")
    except KeyboardInterrupt:
        print("\n⚠️ 用户中断程序执行")
    except Exception as e:
        print(f"\n❌ 预测过程中发生错误: {e}")
        sys.exit(1)

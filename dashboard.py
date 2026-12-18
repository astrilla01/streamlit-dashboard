import streamlit as st
import pandas as pd
import akshare as ak
from datetime import date

import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(layout="wide")


# ==================== 数据获取函数 ====================
@st.cache_data(ttl=60)
def fetch_realtime_gold():
    df = ak.spot_realtime_sge(symbol="Au99.99")
    df = df[["时间", "现价", "更新时间"]].copy()
    df["时间"] = pd.to_datetime(df["时间"], format="%H:%M:%S").dt.time
    df["现价"] = pd.to_numeric(df["现价"], errors="coerce")
    df = df.dropna(subset=["现价"]).sort_values("时间").reset_index(drop=True)
    return df


@st.cache_data(ttl="1d")
def fetch_gold_hist():
    df_hist = ak.spot_sge_report_js()
    hist = df_hist[df_hist["商品"] == "Au99.99"].copy()
    hist["日期"] = pd.to_datetime(hist["日期"])
    hist = hist[["日期", "收盘价", "成交量"]]
    hist = hist.dropna(subset=["收盘价", "成交量"]).sort_values("日期").reset_index(drop=True)

    df_latest = ak.spot_hist_sge(symbol="Au99.99")
    latest = df_latest[["date", "close"]].rename(
        columns={"date": "日期", "close": "收盘价"}
    )
    latest["日期"] = pd.to_datetime(latest["日期"])
    latest = latest.sort_values("日期").reset_index(drop=True)

    merged = latest.merge(hist[["日期", "成交量"]], on="日期", how="left")
    merged = merged.sort_values("日期").reset_index(drop=True)
    return merged


@st.cache_data(ttl=60)
def fetch_aluminum_realtime():
    try:
        df = ak.futures_zh_realtime_sina(symbol="铝")
        if df.empty:
            return None, None, None
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
        df = df.dropna(subset=["trade", "volume"])
        if df.empty:
            return None, None, None
        main = df.loc[df["volume"].idxmax()]
        return float(main["trade"]), int(main["volume"]), float(main.get("changepercent", 0))
    except Exception:
        return None, None, None


@st.cache_data(ttl="1d")
def fetch_aluminum_hist():
    df = ak.futures_zh_daily_sina(symbol="AL0")
    df["date"] = pd.to_datetime(df["date"])
    df = df[["date", "close", "volume"]].dropna()
    df = df.sort_values("date").reset_index(drop=True)
    return df


@st.cache_data(ttl="1d")
def fetch_hs300_data():
    df = ak.index_zh_daily_sina(symbol="sh000300")
    df["date"] = pd.to_datetime(df["date"])
    df = df[["date", "close", "volume"]].dropna()
    df = df.sort_values("date").reset_index(drop=True)
    return df


@st.cache_data(ttl=60)
def fetch_hs300_realtime():
    try:
        df = ak.index_zh_spot_sina()
        row = df[df["代码"] == "sh000300"]
        if row.empty:
            return None, None
        return float(row["最新价"].iloc[0]), row["涨跌幅"].iloc[0]
    except Exception:
        return None, None


@st.cache_data(ttl="1d")
def fetch_ndx_hist():
    df = ak.index_us_daily_sina(symbol=".NDX")
    df["date"] = pd.to_datetime(df["date"])
    df = df[["date", "close", "volume"]].dropna()
    df = df.sort_values("date").reset_index(drop=True)
    return df


@st.cache_data(ttl=60)
def fetch_ndx_realtime():
    try:
        df = ak.index_global_spot_em()
        row = df[df["代码"] == "NDX"]
        if row.empty:
            return None, None
        return float(row["最新价"].iloc[0]), float(row["涨跌幅"].iloc[0])
    except Exception:
        return None, None


# ==================== 通用绘图函数 ====================
def plot_dual_axis(df, date_col, price_col, vol_col, title, price_label, vol_label):
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(x=df[date_col], y=df[price_col], name="收盘价",
                   mode="lines", line=dict(color="blue")),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=df[date_col], y=df[vol_col], name="成交量",
                   mode="lines", line=dict(color="red", dash="dot")),
        secondary_y=True,
    )
    fig.update_layout(
        title=title,
        xaxis_title="日期",
        xaxis=dict(type="date"),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_yaxes(title_text=price_label, secondary_y=False)
    fig.update_yaxes(title_text=vol_label, secondary_y=True)
    return fig


def render_asset_block(prefix, hist_df, date_col, price_col, vol_col,
                       title, price_label, vol_label, default_start):
    """渲染一个资产的日期选择 + 双轴图"""
    min_date = hist_df[date_col].min().date()
    max_date = hist_df[date_col].max().date()
    c1, c2 = st.columns(2)
    with c1:
        start = st.date_input(
            f"{prefix}起始日期",
            value=max(min_date, default_start),
            min_value=min_date, max_value=max_date,
            key=f"{prefix}_start",
        )
    with c2:
        end = st.date_input(
            f"{prefix}结束日期",
            value=max_date,
            min_value=min_date, max_value=max_date,
            key=f"{prefix}_end",
        )
    if start > end:
        st.error(f"{prefix}起始日期不能晚于结束日期")
        return
    plot_df = hist_df[
        (hist_df[date_col] >= pd.Timestamp(start)) &
        (hist_df[date_col] <= pd.Timestamp(end))
    ].copy()
    fig = plot_dual_axis(plot_df, date_col, price_col, vol_col,
                         title, price_label, vol_label)
    st.plotly_chart(fig, width="stretch")

# ==================== 第一行：左黄金 / 右沪铝 ====================
row1_left, row1_right = st.columns(2, gap="medium")

with row1_left:
    st.subheader("Au99.99")
    rt_df = fetch_realtime_gold()
    if rt_df.empty:
        st.warning("当前无实时行情数据（可能为非交易时段）")
        latest_price, latest_time = None, "—"
    else:
        latest_price = rt_df["现价"].iloc[-1]
        latest_time = rt_df["更新时间"].iloc[-1]
    st.metric(
        label="Au99.99 最新现价（元/克）",
        value=f"{latest_price:.2f}" if latest_price is not None else "—",
        delta=None,
    )
    st.caption(f"数据更新时间：{latest_time}")

    merged = fetch_gold_hist()
    if merged.empty:
        st.error("未获取到黄金数据")
    else:
        render_asset_block("黄金", merged, "日期", "收盘价", "成交量",
                           "Au99.99 价格与成交量双轴图", "收盘价 (元/克)", "成交量",
                           date(2026, 6, 1))

with row1_right:
    st.subheader("沪铝（主力连续）")
    al_price, al_vol, al_chg = fetch_aluminum_realtime()
    st.metric(
        label="沪铝最新价（元/吨）",
        value=f"{al_price:.0f}" if al_price is not None else "—",
        delta=f"{al_chg:.2f}%" if al_chg is not None else None,
    )
    st.caption(f"实时成交量：{al_vol:,}" if al_vol is not None else "实时数据暂不可用")

    al_hist = fetch_aluminum_hist()
    if al_hist.empty:
        st.error("未获取到沪铝历史数据")
    else:
        render_asset_block("沪铝", al_hist, "date", "close", "volume",
                           "沪铝 价格与成交量双轴图", "收盘价 (元/吨)", "成交量 (手)",
                           date(2026, 6, 1))

st.divider()

# ==================== 第二行：左沪深300 / 右纳斯达克100 ====================
row2_left, row2_right = st.columns(2, gap="medium")

with row2_left:
    st.subheader("沪深300")
    hs_price, hs_change = fetch_hs300_realtime()
    st.metric(
        label="沪深300 最新指数",
        value=f"{hs_price:.2f}" if hs_price is not None else "—",
        delta=f"{hs_change}%" if hs_change is not None else None,
    )
    st.caption(" ")

    hs300 = fetch_hs300_data()
    if hs300.empty:
        st.error("未获取到沪深300数据")
    else:
        render_asset_block("沪深300", hs300, "date", "close", "volume",
                           "沪深300 指数与成交量双轴图", "收盘价 (点)", "成交量",
                           date(2026, 6, 1))

with row2_right:
    st.subheader("纳斯达克100")
    ndx_price, ndx_chg = fetch_ndx_realtime()
    st.metric(
        label="纳斯达克100 最新指数",
        value=f"{ndx_price:.2f}" if ndx_price is not None else "—",
        delta=f"{ndx_chg:.2f}%" if ndx_chg is not None else None,
    )
    st.caption("实时行情可能延迟")

    ndx_hist = fetch_ndx_hist()
    if ndx_hist.empty:
        st.error("未获取到纳斯达克100历史数据")
    else:
        render_asset_block("纳指", ndx_hist, "date", "close", "volume",
                           "纳斯达克100 指数与成交量双轴图", "收盘价 (点)", "成交量",
                           date(2026, 6, 1))

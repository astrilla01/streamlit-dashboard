import streamlit as st
import pandas as pd
import akshare as ak
from datetime import date

import plotly.graph_objects as go
from plotly.subplots import make_subplots

# 宽屏布局，让左右并排更明显
st.set_page_config(layout="wide")


@st.cache_data(ttl=60)
def fetch_realtime_gold():
    """拉取 Au99.99 当日分时实时价格。"""
    df = ak.spot_realtime_sge(symbol="Au99.99")
    df = df[["时间", "现价", "更新时间"]].copy()
    df["时间"] = pd.to_datetime(df["时间"], format="%H:%M:%S").dt.time
    df["现价"] = pd.to_numeric(df["现价"], errors="coerce")
    df = df.dropna(subset=["现价"]).sort_values("时间").reset_index(drop=True)
    return df


@st.cache_data(ttl="1d")
def fetch_gold_hist():
    """拉取并合并全量 Au99.99 数据，返回完整 DataFrame。"""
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


@st.cache_data(ttl="1d")
def fetch_hs300_data():
    """拉取沪深300历史日线数据。"""
    df = ak.index_zh_daily_sina(symbol="sh000300")
    df["date"] = pd.to_datetime(df["date"])
    df = df[["date", "close", "volume"]].dropna()
    df = df.sort_values("date").reset_index(drop=True)
    return df


@st.cache_data(ttl=60)
def fetch_hs300_realtime():
    """拉取沪深300实时行情（新浪源），返回 (最新价, 涨跌幅)。"""
    try:
        df = ak.index_zh_spot_sina()
        row = df[df["代码"] == "sh000300"]
        if row.empty:
            return None, None
        latest_price = float(row["最新价"].iloc[0])
        latest_change = row["涨跌幅"].iloc[0]
        return latest_price, latest_change
    except Exception:
        return None, None


# ============ 最外层两列，平级 ============
left_col, right_col = st.columns(2, gap="medium")

# ---------- 左列：黄金 ----------
with left_col:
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
        st.error("未获取到数据")
        st.stop()

    min_date = merged["日期"].min().date()
    max_date = merged["日期"].max().date()

    c1, c2 = st.columns(2)
    with c1:
        start_time = st.date_input(
            "起始日期",
            value=max(min_date, date(2025, 6, 1)),
            min_value=min_date,
            max_value=max_date,
            key="gold_start",
        )
    with c2:
        end_time = st.date_input(
            "结束日期",
            value=max_date,
            min_value=min_date,
            max_value=max_date,
            key="gold_end",
        )

    if start_time > end_time:
        st.error("起始日期不能晚于结束日期")
        st.stop()

    plot_df = merged[
        (merged["日期"] >= pd.Timestamp(start_time)) &
        (merged["日期"] <= pd.Timestamp(end_time))
    ].copy()

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(x=plot_df["日期"], y=plot_df["收盘价"], name="收盘价",
                   mode="lines", line=dict(color="blue")),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=plot_df["日期"], y=plot_df["成交量"], name="成交量",
                   mode="lines", line=dict(color="red", dash="dot")),
        secondary_y=True,
    )
    fig.update_layout(
        title="Au99.99 价格与成交量双轴图",
        xaxis_title="日期",
        xaxis=dict(type="date"),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_yaxes(title_text="收盘价 (元/克)", secondary_y=False)
    fig.update_yaxes(title_text="成交量", secondary_y=True)

    st.plotly_chart(fig, use_container_width=True)


# ---------- 右列：沪深300 ----------
with right_col:
    st.subheader("沪深300")

    hs_price, hs_change = fetch_hs300_realtime()

    st.metric(
        label="沪深300 最新指数",
        value=f"{hs_price:.2f}" if hs_price is not None else "—",
        delta=f"{hs_change}%" if hs_change is not None else None,
    )

    hs300 = fetch_hs300_data()

    h1, h2 = st.columns(2)
    with h1:
        hs_start = st.date_input(
            "沪深300起始日期",
            value=max(hs300["date"].min().date(), date(2025, 6, 1)),
            min_value=hs300["date"].min().date(),
            max_value=hs300["date"].max().date(),
            key="hs300_start",
        )
    with h2:
        hs_end = st.date_input(
            "沪深300结束日期",
            value=hs300["date"].max().date(),
            min_value=hs300["date"].min().date(),
            max_value=hs300["date"].max().date(),
            key="hs300_end",
        )

    hs_plot = hs300[
        (hs300["date"] >= pd.Timestamp(hs_start)) &
        (hs300["date"] <= pd.Timestamp(hs_end))
    ].copy()

    fig_hs = make_subplots(specs=[[{"secondary_y": True}]])
    fig_hs.add_trace(
        go.Scatter(x=hs_plot["date"], y=hs_plot["close"], name="收盘价",
                   mode="lines", line=dict(color="blue")),
        secondary_y=False,
    )
    fig_hs.add_trace(
        go.Scatter(x=hs_plot["date"], y=hs_plot["volume"], name="成交量",
                   mode="lines", line=dict(color="red", dash="dot")),
        secondary_y=True,
    )
    fig_hs.update_layout(
        title="沪深300 指数与成交量双轴图",
        xaxis_title="日期",
        xaxis=dict(type="date"),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig_hs.update_yaxes(title_text="收盘价 (点)", secondary_y=False)
    fig_hs.update_yaxes(title_text="成交量", secondary_y=True)

    st.plotly_chart(fig_hs, use_container_width=True)

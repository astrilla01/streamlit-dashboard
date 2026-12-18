import streamlit as st
import pandas as pd
import akshare as ak
from datetime import date

import plotly.graph_objects as go
from plotly.subplots import make_subplots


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


# ==================== 页面布局 ====================
# 创建两列：左列放两个图表（上下排列），右列留空可扩展
left_col, right_col = st.columns([2, 1])

with left_col:
    # ---------- 黄金实时行情 ----------
    rt_df = fetch_realtime_gold()

    if rt_df.empty:
        st.warning("当前无实时行情数据（可能为非交易时段）")
        latest_price = None
        latest_time = "—"
    else:
        latest_price = rt_df["现价"].iloc[-1]
        latest_time = rt_df["更新时间"].iloc[-1]

    st.metric(
        label="Au99.99 最新现价（元/克）",
        value=f"{latest_price:.2f}" if latest_price is not None else "—",
        delta=None,
    )
    st.caption(f"数据更新时间：{latest_time}")

    # ---------- 黄金历史双轴图 ----------
    merged = fetch_gold_hist()

    if merged.empty:
        st.error("未获取到数据")
        st.stop()

    min_date = merged["日期"].min().date()
    max_date = merged["日期"].max().date()

    col1, col2 = st.columns(2)
    with col1:
        start_time = st.date_input(
            "起始日期",
            value=max(min_date, date(2025, 6, 1)),
            min_value=min_date,
            max_value=max_date,
            key="gold_start",
        )
    with col2:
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
        go.Scatter(
            x=plot_df["日期"],
            y=plot_df["收盘价"],
            name="收盘价",
            mode="lines",
            line=dict(color="blue"),
        ),
        secondary_y=False,
    )

    fig.add_trace(
        go.Scatter(
            x=plot_df["日期"],
            y=plot_df["成交量"],
            name="成交量",
            mode="lines",
            line=dict(color="red", dash="dot"),
        ),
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

    st.plotly_chart(fig, width="stretch")

    # ---------- 沪深300 指数双轴图（仍在 left_col 内 → 与黄金图同列上下排列） ----------
    hs300 = fetch_hs300_data()

    hs_col1, hs_col2 = st.columns(2)
    with hs_col1:
        hs_start = st.date_input(
            "沪深300起始日期",
            value=max(hs300["date"].min().date(), date(2025, 6, 1)),
            min_value=hs300["date"].min().date(),
            max_value=hs300["date"].max().date(),
            key="hs300_start",
        )
    with hs_col2:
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
        go.Scatter(
            x=hs_plot["date"],
            y=hs_plot["close"],
            name="收盘价",
            mode="lines",
            line=dict(color="blue"),
        ),
        secondary_y=False,
    )
    fig_hs.add_trace(
        go.Scatter(
            x=hs_plot["date"],
            y=hs_plot["volume"],
            name="成交量",
            mode="lines",
            line=dict(color="red", dash="dot"),
        ),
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

    st.plotly_chart(fig_hs, width="stretch")

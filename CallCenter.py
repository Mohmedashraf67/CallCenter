import sys
import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import io
import time


# ══════════════════════════════════════════════════════════════════════════════
# PORTABLE PATH HELPER
# ══════════════════════════════════════════════════════════════════════════════
def resource_path(relative_path: str) -> str:
    if getattr(sys, "frozen", False):
        base = sys._MEIPASS
    else:
        base = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base, relative_path)


def user_data_dir() -> str:
    if getattr(sys, "frozen", False):
        exe_dir = os.path.dirname(sys.executable)
    else:
        exe_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(exe_dir, "callcenter_data")
    os.makedirs(data_dir, exist_ok=True)
    return data_dir


# ══════════════════════════════════════════════════════════════════════════════
# REQUIRED COLUMNS & VALIDATION
# ══════════════════════════════════════════════════════════════════════════════
REQUIRED_COLUMNS = [
    "Date", "Hour", "Agent", "Team", "Channel",
    "Call_Type", "Issue_Category", "Total_Calls",
    "Answered_Calls", "Missed_Calls", "Abandoned_Calls",
    "Avg_Handle_Time", "Avg_Wait_Time", "Avg_Talk_Time",
    "After_Call_Work", "Hold_Time",
    "First_Call_Resolution", "Escalated_Calls",
    "CSAT_Score", "NPS_Score",
    "Service_Level_Target", "Calls_Within_SLA",
]


def validate_dataframe(df):
    errors, warnings = [], []
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        errors.append(f"Missing columns: {', '.join(missing)}")
    if "Date" in df.columns:
        try:
            df["Date"] = pd.to_datetime(df["Date"])
        except Exception:
            errors.append("Column 'Date' cannot be parsed as date.")
    nulls = df.isnull().sum()
    for col, cnt in nulls[nulls > len(df) * 0.2].items():
        warnings.append(
            f"Column '{col}' has {cnt} missing values ({cnt/len(df)*100:.1f}%)"
        )
    return errors, warnings


# ══════════════════════════════════════════════════════════════════════════════
# METRICS COMPUTATION
# ══════════════════════════════════════════════════════════════════════════════
def compute_metrics(df):
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])

    if "Abandon_Rate" not in df.columns:
        df["Abandon_Rate"] = (
            df["Abandoned_Calls"] / df["Total_Calls"] * 100
        ).clip(0, 100).fillna(0)

    if "Answer_Rate" not in df.columns:
        df["Answer_Rate"] = (
            df["Answered_Calls"] / df["Total_Calls"] * 100
        ).clip(0, 100).fillna(0)

    if "FCR_Rate" not in df.columns:
        df["FCR_Rate"] = (
            df["First_Call_Resolution"] / df["Answered_Calls"] * 100
        ).clip(0, 100).fillna(0)

    if "Escalation_Rate" not in df.columns:
        df["Escalation_Rate"] = (
            df["Escalated_Calls"] / df["Answered_Calls"] * 100
        ).clip(0, 100).fillna(0)

    if "SLA_Rate" not in df.columns:
        df["SLA_Rate"] = (
            df["Calls_Within_SLA"] / df["Total_Calls"] * 100
        ).clip(0, 100).fillna(0)

    if "Agent_Utilization" not in df.columns:
        df["Agent_Utilization"] = (
            (df["Avg_Talk_Time"] + df["After_Call_Work"]) /
            df["Avg_Handle_Time"] * 100
        ).clip(0, 100).fillna(0)

    return df


def get_top_kpis(df):
    return {
        "total_calls":        int(df["Total_Calls"].sum()),
        "answered_calls":     int(df["Answered_Calls"].sum()),
        "missed_calls":       int(df["Missed_Calls"].sum()),
        "abandoned_calls":    int(df["Abandoned_Calls"].sum()),
        "abandon_rate":       round(df["Abandon_Rate"].mean(), 1),
        "answer_rate":        round(df["Answer_Rate"].mean(), 1),
        "avg_handle_time":    round(df["Avg_Handle_Time"].mean(), 1),
        "avg_wait_time":      round(df["Avg_Wait_Time"].mean(), 1),
        "avg_talk_time":      round(df["Avg_Talk_Time"].mean(), 1),
        "after_call_work":    round(df["After_Call_Work"].mean(), 1),
        "fcr_rate":           round(df["FCR_Rate"].mean(), 1),
        "csat_score":         round(df["CSAT_Score"].mean(), 2),
        "nps_score":          round(df["NPS_Score"].mean(), 1),
        "escalation_rate":    round(df["Escalation_Rate"].mean(), 1),
        "sla_rate":           round(df["SLA_Rate"].mean(), 1),
        "agent_utilization":  round(df["Agent_Utilization"].mean(), 1),
    }


def get_auto_insights(df):
    insights = []
    kpis = get_top_kpis(df)

    # Abandon Rate
    if kpis["abandon_rate"] > 8:
        insights.append({"type": "danger",  "icon": "🔴",
                          "text": f"Abandon rate is {kpis['abandon_rate']}% — above the 8% critical threshold. Immediate action needed."})
    elif kpis["abandon_rate"] > 5:
        insights.append({"type": "warning", "icon": "🟡",
                          "text": f"Abandon rate at {kpis['abandon_rate']}% — monitor closely. Target is below 5%."})
    else:
        insights.append({"type": "success", "icon": "🟢",
                          "text": f"Abandon rate is {kpis['abandon_rate']}% — within acceptable range (< 5%). Well done!"})

    # FCR
    if kpis["fcr_rate"] < 70:
        insights.append({"type": "danger",  "icon": "📞",
                          "text": f"First Call Resolution is {kpis['fcr_rate']}% — well below the 75% industry benchmark."})
    elif kpis["fcr_rate"] >= 85:
        insights.append({"type": "success", "icon": "✅",
                          "text": f"FCR at {kpis['fcr_rate']}% — exceeding the 85% world-class benchmark!"})

    # Peak hour
    if "Hour" in df.columns:
        peak_hour = df.groupby("Hour")["Total_Calls"].sum().idxmax()
        insights.append({"type": "info", "icon": "⏰",
                          "text": f"Peak call volume detected at {peak_hour}:00 — consider scheduling more agents during this window."})

    # Worst agent AHT
    if "Agent" in df.columns:
        worst_agent = df.groupby("Agent")["Avg_Handle_Time"].mean().idxmax()
        worst_aht   = df.groupby("Agent")["Avg_Handle_Time"].mean().max()
        insights.append({"type": "warning", "icon": "⚙️",
                          "text": f"Agent {worst_agent} has the highest handle time at {worst_aht:.1f} min — may benefit from coaching."})

    # CSAT
    if kpis["csat_score"] < 3.5:
        insights.append({"type": "danger",  "icon": "😞",
                          "text": f"CSAT score is {kpis['csat_score']}/5 — customers are dissatisfied. Review top complaint categories."})
    elif kpis["csat_score"] >= 4.5:
        insights.append({"type": "success", "icon": "😊",
                          "text": f"Excellent CSAT of {kpis['csat_score']}/5 — customers are highly satisfied!"})

    # SLA
    if kpis["sla_rate"] < 80:
        insights.append({"type": "danger",  "icon": "🚨",
                          "text": f"Service level is {kpis['sla_rate']}% — only {kpis['sla_rate']}% of calls answered within SLA target."})

    # Wait time
    if kpis["avg_wait_time"] > 3:
        insights.append({"type": "warning", "icon": "⏱️",
                          "text": f"Average wait time is {kpis['avg_wait_time']} min — exceeds the 3-minute best practice threshold."})

    # Trend check
    if len(df["Date"].unique()) > 7:
        recent   = df[df["Date"] >= df["Date"].max() - pd.Timedelta(days=7)]["Abandon_Rate"].mean()
        previous = df[df["Date"] <  df["Date"].max() - pd.Timedelta(days=7)]["Abandon_Rate"].mean()
        delta = recent - previous
        if abs(delta) > 1:
            d = "increased" if delta > 0 else "decreased"
            insights.append({
                "type": "warning" if delta > 0 else "success",
                "icon": "📈" if delta > 0 else "📉",
                "text": f"Abandon rate {d} by {abs(delta):.1f}% in the last 7 days vs prior period."
            })

    return insights


# ══════════════════════════════════════════════════════════════════════════════
# COLOR PALETTES
# ══════════════════════════════════════════════════════════════════════════════
PALETTES = {
    "Command Blue": {
        "primary": "#1D4ED8", "secondary": "#3B82F6", "accent": "#06B6D4",
        "success": "#10B981", "warning": "#F59E0B", "danger": "#EF4444",
        "bg": "#F0F4FF", "card": "#FFFFFF", "text": "#0F172A",
        "chart": ["#1D4ED8","#3B82F6","#06B6D4","#10B981","#F59E0B","#EF4444","#8B5CF6","#EC4899"],
    },
    "Midnight Pro": {
        "primary": "#6366F1", "secondary": "#818CF8", "accent": "#22D3EE",
        "success": "#34D399", "warning": "#FCD34D", "danger": "#F87171",
        "bg": "#0F172A", "card": "#1E293B", "text": "#F1F5F9",
        "chart": ["#6366F1","#22D3EE","#34D399","#FCD34D","#F87171","#A78BFA","#F472B6","#FB923C"],
    },
    "Signal Green": {
        "primary": "#059669", "secondary": "#10B981", "accent": "#34D399",
        "success": "#22C55E", "warning": "#F59E0B", "danger": "#EF4444",
        "bg": "#F0FDF4", "card": "#FFFFFF", "text": "#064E3B",
        "chart": ["#059669","#10B981","#0EA5E9","#F59E0B","#EF4444","#8B5CF6","#EC4899","#F97316"],
    },
    "Executive Gray": {
        "primary": "#334155", "secondary": "#64748B", "accent": "#3B82F6",
        "success": "#10B981", "warning": "#F59E0B", "danger": "#EF4444",
        "bg": "#F8FAFC", "card": "#FFFFFF", "text": "#0F172A",
        "chart": ["#334155","#64748B","#3B82F6","#10B981","#F59E0B","#EF4444","#8B5CF6","#06B6D4"],
    },
    "Coral Orange": {
        "primary": "#EA580C", "secondary": "#F97316", "accent": "#FB923C",
        "success": "#10B981", "warning": "#FCD34D", "danger": "#EF4444",
        "bg": "#FFF7ED", "card": "#FFFFFF", "text": "#1C1917",
        "chart": ["#EA580C","#F97316","#EAB308","#10B981","#3B82F6","#8B5CF6","#EF4444","#EC4899"],
    },
    "Violet Tech": {
        "primary": "#7C3AED", "secondary": "#8B5CF6", "accent": "#A78BFA",
        "success": "#10B981", "warning": "#F59E0B", "danger": "#EF4444",
        "bg": "#FAF5FF", "card": "#FFFFFF", "text": "#1E1B4B",
        "chart": ["#7C3AED","#8B5CF6","#06B6D4","#10B981","#F59E0B","#EF4444","#EC4899","#F97316"],
    },
}

T = "plotly_white"
T_DARK = "plotly_dark"


def c(pal):
    return PALETTES.get(pal, PALETTES["Command Blue"])


def is_dark(pal):
    return pal == "Midnight Pro"


def get_template(pal):
    return T_DARK if is_dark(pal) else T


# ══════════════════════════════════════════════════════════════════════════════
# CHARTS
# ══════════════════════════════════════════════════════════════════════════════
def kpi_gauge(value, title, pal, max_val=100, target=None, suffix="%"):
    col = c(pal)
    if value < 50:
        bar_color = col["danger"]
    elif value < 75:
        bar_color = col["warning"]
    else:
        bar_color = col["success"]

    steps = [
        {"range": [0, max_val * 0.5], "color": "#FEE2E2"},
        {"range": [max_val * 0.5, max_val * 0.75], "color": "#FEF3C7"},
        {"range": [max_val * 0.75, max_val], "color": "#D1FAE5"},
    ]
    threshold_val = target or (max_val * 0.85)

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=value,
        delta={"reference": threshold_val, "valueformat": ".1f", "suffix": suffix},
        title={"text": title, "font": {"size": 13}},
        gauge={
            "axis": {"range": [0, max_val]},
            "bar": {"color": bar_color, "thickness": 0.3},
            "steps": steps,
            "threshold": {
                "line": {"color": "#6B7280", "width": 2},
                "thickness": 0.75,
                "value": threshold_val,
            },
        },
        number={"suffix": suffix, "valueformat": ".1f"},
    ))
    fig.update_layout(
        height=220,
        margin=dict(t=40, b=10, l=20, r=20),
        template=get_template(pal),
        paper_bgcolor="rgba(0,0,0,0)" if is_dark(pal) else "#FFFFFF",
    )
    return fig


def hex_to_rgba(hex_color, alpha=0.08):
    """Convert hex color string to rgba() string safe for Plotly."""
    hex_color = hex_color.lstrip("#")
    r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def call_volume_trend(df, pal):
    daily = df.groupby("Date").agg(
        Total=("Total_Calls", "sum"),
        Answered=("Answered_Calls", "sum"),
        Missed=("Missed_Calls", "sum"),
        Abandoned=("Abandoned_Calls", "sum"),
    ).reset_index()
    fig = go.Figure()
    colors = c(pal)["chart"]
    for i, (col_name, color) in enumerate(zip(
        ["Total", "Answered", "Missed", "Abandoned"], colors[:4]
    )):
        width = 2.5 if col_name == "Total" else 1.5
        fig.add_trace(go.Scatter(
            x=daily["Date"], y=daily[col_name], name=col_name,
            line=dict(color=color, width=width), mode="lines",
            fill="tozeroy" if col_name == "Total" else None,
            fillcolor=hex_to_rgba(color, 0.08) if col_name == "Total" else None,
        ))
    fig.update_layout(
        title="Call Volume Trend",
        template=get_template(pal), height=320,
        legend=dict(orientation="h", y=-0.2),
    )
    return fig


def calls_by_hour_heatmap(df, pal):
    if "Hour" not in df.columns or "Date" not in df.columns:
        return go.Figure()
    df2 = df.copy()
    df2["DayOfWeek"] = pd.to_datetime(df2["Date"]).dt.day_name()
    order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    pivot = df2.pivot_table(values="Total_Calls", index="DayOfWeek", columns="Hour", aggfunc="sum")
    pivot = pivot.reindex([d for d in order if d in pivot.index])
    fig = px.imshow(
        pivot, text_auto=True, aspect="auto",
        color_continuous_scale=["#DBEAFE", c(pal)["primary"]],
        title="Call Volume Heatmap (Day × Hour)",
    )
    fig.update_layout(template=get_template(pal), height=320)
    return fig


def calls_by_hour(df, pal):
    hourly = df.groupby("Hour")["Total_Calls"].sum().reset_index()
    peak = hourly.loc[hourly["Total_Calls"].idxmax(), "Hour"]
    hourly["Color"] = hourly["Hour"].apply(
        lambda h: c(pal)["danger"] if h == peak else c(pal)["primary"]
    )
    fig = go.Figure(go.Bar(
        x=hourly["Hour"], y=hourly["Total_Calls"],
        marker_color=hourly["Color"],
        text=hourly["Total_Calls"], textposition="outside",
    ))
    fig.update_layout(
        title=f"Calls by Hour (Peak: {peak}:00)",
        template=get_template(pal), height=300,
        xaxis_title="Hour of Day",
    )
    return fig


def abandon_rate_trend(df, pal):
    daily = df.groupby("Date")[["Abandon_Rate", "Answer_Rate"]].mean().reset_index()
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(
        x=daily["Date"], y=daily["Abandon_Rate"], name="Abandon Rate %",
        marker_color=c(pal)["danger"], opacity=0.7,
    ), secondary_y=False)
    fig.add_trace(go.Scatter(
        x=daily["Date"], y=daily["Answer_Rate"], name="Answer Rate %",
        line=dict(color=c(pal)["success"], width=2), mode="lines",
    ), secondary_y=True)
    fig.add_hline(y=5, line_dash="dash", line_color=c(pal)["warning"],
                  annotation_text="5% target", secondary_y=False)
    fig.update_layout(
        title="Abandon Rate vs Answer Rate",
        template=get_template(pal), height=300,
        legend=dict(orientation="h", y=-0.25),
    )
    fig.update_yaxes(ticksuffix="%", secondary_y=False)
    fig.update_yaxes(ticksuffix="%", secondary_y=True)
    return fig


def wait_time_trend(df, pal):
    daily = df.groupby("Date")[["Avg_Wait_Time", "Avg_Handle_Time", "Avg_Talk_Time"]].mean().reset_index()
    fig = go.Figure()
    for col_name, color in zip(
        ["Avg_Wait_Time", "Avg_Handle_Time", "Avg_Talk_Time"],
        c(pal)["chart"][:3],
    ):
        fig.add_trace(go.Scatter(
            x=daily["Date"], y=daily[col_name],
            name=col_name.replace("_", " "),
            line=dict(color=color, width=2), mode="lines",
        ))
    fig.add_hline(y=3, line_dash="dash", line_color=c(pal)["warning"],
                  annotation_text="3 min target")
    fig.update_layout(
        title="Handle / Wait / Talk Time Trend (min)",
        template=get_template(pal), height=300,
        legend=dict(orientation="h", y=-0.25),
    )
    return fig


def agent_ranking(df, pal, top_n=10):
    md = df.groupby("Agent").agg(
        Calls=("Total_Calls", "sum"),
        AHT=("Avg_Handle_Time", "mean"),
        FCR=("FCR_Rate", "mean"),
        CSAT=("CSAT_Score", "mean"),
    ).reset_index()
    md["Score"] = (
        md["FCR"] * 0.4 + md["CSAT"] / 5 * 100 * 0.4 +
        (1 - md["AHT"] / md["AHT"].max()) * 100 * 0.2
    ).round(1)
    md = md.sort_values("Score", ascending=False).head(top_n)
    md["Color"] = [c(pal)["success"] if i < 3 else (c(pal)["warning"] if i < 7 else c(pal)["danger"])
                   for i in range(len(md))]
    fig = go.Figure(go.Bar(
        x=md["Score"], y=md["Agent"], orientation="h",
        marker_color=md["Color"],
        text=md["Score"].apply(lambda x: f"{x:.1f}"), textposition="outside",
    ))
    fig.update_layout(
        title="Agent Performance Score Ranking",
        template=get_template(pal), height=max(300, len(md) * 35),
        xaxis=dict(range=[0, 110]),
    )
    return fig


def agent_aht_chart(df, pal):
    md = df.groupby("Agent")["Avg_Handle_Time"].mean().reset_index().sort_values("Avg_Handle_Time", ascending=False)
    avg = md["Avg_Handle_Time"].mean()
    md["Color"] = md["Avg_Handle_Time"].apply(
        lambda x: c(pal)["danger"] if x > avg * 1.2 else (c(pal)["warning"] if x > avg else c(pal)["success"])
    )
    fig = go.Figure(go.Bar(
        x=md["Avg_Handle_Time"], y=md["Agent"], orientation="h",
        marker_color=md["Color"],
        text=md["Avg_Handle_Time"].apply(lambda x: f"{x:.1f} min"), textposition="outside",
    ))
    fig.add_vline(x=avg, line_dash="dash", line_color="#6B7280",
                  annotation_text=f"Avg {avg:.1f}")
    fig.update_layout(
        title="Average Handle Time by Agent",
        template=get_template(pal), height=max(300, len(md) * 32),
    )
    return fig


def calls_by_channel(df, pal):
    data = df.groupby("Channel")["Total_Calls"].sum().reset_index()
    fig = px.pie(
        data, values="Total_Calls", names="Channel",
        color_discrete_sequence=c(pal)["chart"],
        title="Calls by Channel", hole=0.45,
    )
    fig.update_layout(template=get_template(pal), height=300)
    return fig


def calls_by_issue(df, pal):
    data = df.groupby("Issue_Category")["Total_Calls"].sum().reset_index().sort_values("Total_Calls", ascending=False)
    data["Cumulative_%"] = data["Total_Calls"].cumsum() / data["Total_Calls"].sum() * 100
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(
        x=data["Issue_Category"], y=data["Total_Calls"],
        name="Calls", marker_color=c(pal)["primary"],
    ), secondary_y=False)
    fig.add_trace(go.Scatter(
        x=data["Issue_Category"], y=data["Cumulative_%"],
        name="Cumulative %",
        line=dict(color=c(pal)["accent"], width=2), mode="lines+markers",
    ), secondary_y=True)
    fig.add_hline(y=80, line_dash="dash", line_color=c(pal)["warning"],
                  annotation_text="80%", secondary_y=True)
    fig.update_layout(
        title="Call Reason Pareto Analysis",
        template=get_template(pal), height=350,
    )
    fig.update_yaxes(title_text="Calls", secondary_y=False)
    fig.update_yaxes(title_text="Cumulative %", ticksuffix="%", secondary_y=True)
    return fig


def sla_trend(df, pal):
    daily = df.groupby("Date")["SLA_Rate"].mean().reset_index()
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=daily["Date"], y=daily["SLA_Rate"],
        fill="tozeroy", line_color=c(pal)["primary"],
        fillcolor=hex_to_rgba(c(pal)["primary"], 0.15), name="SLA Rate",
        mode="lines",
    ))
    fig.add_hline(y=80, line_dash="dash", line_color=c(pal)["success"],
                  annotation_text="80% target")
    fig.add_hline(y=60, line_dash="dash", line_color=c(pal)["danger"],
                  annotation_text="60% critical")
    fig.update_layout(
        title="Service Level (SLA) Trend",
        template=get_template(pal), height=300,
        yaxis=dict(range=[0, 105], ticksuffix="%"),
    )
    return fig


def fcr_trend(df, pal):
    daily = df.groupby("Date")[["FCR_Rate", "Escalation_Rate"]].mean().reset_index()
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(
        x=daily["Date"], y=daily["FCR_Rate"], name="FCR Rate %",
        line=dict(color=c(pal)["success"], width=2), mode="lines",
    ), secondary_y=False)
    fig.add_trace(go.Bar(
        x=daily["Date"], y=daily["Escalation_Rate"], name="Escalation Rate %",
        marker_color=c(pal)["danger"], opacity=0.6,
    ), secondary_y=True)
    fig.add_hline(y=75, line_dash="dash", line_color=c(pal)["warning"],
                  annotation_text="75% FCR target", secondary_y=False)
    fig.update_layout(
        title="First Call Resolution vs Escalation Rate",
        template=get_template(pal), height=300,
        legend=dict(orientation="h", y=-0.25),
    )
    fig.update_yaxes(ticksuffix="%", secondary_y=False)
    fig.update_yaxes(ticksuffix="%", secondary_y=True)
    return fig


def csat_trend(df, pal):
    daily = df.groupby("Date")[["CSAT_Score", "NPS_Score"]].mean().reset_index()
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(
        x=daily["Date"], y=daily["CSAT_Score"], name="CSAT (out of 5)",
        line=dict(color=c(pal)["success"], width=2.5), mode="lines",
    ), secondary_y=False)
    fig.add_trace(go.Bar(
        x=daily["Date"], y=daily["NPS_Score"], name="NPS Score",
        marker_color=[c(pal)["success"] if v >= 0 else c(pal)["danger"] for v in daily["NPS_Score"]],
        opacity=0.7,
    ), secondary_y=True)
    fig.update_layout(
        title="CSAT & NPS Score Trend",
        template=get_template(pal), height=300,
        legend=dict(orientation="h", y=-0.25),
    )
    fig.update_yaxes(title_text="CSAT (1–5)", range=[0, 5.5], secondary_y=False)
    fig.update_yaxes(title_text="NPS (-100 to 100)", secondary_y=True)
    return fig


def csat_by_agent(df, pal):
    md = df.groupby("Agent")["CSAT_Score"].mean().reset_index().sort_values("CSAT_Score", ascending=False)
    md["Color"] = md["CSAT_Score"].apply(
        lambda x: c(pal)["success"] if x >= 4 else (c(pal)["warning"] if x >= 3 else c(pal)["danger"])
    )
    fig = go.Figure(go.Bar(
        x=md["CSAT_Score"], y=md["Agent"], orientation="h",
        marker_color=md["Color"],
        text=md["CSAT_Score"].apply(lambda x: f"{x:.2f}"), textposition="outside",
    ))
    fig.add_vline(x=4.0, line_dash="dash", line_color=c(pal)["warning"],
                  annotation_text="Target 4.0")
    fig.update_layout(
        title="CSAT Score by Agent",
        template=get_template(pal), height=max(300, len(md) * 32),
        xaxis=dict(range=[0, 5.5]),
    )
    return fig


def duration_distribution(df, pal):
    fig = go.Figure()
    for col_name, color, name in zip(
        ["Avg_Talk_Time", "Hold_Time", "After_Call_Work"],
        c(pal)["chart"][:3],
        ["Talk Time", "Hold Time", "After Call Work"],
    ):
        if col_name in df.columns:
            fig.add_trace(go.Box(
                y=df[col_name], name=name,
                marker_color=color, boxmean=True,
            ))
    fig.update_layout(
        title="Call Duration Distribution (min)",
        template=get_template(pal), height=320,
        yaxis_title="Minutes",
    )
    return fig


def issue_trend(df, pal):
    daily = df.groupby(["Date", "Issue_Category"])["Total_Calls"].sum().reset_index()
    fig = px.area(
        daily, x="Date", y="Total_Calls", color="Issue_Category",
        color_discrete_sequence=c(pal)["chart"],
        title="Issue Category Trend Over Time",
    )
    fig.update_layout(template=get_template(pal), height=320)
    return fig


def team_comparison(df, pal):
    data = df.groupby("Team").agg(
        Total_Calls=("Total_Calls", "sum"),
        FCR=("FCR_Rate", "mean"),
        CSAT=("CSAT_Score", "mean"),
        AHT=("Avg_Handle_Time", "mean"),
        SLA=("SLA_Rate", "mean"),
    ).round(2).reset_index()
    fig = go.Figure()
    for col_name, color in zip(["FCR", "SLA"], c(pal)["chart"][:2]):
        fig.add_trace(go.Bar(
            name=col_name + " %", x=data["Team"], y=data[col_name],
            marker_color=color,
        ))
    fig.update_layout(
        title="Team Performance — FCR & SLA",
        barmode="group", template=get_template(pal), height=300,
        yaxis_ticksuffix="%",
    )
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG & CSS
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="CallCenter Analytics Pro",
    page_icon=":material/headset_mic:",
    layout="wide",
)


def inject_css(pal):
    cl = c(pal)
    dark = is_dark(pal)
    body_bg = cl["bg"]
    text_color = cl["text"]
    card_bg = cl["card"]
    border_color = "#2D3748" if dark else "#E5E7EB"
    sub_color = "#94A3B8" if dark else "#9CA3AF"
    label_color = "#64748B" if dark else "#6B7280"

    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {{
        font-family: 'DM Sans', sans-serif;
        background-color: {body_bg} !important;
        color: {text_color} !important;
    }}
    .main {{ background: {body_bg}; }}
    .stApp {{ background: {body_bg}; }}

    /* KPI Cards */
    .kpi-card {{
        background: {card_bg};
        border: 1px solid {border_color};
        border-radius: 14px;
        padding: 1.1rem 1.2rem;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,{0.12 if dark else 0.05});
        transition: box-shadow 0.2s;
        min-height: 110px;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }}
    .kpi-card:hover {{ box-shadow: 0 4px 16px rgba(0,0,0,{0.2 if dark else 0.1}); }}
    .kpi-label {{
        font-size: 0.68rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: {label_color};
        margin-bottom: 6px;
    }}
    .kpi-value {{
        font-size: 1.85rem;
        font-weight: 700;
        color: {cl['primary']};
        line-height: 1;
        font-variant-numeric: tabular-nums;
    }}
    .kpi-sub {{
        font-size: 0.72rem;
        color: {sub_color};
        margin-top: 5px;
        font-family: 'DM Mono', monospace;
    }}
    .kpi-good  {{ color: {cl['success']} !important; }}
    .kpi-warn  {{ color: {cl['warning']} !important; }}
    .kpi-bad   {{ color: {cl['danger']}  !important; }}

    /* Insight Cards */
    .insight-card {{
        padding: 0.8rem 1rem;
        border-radius: 10px;
        margin-bottom: 8px;
        font-size: 0.875rem;
        font-weight: 500;
        border-left: 4px solid;
        line-height: 1.5;
    }}
    .insight-success {{ background: #F0FDF4; border-color: #22C55E; color: #166534; }}
    .insight-warning {{ background: #FFFBEB; border-color: #F59E0B; color: #92400E; }}
    .insight-danger  {{ background: #FEF2F2; border-color: #EF4444; color: #991B1B; }}
    .insight-info    {{ background: #EFF6FF; border-color: #3B82F6; color: #1E40AF; }}

    /* Page Header */
    .page-title {{
        font-size: 1.55rem;
        font-weight: 700;
        color: {text_color};
        margin-bottom: 0.1rem;
        letter-spacing: -0.02em;
    }}
    .page-sub {{
        font-size: 0.82rem;
        color: {sub_color};
        margin-bottom: 1.2rem;
    }}

    /* Status Pill */
    .status-good {{ background:#DCFCE7; color:#166534; border-radius:999px; padding:2px 10px; font-size:0.75rem; font-weight:600; }}
    .status-warn {{ background:#FEF9C3; color:#854D0E; border-radius:999px; padding:2px 10px; font-size:0.75rem; font-weight:600; }}
    .status-bad  {{ background:#FEE2E2; color:#991B1B; border-radius:999px; padding:2px 10px; font-size:0.75rem; font-weight:600; }}

    /* Active filter badge */
    .active-filter {{
        background: {cl['primary']}18;
        border: 1px solid {cl['primary']}40;
        border-radius: 6px;
        padding: 3px 9px;
        font-size: 0.76rem;
        color: {cl['primary']};
        font-weight: 500;
        display: inline-block;
        margin: 2px;
    }}

    /* Navigation */
    div[data-testid="stSidebarNav"] {{ display: none; }}
    .stButton > button {{
        text-align: left !important;
        justify-content: flex-start !important;
        font-family: 'DM Sans', sans-serif !important;
        font-size: 0.85rem !important;
    }}
    .nav-active > button {{
        background: {cl['primary']}20 !important;
        color: {cl['primary']} !important;
        font-weight: 600 !important;
        border-left: 3px solid {cl['primary']} !important;
    }}

    /* Section divider label */
    .section-label {{
        font-size: 0.7rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: {label_color};
        margin: 12px 0 6px 0;
    }}

    /* Loading screen */
    .loading-overlay {{
        position: fixed;
        top: 0; left: 0;
        width: 100vw; height: 100vh;
        background: {cl['primary']};
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        z-index: 9999;
        animation: fadeOut 0.5s ease 3.6s forwards;
    }}
    @keyframes fadeOut {{
        to {{ opacity: 0; pointer-events: none; }}
    }}
    </style>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SESSION STATE
# ══════════════════════════════════════════════════════════════════════════════
for key, val in [
    ("df", None), ("palette", "Command Blue"), ("page", "Overview"),
    ("loading_shown", False),
]:
    if key not in st.session_state:
        st.session_state[key] = val


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 📞 CallCenter Analytics")
    st.divider()

    palette = st.selectbox(
        "Color Palette",
        list(PALETTES.keys()),
        index=list(PALETTES.keys()).index(st.session_state.palette),
    )
    st.session_state.palette = palette
    inject_css(palette)

    if st.session_state.df is not None:
        st.divider()
        st.markdown('<p class="section-label">Navigation</p>', unsafe_allow_html=True)
        pages = [
            "Overview", "Call Volume", "Queue & Wait Time",
            "Agent Performance", "Call Resolution", "Customer Satisfaction",
            "Issue Analysis", "Service Level", "Duration Analysis",
            "Shifts & Teams", "Insights", "Export",
        ]
        for name in pages:
            if st.button(name, key=f"nav_{name}", use_container_width=True):
                st.session_state.page = name

        st.divider()
        st.markdown('<p class="section-label">Filters</p>', unsafe_allow_html=True)
        df_full = st.session_state.df
        d_min = df_full["Date"].min().date()
        d_max = df_full["Date"].max().date()
        date_range  = st.date_input("Date Range", value=(d_min, d_max), min_value=d_min, max_value=d_max)
        sel_agent   = st.multiselect("Agent",    sorted(df_full["Agent"].unique()))
        sel_team    = st.multiselect("Team",     sorted(df_full["Team"].unique()))
        sel_channel = st.multiselect("Channel",  sorted(df_full["Channel"].unique()))
        sel_type    = st.multiselect("Call Type", sorted(df_full["Call_Type"].unique()))
        sel_issue   = st.multiselect("Issue Category", sorted(df_full["Issue_Category"].unique()))

        fdf = df_full.copy()
        if len(date_range) == 2:
            fdf = fdf[
                (fdf["Date"].dt.date >= date_range[0]) &
                (fdf["Date"].dt.date <= date_range[1])
            ]
        if sel_agent:   fdf = fdf[fdf["Agent"].isin(sel_agent)]
        if sel_team:    fdf = fdf[fdf["Team"].isin(sel_team)]
        if sel_channel: fdf = fdf[fdf["Channel"].isin(sel_channel)]
        if sel_type:    fdf = fdf[fdf["Call_Type"].isin(sel_type)]
        if sel_issue:   fdf = fdf[fdf["Issue_Category"].isin(sel_issue)]
        st.session_state.filtered_df = fdf

        st.divider()
        if st.button("🔄 Reset / New Data", use_container_width=True):
            for k in ["df", "filtered_df", "loading_shown"]:
                st.session_state[k] = None
            st.session_state.loading_shown = False
            st.session_state.page = "Overview"
            st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def kpi_card(label, value, unit="", sub="", color_class=""):
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value {color_class}">{value}{unit}</div>
        <div class="kpi-sub">{sub}</div>
    </div>""", unsafe_allow_html=True)


def perf_color(v, low=60, high=75):
    return "kpi-bad" if v < low else ("kpi-warn" if v < high else "kpi-good")


def show_insight(ins):
    st.markdown(
        f'<div class="insight-card insight-{ins["type"]}">{ins["icon"]} {ins["text"]}</div>',
        unsafe_allow_html=True,
    )


def show_active_filters():
    df_full = st.session_state.df
    fdf = st.session_state.get("filtered_df", df_full)
    if fdf is not None and df_full is not None and len(fdf) < len(df_full):
        badge = f'<span class="active-filter">Showing {len(fdf):,} of {len(df_full):,} rows</span>'
        st.markdown(f'<div style="margin-bottom:10px">{badge}</div>', unsafe_allow_html=True)


def kpi_row(kpis, pal):
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1: kpi_card("Total Calls",    f"{kpis['total_calls']:,}",  "", "incoming + outgoing")
    with c2: kpi_card("Answer Rate",    kpis["answer_rate"],         "%", f"Missed: {kpis['missed_calls']:,}", perf_color(kpis["answer_rate"]))
    with c3: kpi_card("Abandon Rate",   kpis["abandon_rate"],        "%", "target < 5%", "kpi-bad" if kpis["abandon_rate"] > 8 else ("kpi-warn" if kpis["abandon_rate"] > 5 else "kpi-good"))
    with c4: kpi_card("Avg Handle Time", f"{kpis['avg_handle_time']:.1f}", " min", "AHT")
    with c5: kpi_card("FCR Rate",       kpis["fcr_rate"],            "%", "1st call resolution", perf_color(kpis["fcr_rate"], 70, 85))
    with c6: kpi_card("CSAT Score",     kpis["csat_score"],          "/5", f"NPS: {kpis['nps_score']:.0f}", "kpi-good" if kpis["csat_score"] >= 4 else ("kpi-warn" if kpis["csat_score"] >= 3 else "kpi-bad"))
    st.markdown("<br>", unsafe_allow_html=True)
    c7, c8, c9, c10, c11, c12 = st.columns(6)
    with c7:  kpi_card("Avg Wait Time",  f"{kpis['avg_wait_time']:.1f}", " min", "queue wait")
    with c8:  kpi_card("Avg Talk Time",  f"{kpis['avg_talk_time']:.1f}", " min", "pure talk")
    with c9:  kpi_card("After Call Work", f"{kpis['after_call_work']:.1f}", " min", "ACW")
    with c10: kpi_card("SLA Rate",        kpis["sla_rate"],            "%", "within SLA", perf_color(kpis["sla_rate"], 60, 80))
    with c11: kpi_card("Escalation Rate", kpis["escalation_rate"],     "%", "escalated calls", "kpi-good" if kpis["escalation_rate"] < 5 else ("kpi-warn" if kpis["escalation_rate"] < 10 else "kpi-bad"))
    with c12: kpi_card("Agent Utilization", kpis["agent_utilization"], "%", "occupancy rate", perf_color(kpis["agent_utilization"]))


# ══════════════════════════════════════════════════════════════════════════════
# LOADING SCREEN
# ══════════════════════════════════════════════════════════════════════════════
def show_loading_screen(pal):
    cl = c(pal)
    placeholder = st.empty()
    with placeholder.container():
        st.markdown(f"""
        <style>
        .loading-wrap {{
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            min-height: 85vh;
            gap: 24px;
        }}
        .loading-icon {{
            font-size: 4rem;
            animation: pulse 1s ease-in-out infinite alternate;
        }}
        @keyframes pulse {{
            from {{ transform: scale(1); opacity: 0.7; }}
            to   {{ transform: scale(1.15); opacity: 1; }}
        }}
        .loading-title {{
            font-family: 'DM Sans', sans-serif;
            font-size: 2rem;
            font-weight: 700;
            color: {cl['primary']};
            letter-spacing: -0.03em;
            margin: 0;
        }}
        .loading-sub {{
            font-family: 'DM Sans', sans-serif;
            font-size: 0.9rem;
            color: #64748B;
            margin: 0;
        }}
        .loading-bar-track {{
            width: 320px;
            height: 6px;
            background: #E2E8F0;
            border-radius: 999px;
            overflow: hidden;
        }}
        .loading-bar-fill {{
            height: 100%;
            background: linear-gradient(90deg, {cl['primary']}, {cl['accent']});
            border-radius: 999px;
            animation: loadBar 3.8s ease forwards;
        }}
        @keyframes loadBar {{
            0%   {{ width: 0%; }}
            40%  {{ width: 55%; }}
            70%  {{ width: 78%; }}
            100% {{ width: 100%; }}
        }}
        .loading-step {{
            font-family: 'DM Mono', monospace;
            font-size: 0.78rem;
            color: #94A3B8;
            animation: blink 0.8s step-start infinite;
        }}
        @keyframes blink {{ 50% {{ opacity: 0; }} }}
        </style>

        <div class="loading-wrap">
            <div class="loading-icon">📞</div>
            <p class="loading-title">CallCenter Analytics Pro</p>
            <p class="loading-sub">Preparing your performance dashboard...</p>
            <div class="loading-bar-track">
                <div class="loading-bar-fill"></div>
            </div>
            <p class="loading-step">▍ Loading metrics engine...</p>
        </div>
        """, unsafe_allow_html=True)

    steps = [
        (1.0, "▍ Parsing call records..."),
        (1.8, "▍ Computing agent KPIs..."),
        (2.6, "▍ Building visualizations..."),
        (3.4, "▍ Finalizing insights..."),
    ]
    for delay, msg in steps:
        time.sleep(delay if steps.index((delay, msg)) == 0 else 0.8)
        with placeholder.container():
            st.markdown(f"""
            <div class="loading-wrap">
                <div class="loading-icon">📞</div>
                <p class="loading-title">CallCenter Analytics Pro</p>
                <p class="loading-sub">Preparing your performance dashboard...</p>
                <div class="loading-bar-track">
                    <div class="loading-bar-fill"></div>
                </div>
                <p class="loading-step">{msg}</p>
            </div>
            """, unsafe_allow_html=True)

    placeholder.empty()


# ══════════════════════════════════════════════════════════════════════════════
# UPLOAD PAGE
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state.df is None:
    cl = c(st.session_state.palette)

    st.markdown(f"""
    <div style="
        background: linear-gradient(135deg, {cl['primary']}10, {cl['accent']}08);
        border: 1px solid {cl['primary']}20;
        border-radius: 16px;
        padding: 2rem 2.5rem;
        margin-bottom: 2rem;
    ">
        <div style="display:flex; align-items:center; gap:16px; margin-bottom:1rem;">
            <span style="font-size:2.5rem;">📞</span>
            <div>
                <p style="font-size:1.8rem; font-weight:700; margin:0; color:{cl['text']}; letter-spacing:-0.03em;">
                    CallCenter Analytics Pro
                </p>
                <p style="font-size:0.9rem; color:#64748B; margin:4px 0 0 0;">
                    Upload your call center data for instant performance insights
                </p>
            </div>
        </div>
        <div style="display:flex; align-items:center; gap:10px; flex-wrap:wrap; margin-top:1.2rem;">
            {"".join([
                f'<span style="background:{cl["primary"]};color:white;border-radius:50%;width:26px;height:26px;display:inline-flex;align-items:center;justify-content:center;font-weight:700;font-size:0.8rem;">{i+1}</span><span style="font-weight:600;font-size:0.9rem;color:{cl["text"]}">{s}</span>' + ('<span style="color:#CBD5E1;margin:0 4px;">→</span>' if i < 3 else '')
                for i, s in enumerate(["Upload", "Validate", "Dashboard", "Insights"])
            ])}
        </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([3, 2], gap="large")

    with col1:
        st.markdown("#### Upload Your Call Center Data")
        uploaded = st.file_uploader(
            "Call log data (CSV or Excel)", type=["csv", "xlsx", "xls"]
        )

        if uploaded:
            with st.spinner("Reading file..."):
                df_raw = (
                    pd.read_csv(uploaded)
                    if uploaded.name.endswith(".csv")
                    else pd.read_excel(uploaded)
                )
            with st.spinner("Validating data..."):
                errors, warns = validate_dataframe(df_raw)

            if errors:
                st.error("Data Errors Found")
                for e in errors:
                    st.markdown(f"• {e}")
                st.info("Download the template on the right, fill it in, and re-upload.")
            else:
                if warns:
                    st.warning("Data Warnings")
                    for w in warns:
                        st.markdown(f"• {w}")
                with st.spinner("Computing metrics..."):
                    df_proc = compute_metrics(df_raw)
                st.session_state.df = df_proc
                st.session_state.loading_shown = False
                st.session_state.page = "Overview"
                st.success(
                    f"Loaded — {df_proc.shape[0]:,} records · "
                    f"{df_proc['Agent'].nunique()} agents · "
                    f"{df_proc['Team'].nunique()} teams · "
                    f"{df_proc['Date'].min().date()} → {df_proc['Date'].max().date()}"
                )
                st.rerun()

    with col2:
        st.markdown("#### Required Columns")
        for col_name in REQUIRED_COLUMNS:
            st.markdown(f"• `{col_name}`")
        st.divider()

        # ── Generate sample data ──────────────────────────────────────────────
        rng = np.random.default_rng(42)
        n = 120
        agents = [f"Agent_{chr(65+i)}" for i in range(8)]
        teams  = ["Team Alpha", "Team Beta", "Team Gamma"]
        channels = ["Phone", "Chat", "Email"]
        call_types = ["Inbound", "Outbound", "Callback"]
        issues = ["Billing", "Technical", "Shipping", "Account", "Complaint", "General"]

        dates = pd.date_range("2024-01-01", periods=30).repeat(4)
        sample = {
            "Date":                  [str(d.date()) for d in dates[:n]],
            "Hour":                  rng.integers(8, 20, n).tolist(),
            "Agent":                 rng.choice(agents, n).tolist(),
            "Team":                  rng.choice(teams, n).tolist(),
            "Channel":               rng.choice(channels, n).tolist(),
            "Call_Type":             rng.choice(call_types, n).tolist(),
            "Issue_Category":        rng.choice(issues, n).tolist(),
            "Total_Calls":           rng.integers(40, 180, n).tolist(),
            "Answered_Calls":        rng.integers(35, 170, n).tolist(),
            "Missed_Calls":          rng.integers(1, 12, n).tolist(),
            "Abandoned_Calls":       rng.integers(1, 15, n).tolist(),
            "Avg_Handle_Time":       np.round(rng.uniform(4, 12, n), 1).tolist(),
            "Avg_Wait_Time":         np.round(rng.uniform(0.5, 5, n), 1).tolist(),
            "Avg_Talk_Time":         np.round(rng.uniform(2, 9, n), 1).tolist(),
            "After_Call_Work":       np.round(rng.uniform(0.5, 3, n), 1).tolist(),
            "Hold_Time":             np.round(rng.uniform(0, 2, n), 1).tolist(),
            "First_Call_Resolution": rng.integers(20, 160, n).tolist(),
            "Escalated_Calls":       rng.integers(0, 10, n).tolist(),
            "CSAT_Score":            np.round(rng.uniform(2.5, 5, n), 2).tolist(),
            "NPS_Score":             rng.integers(-30, 80, n).tolist(),
            "Service_Level_Target":  [80] * n,
            "Calls_Within_SLA":      rng.integers(25, 165, n).tolist(),
        }
        buf = io.BytesIO()
        pd.DataFrame(sample).to_excel(buf, index=False)
        st.download_button(
            "⬇ Download Excel Template",
            data=buf.getvalue(),
            file_name="callcenter_template.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )

    st.stop()


# ══════════════════════════════════════════════════════════════════════════════
# SHOW LOADING SCREEN (once after upload)
# ══════════════════════════════════════════════════════════════════════════════
if not st.session_state.loading_shown:
    show_loading_screen(st.session_state.palette)
    st.session_state.loading_shown = True


# ══════════════════════════════════════════════════════════════════════════════
# DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
df   = st.session_state.get("filtered_df", st.session_state.df)
pal  = st.session_state.palette
page = st.session_state.page
kpis = get_top_kpis(df)


# ── Overview ──────────────────────────────────────────────────────────────────
if page == "Overview":
    st.markdown('<p class="page-title">Overview</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-sub">Real-time snapshot of call center performance</p>', unsafe_allow_html=True)
    show_active_filters()
    kpi_row(kpis, pal)
    st.divider()
    c1, c2 = st.columns([2, 1])
    with c1:
        st.plotly_chart(call_volume_trend(df, pal), use_container_width=True)
    with c2:
        for metric, label, target in [
            ("fcr_rate", "FCR Rate", 75),
            ("sla_rate", "Service Level", 80),
            ("csat_score", "CSAT", 4.5),
        ]:
            val = kpis[metric]
            max_v = 5 if metric == "csat_score" else 100
            st.plotly_chart(kpi_gauge(val, label, pal, max_v, target, "/5" if metric == "csat_score" else "%"), use_container_width=True)
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(abandon_rate_trend(df, pal), use_container_width=True)
    with col2:
        st.plotly_chart(calls_by_channel(df, pal), use_container_width=True)
    st.divider()
    st.markdown("### 🔍 Auto-Generated Insights")
    for ins in get_auto_insights(df):
        show_insight(ins)


# ── Call Volume ────────────────────────────────────────────────────────────────
elif page == "Call Volume":
    st.markdown('<p class="page-title">Call Volume Analysis</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-sub">Understand call patterns, peaks, and channel distribution</p>', unsafe_allow_html=True)
    show_active_filters()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Calls",    f"{kpis['total_calls']:,}")
    c2.metric("Answered",       f"{kpis['answered_calls']:,}")
    c3.metric("Missed",         f"{kpis['missed_calls']:,}")
    c4.metric("Abandoned",      f"{kpis['abandoned_calls']:,}")
    st.plotly_chart(call_volume_trend(df, pal), use_container_width=True)
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(calls_by_hour(df, pal), use_container_width=True)
    with col2:
        st.plotly_chart(calls_by_channel(df, pal), use_container_width=True)
    st.plotly_chart(calls_by_hour_heatmap(df, pal), use_container_width=True)


# ── Queue & Wait Time ──────────────────────────────────────────────────────────
elif page == "Queue & Wait Time":
    st.markdown('<p class="page-title">Queue & Wait Time Analysis</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-sub">Monitor queue health and customer wait experience</p>', unsafe_allow_html=True)
    show_active_filters()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avg Wait Time",    f"{kpis['avg_wait_time']:.1f} min")
    c2.metric("Abandoned Calls",  f"{kpis['abandoned_calls']:,}")
    c3.metric("Abandon Rate",     f"{kpis['abandon_rate']}%")
    c4.metric("Answer Rate",      f"{kpis['answer_rate']}%")
    st.plotly_chart(wait_time_trend(df, pal), use_container_width=True)
    st.plotly_chart(abandon_rate_trend(df, pal), use_container_width=True)


# ── Agent Performance ──────────────────────────────────────────────────────────
elif page == "Agent Performance":
    st.markdown('<p class="page-title">Agent Performance</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-sub">Identify top performers and agents that need coaching</p>', unsafe_allow_html=True)
    show_active_filters()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avg Handle Time",    f"{kpis['avg_handle_time']:.1f} min")
    c2.metric("Agent Utilization",  f"{kpis['agent_utilization']:.1f}%")
    c3.metric("Avg Talk Time",      f"{kpis['avg_talk_time']:.1f} min")
    c4.metric("After Call Work",    f"{kpis['after_call_work']:.1f} min")
    col1, col2 = st.columns([3, 2])
    with col1:
        st.plotly_chart(agent_ranking(df, pal), use_container_width=True)
    with col2:
        st.plotly_chart(csat_by_agent(df, pal), use_container_width=True)
    st.plotly_chart(agent_aht_chart(df, pal), use_container_width=True)
    st.markdown("#### Agent Summary Table")
    agent_table = df.groupby("Agent").agg(
        Total_Calls=("Total_Calls", "sum"),
        AHT=("Avg_Handle_Time", "mean"),
        FCR=("FCR_Rate", "mean"),
        CSAT=("CSAT_Score", "mean"),
        SLA=("SLA_Rate", "mean"),
        Escalations=("Escalated_Calls", "sum"),
    ).round(2).sort_values("FCR", ascending=False).reset_index()
    agent_table["Status"] = agent_table["FCR"].apply(
        lambda x: "🟢 Good" if x >= 75 else ("🟡 Watch" if x >= 60 else "🔴 Critical")
    )
    st.dataframe(agent_table, use_container_width=True, hide_index=True)


# ── Call Resolution ────────────────────────────────────────────────────────────
elif page == "Call Resolution":
    st.markdown('<p class="page-title">Call Resolution</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-sub">Track first call resolution, escalations, and repeat callers</p>', unsafe_allow_html=True)
    show_active_filters()
    c1, c2, c3 = st.columns(3)
    c1.metric("FCR Rate",        f"{kpis['fcr_rate']}%")
    c2.metric("Escalation Rate", f"{kpis['escalation_rate']}%")
    c3.metric("Total Escalated", f"{int(df['Escalated_Calls'].sum()):,}")
    st.plotly_chart(fcr_trend(df, pal), use_container_width=True)
    col1, col2 = st.columns(2)
    with col1:
        m = df.groupby("Agent")["FCR_Rate"].mean().reset_index().sort_values("FCR_Rate", ascending=False)
        fig = px.bar(m, x="FCR_Rate", y="Agent", orientation="h",
                     color="FCR_Rate",
                     color_continuous_scale=["#FEE2E2", "#D1FAE5"],
                     title="FCR Rate by Agent")
        fig.update_layout(template=get_template(pal), height=350,
                          coloraxis_showscale=False, xaxis_ticksuffix="%")
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        ei = df.groupby("Issue_Category")["Escalated_Calls"].sum().reset_index().sort_values("Escalated_Calls", ascending=False)
        fig2 = px.bar(ei, x="Issue_Category", y="Escalated_Calls",
                      color="Escalated_Calls",
                      color_continuous_scale=["#FEF9C3", "#EF4444"],
                      title="Escalations by Issue Category")
        fig2.update_layout(template=get_template(pal), height=350, coloraxis_showscale=False)
        st.plotly_chart(fig2, use_container_width=True)


# ── Customer Satisfaction ──────────────────────────────────────────────────────
elif page == "Customer Satisfaction":
    st.markdown('<p class="page-title">Customer Satisfaction</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-sub">CSAT, NPS and satisfaction trends by agent and topic</p>', unsafe_allow_html=True)
    show_active_filters()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("CSAT Score",      f"{kpis['csat_score']:.2f} / 5")
    c2.metric("NPS Score",       f"{kpis['nps_score']:.1f}")
    c3.metric("Escalation Rate", f"{kpis['escalation_rate']}%")
    c4.metric("FCR Rate",        f"{kpis['fcr_rate']}%")
    st.plotly_chart(csat_trend(df, pal), use_container_width=True)
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(csat_by_agent(df, pal), use_container_width=True)
    with col2:
        ci = df.groupby("Issue_Category")["CSAT_Score"].mean().reset_index().sort_values("CSAT_Score")
        fig = px.bar(ci, x="CSAT_Score", y="Issue_Category", orientation="h",
                     color="CSAT_Score",
                     color_continuous_scale=["#FEE2E2", "#D1FAE5"],
                     title="CSAT by Issue Category")
        fig.update_layout(template=get_template(pal), height=350,
                          coloraxis_showscale=False, xaxis=dict(range=[0, 5.5]))
        st.plotly_chart(fig, use_container_width=True)


# ── Issue Analysis ────────────────────────────────────────────────────────────
elif page == "Issue Analysis":
    st.markdown('<p class="page-title">Issue & Topic Analysis</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-sub">Understand why customers are calling — focus resources on top issues</p>', unsafe_allow_html=True)
    show_active_filters()
    st.plotly_chart(calls_by_issue(df, pal), use_container_width=True)
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(issue_trend(df, pal), use_container_width=True)
    with col2:
        top = df.groupby("Issue_Category")["Total_Calls"].sum().reset_index().sort_values("Total_Calls", ascending=False)
        fig = px.pie(top, values="Total_Calls", names="Issue_Category",
                     color_discrete_sequence=c(pal)["chart"],
                     title="Call Distribution by Issue", hole=0.4)
        fig.update_layout(template=get_template(pal), height=320)
        st.plotly_chart(fig, use_container_width=True)


# ── Service Level ─────────────────────────────────────────────────────────────
elif page == "Service Level":
    st.markdown('<p class="page-title">Service Level Analysis</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-sub">Track SLA compliance — are calls answered fast enough?</p>', unsafe_allow_html=True)
    show_active_filters()
    c1, c2, c3 = st.columns(3)
    c1.metric("SLA Rate",        f"{kpis['sla_rate']}%",   delta=f"{kpis['sla_rate']-80:.1f}% vs target")
    c2.metric("Calls Within SLA", f"{int(df['Calls_Within_SLA'].sum()):,}")
    c3.metric("Beyond SLA",       f"{int((df['Total_Calls'] - df['Calls_Within_SLA']).clip(0).sum()):,}")
    st.plotly_chart(sla_trend(df, pal), use_container_width=True)
    col1, col2 = st.columns(2)
    with col1:
        ag = df.groupby("Agent")["SLA_Rate"].mean().reset_index().sort_values("SLA_Rate", ascending=False)
        fig = px.bar(ag, x="SLA_Rate", y="Agent", orientation="h",
                     color="SLA_Rate",
                     color_continuous_scale=["#FEE2E2", "#D1FAE5"],
                     title="SLA Rate by Agent")
        fig.add_vline(x=80, line_dash="dash", line_color=c(pal)["warning"], annotation_text="80% target")
        fig.update_layout(template=get_template(pal), height=350,
                          coloraxis_showscale=False, xaxis_ticksuffix="%")
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.plotly_chart(team_comparison(df, pal), use_container_width=True)


# ── Duration Analysis ─────────────────────────────────────────────────────────
elif page == "Duration Analysis":
    st.markdown('<p class="page-title">Call Duration Analysis</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-sub">Breakdown of handle time, talk time, hold time, and after-call work</p>', unsafe_allow_html=True)
    show_active_filters()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avg Handle Time",  f"{kpis['avg_handle_time']:.1f} min")
    c2.metric("Avg Talk Time",    f"{kpis['avg_talk_time']:.1f} min")
    c3.metric("Avg Hold Time",    f"{df['Hold_Time'].mean():.1f} min")
    c4.metric("After Call Work",  f"{kpis['after_call_work']:.1f} min")
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(duration_distribution(df, pal), use_container_width=True)
    with col2:
        daily = df.groupby("Date")[["Avg_Talk_Time", "Hold_Time", "After_Call_Work"]].mean().reset_index()
        fig = go.Figure()
        for col_name, color, label in zip(
            ["Avg_Talk_Time", "Hold_Time", "After_Call_Work"],
            c(pal)["chart"][:3],
            ["Talk Time", "Hold Time", "ACW"],
        ):
            fig.add_trace(go.Bar(name=label, x=daily["Date"], y=daily[col_name], marker_color=color))
        fig.update_layout(title="Duration Breakdown Over Time",
                          barmode="stack", template=get_template(pal), height=320)
        st.plotly_chart(fig, use_container_width=True)
    st.plotly_chart(agent_aht_chart(df, pal), use_container_width=True)


# ── Shifts & Teams ────────────────────────────────────────────────────────────
elif page == "Shifts & Teams":
    st.markdown('<p class="page-title">Shifts & Teams</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-sub">Compare performance across teams and time-of-day patterns</p>', unsafe_allow_html=True)
    show_active_filters()
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(team_comparison(df, pal), use_container_width=True)
    with col2:
        st.plotly_chart(calls_by_hour(df, pal), use_container_width=True)
    st.plotly_chart(calls_by_hour_heatmap(df, pal), use_container_width=True)
    st.markdown("#### Team Summary")
    team_tbl = df.groupby("Team").agg(
        Total_Calls=("Total_Calls", "sum"),
        FCR=("FCR_Rate", "mean"),
        AHT=("Avg_Handle_Time", "mean"),
        CSAT=("CSAT_Score", "mean"),
        SLA=("SLA_Rate", "mean"),
        Abandon=("Abandon_Rate", "mean"),
    ).round(2).reset_index()
    st.dataframe(team_tbl, use_container_width=True, hide_index=True)


# ── Insights ──────────────────────────────────────────────────────────────────
elif page == "Insights":
    st.markdown('<p class="page-title">Smart Insights</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-sub">AI-generated observations about your call center performance</p>', unsafe_allow_html=True)
    show_active_filters()
    for ins in get_auto_insights(df):
        show_insight(ins)
    st.divider()
    st.markdown("### Agent Leaderboard")
    rank = df.groupby("Agent").agg(
        Calls=("Total_Calls", "sum"),
        FCR=("FCR_Rate", "mean"),
        CSAT=("CSAT_Score", "mean"),
        AHT=("Avg_Handle_Time", "mean"),
        SLA=("SLA_Rate", "mean"),
    ).round(2).sort_values("CSAT", ascending=False).reset_index()
    rank.insert(0, "Rank", range(1, len(rank) + 1))
    rank["Status"] = rank["CSAT"].apply(
        lambda x: "🥇 Excellent" if x >= 4.5 else ("🟢 Good" if x >= 3.5 else ("🟡 Fair" if x >= 3 else "🔴 Poor"))
    )
    st.dataframe(rank, use_container_width=True, hide_index=True)


# ── Export ────────────────────────────────────────────────────────────────────
elif page == "Export":
    st.markdown('<p class="page-title">Reports & Export</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-sub">Download your analysis and KPI summaries</p>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Processed Data")
        buf = io.BytesIO()
        df.to_excel(buf, index=False, engine="openpyxl")
        st.download_button("⬇ Download Excel",
                           data=buf.getvalue(), file_name="callcenter_data.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           use_container_width=True)
        st.download_button("⬇ Download CSV",
                           data=df.to_csv(index=False),
                           file_name="callcenter_data.csv", mime="text/csv",
                           use_container_width=True)
    with col2:
        st.markdown("#### KPI Summary")
        kpi_df = pd.DataFrame([
            {"Metric": k.replace("_", " ").title(), "Value": v}
            for k, v in kpis.items()
        ])
        buf2 = io.BytesIO()
        kpi_df.to_excel(buf2, index=False, engine="openpyxl")
        st.download_button("⬇ Download KPI Summary",
                           data=buf2.getvalue(), file_name="callcenter_kpis.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           use_container_width=True)
    st.divider()
    kpi_display = pd.DataFrame([
        {"Metric": k.replace("_", " ").title(), "Value": v}
        for k, v in kpis.items()
    ])
    st.dataframe(kpi_display, use_container_width=True, hide_index=True)
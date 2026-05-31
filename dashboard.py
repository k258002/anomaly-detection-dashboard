import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import subprocess
import time
from io import StringIO

st.set_page_config(page_title="Anomaly Detection Dashboard", page_icon="shield", layout="wide")
st.title("Real-Time Anomaly Detection Dashboard")
st.caption("Kafka + PySpark + Random Forest | Hadoop YARN Cluster")

HDFS_CMD  = "C:/hadoop/hadoop/bin/hdfs.cmd"
HDFS_PATH = "/user/ESHOP/anomaly_detection/output_results"

COLS = ["timestamp", "ip_address", "uri", "status_code",
        "response_time_ms", "bytes_sent", "anomaly_type",
        "is_anomaly", "rf_prediction", "final_decision"]

# Initialize session state
if "loaded_files" not in st.session_state:
    st.session_state.loaded_files = set()
if "master_df" not in st.session_state:
    st.session_state.master_df = pd.DataFrame(columns=COLS)

def get_all_hdfs_files():
    result = subprocess.run(
        f'"{HDFS_CMD}" dfs -ls {HDFS_PATH}',
        capture_output=True, text=True, shell=True
    )
    files = []
    for line in result.stdout.splitlines():
        if ".csv" in line:
            files.append(line.split()[-1])
    return files

def read_one_file(hdfs_path):
    result = subprocess.run(
        f'"{HDFS_CMD}" dfs -cat "{hdfs_path}"',
        capture_output=True, text=True, shell=True
    )
    lines = [
        l for l in result.stdout.splitlines()
        if l.strip() and not l.startswith("timestamp")
    ]
    if not lines:
        return pd.DataFrame(columns=COLS)
    try:
        return pd.read_csv(
            StringIO("\n".join(lines)),
            header=None,
            names=COLS,
            on_bad_lines="skip"
        )
    except:
        return pd.DataFrame(columns=COLS)

def fix_types(df):
    df["timestamp"]        = pd.to_datetime(df["timestamp"],       errors="coerce")
    df["status_code"]      = pd.to_numeric(df["status_code"],      errors="coerce")
    df["response_time_ms"] = pd.to_numeric(df["response_time_ms"], errors="coerce")
    df["bytes_sent"]       = pd.to_numeric(df["bytes_sent"],       errors="coerce")
    df["is_anomaly"]       = pd.to_numeric(df["is_anomaly"],       errors="coerce")
    df["rf_prediction"]    = pd.to_numeric(df["rf_prediction"],    errors="coerce")
    return df

# Sidebar controls
st.sidebar.title("Controls")
refresh = st.sidebar.slider("Auto refresh (seconds)", 10, 120, 30)

if st.sidebar.button("Reset & Reload All"):
    st.session_state.loaded_files = set()
    st.session_state.master_df    = pd.DataFrame(columns=COLS)
    st.rerun()

# Load new files in background using placeholder — no full page disable
BATCH     = 20
all_files = get_all_hdfs_files()
new_files = [f for f in all_files if f not in st.session_state.loaded_files]
batch     = new_files[:BATCH]
total     = len(all_files)
loaded_n  = len(st.session_state.loaded_files)

# Load new batch silently — status bar at top only, no page freeze
if batch:
    status_bar = st.progress(0, text="Loading new data from HDFS...")
    new_dfs = []
    for i, filepath in enumerate(batch):
        df_part = read_one_file(filepath)
        if not df_part.empty:
            new_dfs.append(df_part)
        st.session_state.loaded_files.add(filepath)
        status_bar.progress((i + 1) / len(batch), text=f"Loading... {i+1}/{len(batch)}")

    if new_dfs:
        combined = pd.concat(new_dfs, ignore_index=True)
        st.session_state.master_df = fix_types(
            pd.concat([st.session_state.master_df, combined], ignore_index=True)
        )

    status_bar.empty()
    loaded_n = len(st.session_state.loaded_files)

remaining = total - loaded_n

# Sidebar file status
st.sidebar.success(f"Loaded: {loaded_n} / {total} files")
if remaining > 0:
    st.sidebar.warning(f"Remaining: {remaining} files")
else:
    st.sidebar.success("All files loaded!")
st.sidebar.info(f"Last updated: {time.strftime('%H:%M:%S')}")

df = st.session_state.master_df

if df.empty:
    st.info("Loading data from HDFS... Please wait a moment.")
    time.sleep(3)
    st.rerun()

# Sidebar filters
st.sidebar.subheader("Filters")
anomaly_types = ["All"] + sorted(df["final_decision"].dropna().unique().tolist())
selected_type = st.sidebar.selectbox("Decision Filter", anomaly_types)

df_f         = df[df["final_decision"] == selected_type] if selected_type != "All" else df.copy()
anomalies_df = df_f[df_f["final_decision"] == "ANOMALY"]
normal_df    = df_f[df_f["final_decision"] == "NORMAL"]

# ── SECTION 1: Summary metric cards ──────────────────────────
st.subheader("Summary")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total Records",     f"{len(df_f):,}")
c2.metric("Anomalies",         f"{len(anomalies_df):,}",
          delta=f"{len(anomalies_df)/max(len(df_f),1)*100:.1f}%")
c3.metric("Normal",            f"{len(normal_df):,}")
c4.metric("Suspicious IPs",    f"{anomalies_df['ip_address'].nunique():,}")
c5.metric("Avg Response Time", f"{df_f['response_time_ms'].mean():.0f}ms")

st.divider()

# ── SECTION 2: Anomaly type distribution charts ───────────────
counts = anomalies_df["anomaly_type"].value_counts().reset_index()
counts.columns = ["Anomaly Type", "Count"]

c1, c2 = st.columns(2)
with c1:
    st.subheader("Anomaly type distribution")
    if not counts.empty:
        fig1 = px.pie(counts, values="Count", names="Anomaly Type",
                      color_discrete_sequence=px.colors.qualitative.Set2)
        fig1.update_traces(textposition="inside", textinfo="percent+label")
        fig1.update_layout(height=350, margin=dict(t=20, b=20))
        st.plotly_chart(fig1, use_container_width=True)
    else:
        st.info("No anomaly data yet.")

with c2:
    st.subheader("Anomaly count by type")
    if not counts.empty:
        fig2 = px.bar(counts.sort_values("Count", ascending=True),
                      x="Count", y="Anomaly Type", orientation="h",
                      color="Count", color_continuous_scale="Reds")
        fig2.update_layout(height=350, margin=dict(t=20, b=20))
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("No anomaly data yet.")

# ── SECTION 3: Response time + Suspicious IPs ────────────────
c1, c2 = st.columns(2)
with c1:
    st.subheader("Response time distribution")
    fig3 = px.histogram(df_f, x="response_time_ms", color="final_decision",
                        color_discrete_map={"ANOMALY": "#E24B4A", "NORMAL": "#1D9E75"},
                        nbins=50, barmode="overlay", opacity=0.7)
    fig3.update_layout(height=300, margin=dict(t=20, b=20))
    st.plotly_chart(fig3, use_container_width=True)

with c2:
    st.subheader("Top 10 suspicious IPs")
    if not anomalies_df.empty:
        top_ips = anomalies_df["ip_address"].value_counts().head(10).reset_index()
        top_ips.columns = ["IP Address", "Count"]
        fig4 = px.bar(top_ips.sort_values("Count"),
                      x="Count", y="IP Address", orientation="h",
                      color="Count", color_continuous_scale="Oranges")
        fig4.update_layout(height=300, margin=dict(t=20, b=20))
        st.plotly_chart(fig4, use_container_width=True)
    else:
        st.info("No suspicious IPs yet.")

# ── SECTION 4: Anomaly timeline ───────────────────────────────
st.subheader("Anomaly timeline")
try:
    tl = anomalies_df.dropna(subset=["timestamp"]).set_index("timestamp").resample("1min").size().reset_index()
    tl.columns = ["timestamp", "count"]
    fig5 = px.line(tl, x="timestamp", y="count",
                   color_discrete_sequence=["#E24B4A"])
    fig5.update_layout(height=250, margin=dict(t=20, b=20))
    st.plotly_chart(fig5, use_container_width=True)
except:
    st.info("Need more data for timeline...")

st.divider()

# ── SECTION 5: Live anomaly feed ──────────────────────────────
st.subheader("Live anomaly feed")
cols_show = ["timestamp", "ip_address", "uri", "status_code",
             "response_time_ms", "anomaly_type", "rf_prediction", "final_decision"]
avail = [c for c in cols_show if c in anomalies_df.columns]
if not anomalies_df.empty:
    st.dataframe(
        anomalies_df[avail].sort_values("timestamp", ascending=False).head(50),
        use_container_width=True,
        height=400
    )
else:
    st.info("No anomalies detected yet.")

# Auto refresh
if remaining > 0:
    time.sleep(2)
else:
    time.sleep(refresh)

st.rerun()
import streamlit as st
import pandas as pd
import numpy as np
import time
from stable_baselines3 import PPO
from env import ResourceEnv
import plotly.express as px
import os

# =============================
# 0. CONFIG & DESIGN SYSTEM
# =============================
st.set_page_config(
    page_title="Nexus Cloud | AI Autoscaler",
    layout="wide",
    page_icon="⚡",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.metric-card {
    background-color: #ffffff;
    border: 1px solid #e0e0e0;
    border-radius: 12px;
    padding: 18px;
    text-align: center;
    transition: transform 0.2s;
}
.metric-card:hover { transform: translateY(-2px); box-shadow: 0 8px 12px rgba(0,0,0,0.08);}
.metric-label { color:#6b7280; font-size:0.85rem; font-weight:600; text-transform:uppercase;}
.metric-value { color:#111827; font-size:1.8rem; font-weight:700; margin-top:5px;}
.metric-delta-pos { color:#10B981; font-size:0.9rem; font-weight:500;}
.metric-delta-neg { color:#EF4444; font-size:0.9rem; font-weight:500;}

.node-box {
    border-radius: 8px;
    padding: 10px;
    color:white;
    font-weight:bold;
    text-align:center;
    margin-bottom:10px;
    font-size:0.85rem;
    transition: all 0.3s ease;
}
</style>
""", unsafe_allow_html=True)

# =============================
# 1. STATE MANAGEMENT
# =============================
if "env" not in st.session_state:
    st.session_state.env = ResourceEnv()
    st.session_state.obs, _ = st.session_state.env.reset()
    st.session_state.done = False
    st.session_state.history = pd.DataFrame(columns=['step', 'latency', 'cpu', 'nodes', 'violations'])
    st.session_state.step_count = 0
    st.session_state.total_cost = 0.0

env = st.session_state.env

# =============================
# 2. LOAD MODEL
# =============================
@st.cache_resource
def load_agent():
    path = "./saved_models/PPO_resource_env"
    if os.path.exists(path + ".zip"):
        return PPO.load(path)
    return None

model = load_agent()

# =============================
# 3. UI FUNCTIONS
# =============================
def render_sidebar():
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/artificial-intelligence.png", width=60)
        st.markdown("### Nexus **AutoScaler**")
        st.markdown("---")
        speed = st.slider("Simulation Speed (ms delay)", 0, 1000, 100, 50)
        auto_run = st.toggle("🔴 Live Auto-Run", value=False)
        if st.button("⚡ Manual Step", disabled=auto_run): run_step()
        if st.button("🔄 Reset Cluster"): reset_env(); st.rerun()
    return speed, auto_run

def render_kpis(info):
    delta_lat = info['normalized_latency'] - (st.session_state.history['latency'].iloc[-2] if len(st.session_state.history) > 1 else 0)
    c1,c2,c3,c4 = st.columns(4)
    with c1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Avg Latency</div>
            <div class="metric-value">{info['normalized_latency']:.3f}</div>
            <div class="{ 'metric-delta-neg' if delta_lat>0 else 'metric-delta-pos' }">{'▲' if delta_lat>0 else '▼'} {abs(delta_lat):.3f}</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        cpu_color = "metric-delta-pos" if info['cpu_utilization']<0.8 else "metric-delta-neg"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Cluster CPU</div>
            <div class="metric-value">{info['cpu_utilization']*100:.1f}%</div>
            <div class="{cpu_color}">Target: 60-80%</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Active Nodes</div>
            <div class="metric-value">{len(env.nodes)}</div>
        </div>
        """, unsafe_allow_html=True)
    with c4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">SLA Violations</div>
            <div class="metric-value">{info['deadline_violation_rate']*100:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)

def render_server_rack():
    st.markdown("### 🖥️ Active Server Rack")
    if not env.nodes:
        st.warning("Cluster is empty")
        return
    cols = st.columns(6)
    for i, node in enumerate(env.nodes):
        col = cols[i%6]
        used_cpu = sum(t["task"].required_cpu for t in env.running_tasks[i])
        load = used_cpu/node.capacity_cpu if node.capacity_cpu>0 else 0
        color = "#10B981" if load<0.5 else "#F59E0B" if load<0.85 else "#EF4444"
        with col:
            st.markdown(f"""
            <div class="node-box" style="background-color:{color};">
                {node.name}<br>{used_cpu:.1f}/{node.capacity_cpu} vCPU<br>{load*100:.0f}%
            </div>
            """, unsafe_allow_html=True)

def render_analytics():
    st.markdown("### 📊 Performance Analytics")
    if len(st.session_state.history)<2:
        st.caption("Waiting for data...")
        return
    df = st.session_state.history.tail(50)
    
    # CPU bar chart
    fig_cpu = px.bar(
        df, x='step', y='cpu',
        title="CPU Utilization per Step",
        labels={'cpu':'CPU Utilization'},
        color='cpu', color_continuous_scale='Viridis'
    )
    st.plotly_chart(fig_cpu, use_container_width=True)
    
    # Area chart for node types
    node_types = ['SmallNode','MediumNode','LargeNode','XLNode']
    node_counts = {nt: [] for nt in node_types}
    
    for step_idx in range(len(df)):
        counts = {nt: 0 for nt in node_types}
        for node in env.nodes:
            if node.name in node_types:
                counts[node.name] += 1
        for nt in node_types:
            node_counts[nt].append(counts[nt])
    
    node_df = pd.DataFrame(node_counts)
    node_df['step'] = df['step'].values
    
    fig_nodes_area = px.area(
        node_df, x='step', y=node_types,
        title="Active Nodes Composition Over Time",
        labels={'step':'Simulation Step', 'value':'Node Count'},
        color_discrete_map={
            'SmallNode':'#10B981',
            'MediumNode':'#3B82F6',
            'LargeNode':'#F59E0B',
            'XLNode':'#EF4444'
        }
    )
    st.plotly_chart(fig_nodes_area, use_container_width=True)

# =============================
# 4. SIMULATION LOGIC
# =============================
def run_step():
    if st.session_state.done:
        reset_env()
        return
    action, _ = model.predict(st.session_state.obs, deterministic=True)
    obs, reward, done, _, info = env.step(action)
    st.session_state.obs = obs
    st.session_state.done = done
    st.session_state.step_count +=1
    new_row = {
        'step':st.session_state.step_count,
        'latency':info.get('normalized_latency',0),
        'cpu':info.get('cpu_utilization',0),
        'nodes':len(env.nodes),
        'violations':info.get('deadline_violation_rate',0)
    }
    st.session_state.history = pd.concat([st.session_state.history,pd.DataFrame([new_row])],ignore_index=True)

def reset_env():
    st.session_state.env = ResourceEnv()
    st.session_state.obs,_ = st.session_state.env.reset()
    st.session_state.done=False
    st.session_state.history=pd.DataFrame(columns=['step','latency','cpu','nodes','violations'])
    st.session_state.step_count=0
    st.session_state.total_cost=0.0

# =============================
# 5. MAIN EXECUTION
# =============================
def main():
    speed, auto_run = render_sidebar()
    st.title("Nexus Cloud Controller")
    st.markdown("Monitor and control your AI-driven infrastructure in real-time.")
    kpi_container = st.empty()
    rack_container = st.empty()
    chart_container = st.empty()
    
    def update_view():
        if len(st.session_state.history)>0:
            last_info = {
                'normalized_latency':st.session_state.history['latency'].iloc[-1],
                'cpu_utilization':st.session_state.history['cpu'].iloc[-1],
                'deadline_violation_rate':st.session_state.history['violations'].iloc[-1],
                'drop_rate':0
            }
            with kpi_container.container(): render_kpis(last_info)
            with rack_container.container(): render_server_rack()
            with chart_container.container(): render_analytics()
        else:
            with kpi_container.container(): st.info("👋 Welcome. Start simulation from sidebar.")
    
    if auto_run:
        while not st.session_state.done:
            run_step()
            update_view()
            time.sleep(speed/1000)
    else:
        update_view()

if __name__=="__main__":
    main()

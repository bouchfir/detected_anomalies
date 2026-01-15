# phase1.py (version corrigée)
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import IsolationForest
from datetime import datetime
from sklearn.preprocessing import StandardScaler
import folium
from geopy.geocoders import Nominatim
import networkx as nx
import streamlit.components.v1 as components
import plotly.express as px
import plotly.graph_objects as go
from streamlit_folium import folium_static
import pydeck as pdk
import community as community_louvain  # python-louvain

st.set_page_config(layout="wide", page_title="Network Traffic Analyzer", page_icon="🌐")

@st.cache_data
def load_data(uploaded_file=None):
    if uploaded_file is not None:
        try:
            return pd.read_csv(uploaded_file, encoding='utf-8')
        except UnicodeDecodeError:
            return pd.read_csv(uploaded_file, encoding='windows-1252')
    else:
        st.warning("Please upload a CSV file to begin analysis.")
        st.stop()

@st.cache_data
def detect_anomalies(df):
    features = df[['bytes', 'duration']].copy()
    
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        features['hour'] = df['timestamp'].dt.hour
        features['day_of_week'] = df['timestamp'].dt.dayofweek
        features['minute'] = df['timestamp'].dt.minute
    
    if 'protocol' in df.columns:
        protocol_map = {proto: i for i, proto in enumerate(df['protocol'].unique())}
        features['protocol_encoded'] = df['protocol'].map(protocol_map)
    
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features.fillna(0))
    
    contamination = min(0.1, max(0.01, len(df[df['bytes'] > df['bytes'].quantile(0.99)]) / len(df)))
    clf = IsolationForest(n_estimators=150, contamination=contamination, random_state=42)
    clf.fit(scaled_features)
    df['anomaly_score'] = clf.decision_function(scaled_features)
    df['is_anomaly'] = clf.predict(scaled_features)
    df['anomaly_severity'] = pd.cut(df['anomaly_score'], bins=5, labels=['Low', 'Medium', 'High', 'Critical', 'Severe'])
    
    return df

@st.cache_data
def analyze_data(df):
    results = {}
    
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['hour'] = df['timestamp'].dt.hour
    df['minute'] = df['timestamp'].dt.minute

    results['minutely_traffic'] = df.groupby(['hour', 'minute']).size().reset_index(name='count')

    if 'is_anomaly' in df.columns:
        results['anomalies'] = df[df['is_anomaly'] == -1]
        results['normal'] = df[df['is_anomaly'] == 1]
        results['anomaly_stats'] = {
            'total': len(results['anomalies']),
            'percentage': len(results['anomalies']) / len(df) * 100,
            'by_severity': results['anomalies']['anomaly_severity'].value_counts().to_dict()
        }

    results['traffic_stats'] = {
        'total_bytes': df['bytes'].sum(),
        'peak_hour': df.groupby('hour')['bytes'].sum().idxmax()
    }

    return df, results

@st.cache_data
def create_network_graph(df):
    G = nx.Graph()
    for _, row in df.iterrows():
        G.add_node(row['source_ip'], type='source', size=10)
        G.add_node(row['destination_ip'], type='destination', size=5)
        G.add_edge(row['source_ip'], row['destination_ip'], 
                   weight=row['bytes']/1000, protocol=row['protocol'])
    
    partition = community_louvain.best_partition(G)
    nx.set_node_attributes(G, partition, 'group')
    pos = nx.spring_layout(G, k=0.5, iterations=50)
    
    edge_x, edge_y = [], []
    for edge in G.edges():
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
    
    edge_trace = go.Scatter(x=edge_x, y=edge_y, line=dict(width=1, color='#888'), hoverinfo='none', mode='lines')
    
    node_x, node_y, node_text, node_size, node_color = [], [], [], [], []
    for node in G.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        node_text.append(f"{node}<br>Connections: {G.degree[node]}")
        node_size.append(G.nodes[node]['size'])
        node_color.append(G.nodes[node]['group'])
    
    node_trace = go.Scatter(
        x=node_x, y=node_y, mode='markers+text', hoverinfo='text', textposition='top center',
        text=node_text,
        marker=dict(showscale=True, colorscale='Rainbow', size=node_size, color=node_color, line_width=2))
    
    fig = go.Figure(data=[edge_trace, node_trace],
                    layout=go.Layout(showlegend=False, hovermode='closest', margin=dict(b=0,l=0,r=0,t=0),
                                     height=800, xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                                     yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)))
    return fig

@st.cache_data
def create_geo_map(df):
    unique_ips = pd.concat([df['source_ip'], df['destination_ip']]).unique()
    geo_df = pd.DataFrame({
        'ip': unique_ips,
        'lat': np.random.uniform(-60, 70, len(unique_ips)),
        'lon': np.random.uniform(-180, 180, len(unique_ips)),
        'traffic': np.random.randint(1, 100, len(unique_ips))
    })
    
    return pdk.Deck(
        map_style='mapbox://styles/mapbox/dark-v10',
        initial_view_state=pdk.ViewState(latitude=20, longitude=0, zoom=1, pitch=50),
        layers=[
            pdk.Layer('HexagonLayer', data=geo_df, get_position='[lon, lat]', radius=200000,
                      elevation_scale=100, elevation_range=[0, 1000], pickable=True, extruded=True),
            pdk.Layer('ScatterplotLayer', data=geo_df, get_position='[lon, lat]',
                      get_color='[200, 30, 0, 160]', get_radius=100000),
        ],
        tooltip={'html': '<b>IP:</b> {ip}<br><b>Traffic:</b> {traffic}', 'style': {'color': 'white'}}
    )

@st.cache_data
def create_timeline(df):
    fig = px.scatter(df, x='timestamp', y='bytes', color='is_anomaly', size='duration',
                     hover_data=['source_ip', 'destination_ip', 'protocol'],
                     title="Network Activity Timeline with Anomalies",
                     color_discrete_map={-1: 'red', 1: 'blue'})
    fig.update_layout(xaxis_rangeslider_visible=True, hovermode='x unified', height=600)
    return fig

def create_dashboard(df, results):
    st.title("🌐 Advanced Network Traffic Analyzer")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Events", len(df))
    with col2:
        st.metric("Total Traffic (MB)", f"{results['traffic_stats']['total_bytes']/1e6:.2f}")
    with col3:
        st.metric("Peak Hour", f"{results['traffic_stats']['peak_hour']}:00")
    
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📈 Overview", "🕸️ Network Graph", "🌍 Geographic View",
        "⏱️ Timeline", "📊 Protocol Analysis", "🚨 Anomaly Center"
    ])
    
    with tab1:
        st.subheader("Data Overview")
        col1, col2 = st.columns([2, 1])
        with col1:
            st.plotly_chart(create_timeline(df), use_container_width=True, key="overview_timeline")
        with col2:
            df_sunburst = df.dropna(subset=['protocol', 'source_ip', 'bytes'])
            df_sunburst = df_sunburst[(df_sunburst['protocol'] != '') & (df_sunburst['source_ip'] != '')]
            if not df_sunburst.empty:
                fig = px.sunburst(df_sunburst, path=['protocol', 'source_ip'], values='bytes',
                                  title="Traffic Breakdown")
                st.plotly_chart(fig, use_container_width=True, key="sunburst")
            else:
                st.warning("Insufficient clean data to display the Sunburst chart.")
        st.plotly_chart(px.histogram(df, x='hour', nbins=24, title="Hourly Traffic Distribution"), 
                        use_container_width=True, key="hourly_hist")

    with tab2:
        st.subheader("Network Communication Patterns")
        st.plotly_chart(create_network_graph(df), use_container_width=True, key="network_graph")

    with tab3:
        st.subheader("Geographic Traffic Distribution")
        st.pydeck_chart(create_geo_map(df), key="geo_map")
        st.caption("Note: Locations are simulated for demonstration. Integrate with GeoIP for real locations.")
    
    with tab4:
        st.subheader("Interactive Timeline Analysis")
        st.plotly_chart(create_timeline(df), use_container_width=True, key="timeline_view")
    
    with tab5:
        st.subheader("Protocol-Level Analysis")
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(px.treemap(df, path=['protocol'], values='bytes',
                                       title="Protocol Traffic Volume"), 
                            use_container_width=True, key="protocol_treemap")
        with col2:
            st.plotly_chart(px.box(df, x='protocol', y='bytes', log_y=True,
                                   title="Bytes Distribution (Log Scale)"), 
                            use_container_width=True, key="protocol_box")
        st.plotly_chart(px.scatter(df, x='duration', y='bytes', color='protocol',
                                   log_x=True, log_y=True, title="Duration vs Bytes by Protocol"),
                        use_container_width=True, key="duration_bytes_scatter")
    
    with tab6:
        st.subheader("Anomaly Detection Center")
        if 'anomalies' in results:
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Anomalies", results['anomaly_stats']['total'])
            with col2:
                st.metric("Anomaly Rate", f"{results['anomaly_stats']['percentage']:.2f}%")
            with col3:
                st.metric("Most Common Severity", max(results['anomaly_stats']['by_severity'].items(), key=lambda x: x[1])[0])
            
            st.plotly_chart(px.scatter(results['anomalies'], x='timestamp', y='bytes',
                                       color='anomaly_severity', size='duration',
                                       hover_data=['source_ip', 'destination_ip', 'protocol'],
                                       title="Anomalous Events Timeline"), 
                           use_container_width=True, key="anomaly_timeline")
            
            st.subheader("Anomaly Details")
            st.dataframe(results['anomalies'].sort_values('anomaly_score', ascending=False).head(50)[[
                'timestamp', 'source_ip', 'destination_ip', 'protocol', 'bytes', 'duration', 'anomaly_severity'
            ]], height=400)
            
            st.download_button(label="📥 Download Full Anomaly Report",
                               data=results['anomalies'].to_csv(index=False),
                               file_name='network_anomalies_full_report.csv',
                               mime='text/csv')
        else:
            st.warning("No anomaly detection results available")

def main():
    st.sidebar.title("Data Upload")
    uploaded_file = st.sidebar.file_uploader("Upload network logs (CSV)", type=["csv"])
    
    if uploaded_file is not None:
        with st.spinner('Loading and analyzing data...'):
            df = load_data(uploaded_file)
            df = detect_anomalies(df)
            df, results = analyze_data(df)
        
        create_dashboard(df, results)
    else:
        st.info("Please upload a CSV file to begin analysis")

    st.sidebar.markdown("### About")
    st.sidebar.info(
        "This dashboard provides comprehensive network traffic analysis with "
        "anomaly detection capabilities. Upload your network logs in CSV format "
        "to get started."
    )

if __name__ == "__main__":
    main()

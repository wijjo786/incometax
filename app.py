"""
PIT Reform Optimization Engine
Production UI: supports Auto-Optimize and Policy Lab (User-Adjustable) modes.
Styled to match PRFS design system.
"""

import streamlit as st
import pandas as pd
import numpy as np
import io
import time
import importlib
import os
import base64

# Force reload of core logic
import src.solver
importlib.reload(src.solver)

from src.io import load_slab_data, load_grid_data, get_data_paths
from src.solver import (optimize_schedule, compute_metrics, _schedule_to_list,
                        validate_schedule, run_manual_simulation, optimize_schedule_constrained)
from src.viz import (build_heatmap_dataframe, plot_etr_heatmap,
                     plot_detr_heatmap, plot_etr_curve, plot_progressivity_slope)

# ───────────────────────── Page Config ─────────────────────────
st.set_page_config(
    page_title="PIT Reform Optimization Engine",
    layout="wide",
    page_icon="⚖️",
    initial_sidebar_state="expanded",
)

# ───────────────────────── DESIGN SYSTEM (matches PRFS) ─────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
    --primary-600: #2563EB;
    --primary-700: #1D4ED8;
    --accent-purple: #8B5CF6;
    --accent-teal: #14B8A6;
    --accent-orange: #F59E0B;
    --accent-rose: #F43F5E;

    --text-primary: #1F2937;
    --text-secondary: #4B5563;
    --text-tertiary: #6B7280;
    --text-muted: #9CA3AF;

    --bg-page: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%);
    --bg-sidebar: linear-gradient(180deg, #e3ebe6 0%, #cfdcd4 100%);
    --bg-sidebar-overlay: linear-gradient(180deg, rgba(255,255,255,0.6) 0%, rgba(255,255,255,0.45) 100%);

    --border-light: #F0F3F6;
    --border-medium: #E5E9ED;
    --border-strong: #D1D8DE;

    --success-bg: #ECFDF5;
    --success-text: #047857;
    --warning-bg: #FEF3C7;
    --warning-text: #92400E;
    --danger-bg: #FEE2E2;
    --danger-text: #991B1B;
    --info-bg: #EFF6FF;
    --info-text: #1E40AF;

    --space-1: 0.25rem;  --space-2: 0.5rem;   --space-3: 0.75rem;
    --space-4: 1rem;     --space-5: 1.25rem;  --space-6: 1.5rem;

    --transition-fast: 150ms cubic-bezier(0.4, 0, 0.2, 1);
    --transition-base: 250ms cubic-bezier(0.4, 0, 0.2, 1);

    --shadow-sm: 0 1px 3px 0 rgba(0,0,0,0.06);
    --shadow-md: 0 4px 6px -1px rgba(0,0,0,0.08);
    --shadow-lg: 0 10px 15px -3px rgba(0,0,0,0.08);
    --shadow-sidebar: 4px 0 20px rgba(0,0,0,0.08);

    --radius-md: 10px;
    --radius-lg: 14px;
    --radius-xl: 20px;
}

* { margin: 0; padding: 0; box-sizing: border-box; }

html, body, .stApp, .main, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    background: var(--bg-page) !important;
    color: var(--text-primary);
    -webkit-font-smoothing: antialiased;
}

#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header[data-testid="stHeader"] { background-color: transparent !important; }

.main .block-container {
    padding: 0rem 2.5rem 3rem;
    max-width: 1800px;
    margin: 0 auto;
    padding-top: 1rem !important;
    position: relative;
    z-index: 10;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: var(--bg-sidebar) !important;
    border-right: 1px solid var(--border-medium);
    box-shadow: var(--shadow-sidebar);
    position: relative;
    overflow: hidden;
}
section[data-testid="stSidebar"]::before {
    content: '';
    position: absolute;
    top: 0; left: 0;
    width: 100%; height: 100%;
    background: var(--bg-sidebar-overlay);
    z-index: 1;
}
section[data-testid="stSidebar"] > div:first-child {
    padding-top: 0rem;
    padding-bottom: 2rem;
    position: relative;
    z-index: 2;
}

/* Sidebar Branding */
.sidebar-brand {
    padding: 0 var(--space-6) var(--space-3);
    border-bottom: 2px solid rgba(255,255,255,0.4);
    margin-bottom: var(--space-4);
    position: relative;
    z-index: 2;
    text-align: center;
}
.sidebar-brand::after {
    content: '';
    position: absolute;
    bottom: -2px;
    left: var(--space-6); right: var(--space-6);
    height: 2px;
    background: linear-gradient(90deg, transparent, #60A5FA, #8B5CF6, transparent);
}
.brand-icon-large {
    width: 100px; height: 100px;
    display: flex; align-items: center; justify-content: center;
    overflow: hidden; flex-shrink: 0;
    margin: 1.25rem auto 0.75rem;
    background: none !important;
    border: none !important;
    box-shadow: none !important;
}
.brand-icon-large img { width: 100%; height: 100%; object-fit: contain; display: block; }
.brand-emoji {
    font-size: 3.5rem;
    line-height: 1;
    display: block;
    margin: 1.25rem auto 0.75rem;
    text-align: center;
}
.brand-text-container { text-align: center; margin-top: 0.25rem; margin-bottom: 0.5rem; }
.brand-name {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.3rem;
    font-weight: 800;
    color: #1e3a5f;
    line-height: 1.3;
    letter-spacing: -0.5px;
    margin: 0; padding: 0;
}
.brand-tagline {
    font-size: 0.7rem;
    font-weight: 600;
    color: var(--text-tertiary);
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-top: 0.2rem;
}

/* Sidebar Section Headers */
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    font-size: 0.6875rem !important;
    font-weight: 800 !important;
    color: var(--text-tertiary) !important;
    text-transform: uppercase !important;
    letter-spacing: 0.1em !important;
    margin: var(--space-5) var(--space-6) var(--space-3) !important;
    padding: 0 0 0 6px !important;
    background: transparent !important;
    border: none !important;
    border-left: 3px solid #60A5FA !important;
    position: relative;
    z-index: 2;
}

/* Sidebar Labels & Text */
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p {
    color: var(--text-secondary) !important;
    font-size: 0.875rem !important;
    font-weight: 500 !important;
    position: relative;
    z-index: 2;
}

/* Sidebar Inputs */
section[data-testid="stSidebar"] .stNumberInput input,
section[data-testid="stSidebar"] .stSelectbox select,
section[data-testid="stSidebar"] .stTextInput input {
    background: rgba(255,255,255,0.85) !important;
    backdrop-filter: blur(4px);
    border: 1.5px solid rgba(255,255,255,0.5) !important;
    color: var(--text-primary) !important;
    border-radius: var(--radius-md) !important;
    padding: var(--space-3) var(--space-4) !important;
    font-weight: 500 !important;
    transition: var(--transition-fast) !important;
    position: relative; z-index: 2;
}
section[data-testid="stSidebar"] .stNumberInput input:focus,
section[data-testid="stSidebar"] .stSelectbox select:focus {
    border-color: var(--primary-600) !important;
    box-shadow: 0 0 0 3px rgba(37,99,235,0.15) !important;
    outline: none !important;
    background: white !important;
}

/* Sidebar Radio Buttons */
section[data-testid="stSidebar"] [role="radiogroup"] label {
    background: rgba(255,255,255,0.85);
    backdrop-filter: blur(4px);
    border: 1.5px solid rgba(255,255,255,0.5);
    border-radius: var(--radius-md);
    padding: var(--space-3) var(--space-4);
    margin: var(--space-1) 0;
    color: var(--text-secondary) !important;
    font-weight: 500 !important;
    transition: var(--transition-fast);
    position: relative; z-index: 2;
}
section[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: rgba(255,255,255,0.95);
    border-color: #93C5FD;
    color: var(--primary-700) !important;
}
section[data-testid="stSidebar"] [role="radiogroup"] label[data-checked="true"] {
    background: white;
    border-color: var(--primary-600);
    color: var(--primary-700) !important;
    font-weight: 600 !important;
    box-shadow: var(--shadow-sm);
}

/* Sidebar Slider */
section[data-testid="stSidebar"] .stSlider {
    padding: var(--space-4) 0;
    position: relative; z-index: 2;
}

/* Sidebar Alerts */
section[data-testid="stSidebar"] .stAlert {
    background: rgba(255,255,255,0.85) !important;
    backdrop-filter: blur(4px);
    border: 1px solid rgba(255,255,255,0.5) !important;
    border-left: 3px solid var(--primary-600) !important;
    border-radius: var(--radius-md) !important;
    padding: var(--space-4) !important;
    position: relative; z-index: 2;
}

/* Sidebar Buttons */
section[data-testid="stSidebar"] .stButton > button {
    background: rgba(255,255,255,0.85);
    backdrop-filter: blur(4px);
    border: 1.5px solid rgba(255,255,255,0.5);
    color: var(--text-secondary);
    border-radius: var(--radius-md);
    padding: var(--space-3) var(--space-4);
    font-weight: 600;
    transition: var(--transition-fast);
    position: relative; z-index: 2;
    width: 100%;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    background: white;
    border-color: var(--primary-600);
    color: var(--primary-700);
    box-shadow: var(--shadow-sm);
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: linear-gradient(135deg, var(--primary-600) 0%, var(--primary-700) 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    box-shadow: 0 4px 12px rgba(37,99,235,0.35) !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"] p,
section[data-testid="stSidebar"] .stButton > button[kind="primary"] span,
section[data-testid="stSidebar"] .stButton > button[kind="primary"] div {
    color: #FFFFFF !important;
    font-weight: 700 !important;
    font-size: 0.9375rem !important;
    letter-spacing: 0.01em !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, var(--primary-700) 0%, #1e40af 100%) !important;
    box-shadow: 0 6px 18px rgba(37,99,235,0.45) !important;
    transform: translateY(-1px);
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover p,
section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover span {
    color: #FFFFFF !important;
}

/* Mode badge pill in sidebar */
.mode-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.35rem 0.75rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 0.5rem;
}
.mode-badge.auto {
    background: linear-gradient(135deg, #DBEAFE, #BFDBFE);
    color: var(--primary-700);
    border: 1px solid #93C5FD;
}
.mode-badge.lab {
    background: linear-gradient(135deg, #EDE9FE, #DDD6FE);
    color: #6D28D9;
    border: 1px solid #C4B5FD;
}

/* ── Executive Header ── */
.executive-header {
    background: linear-gradient(135deg, #EFF6FF 0%, #DBEAFE 50%, #E0E7FF 100%);
    border: 1px solid var(--border-light);
    border-radius: var(--radius-xl);
    padding: 2rem 2.5rem;
    margin: -1rem 0 2rem;
    box-shadow: var(--shadow-md);
    position: relative;
    overflow: hidden;
}
.executive-header::before {
    content: '';
    position: absolute;
    top: -50%; right: -30%;
    width: 500px; height: 500px;
    background: radial-gradient(circle, rgba(139,92,246,0.15) 0%, transparent 70%);
    pointer-events: none;
}
.header-content {
    display: flex;
    justify-content: space-between;
    align-items: center;
    position: relative;
    z-index: 1;
}
.header-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.875rem;
    font-weight: 700;
    color: var(--text-primary);
    margin-bottom: 0.5rem;
    letter-spacing: -0.02em;
}
.header-subtitle {
    font-size: 0.9375rem;
    color: var(--text-secondary);
    font-weight: 500;
}
.status-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.625rem;
    background: linear-gradient(135deg, #FFFFFF 0%, rgba(255,255,255,0.9) 100%);
    color: var(--success-text);
    padding: 0.875rem 1.5rem;
    border-radius: var(--radius-lg);
    font-size: 0.9375rem;
    font-weight: 600;
    border: 1px solid rgba(4,120,87,0.2);
    box-shadow: var(--shadow-md);
}
.status-indicator {
    width: 10px; height: 10px;
    background: var(--success-text);
    border-radius: 50%;
    animation: pulse 2s infinite;
    box-shadow: 0 0 0 4px rgba(4,120,87,0.2);
}
@keyframes pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.6; transform: scale(1.15); }
}

/* ── KPI Cards ── */
.kpi-card {
    background: linear-gradient(135deg, #EFF6FF 0%, #DBEAFE 100%);
    border: 1px solid #BFDBFE;
    border-radius: var(--radius-lg);
    padding: 1.5rem;
    box-shadow: var(--shadow-sm);
    transition: all 0.3s cubic-bezier(0.165, 0.84, 0.44, 1);
    position: relative;
    overflow: hidden;
}
.kpi-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, var(--primary-600) 0%, var(--accent-purple) 100%);
    transform: scaleX(0);
    transform-origin: left;
    transition: transform 0.3s cubic-bezier(0.165, 0.84, 0.44, 1);
    z-index: 1;
}
.kpi-card:hover {
    box-shadow: var(--shadow-lg);
    transform: translateY(-4px);
    border-color: #93C5FD;
    background: linear-gradient(135deg, #FFFFFF 0%, #EFF6FF 100%);
}
.kpi-card:hover::before { transform: scaleX(1); }

.kpi-card:nth-child(1) { background: linear-gradient(135deg, #EFF6FF 0%, #DBEAFE 100%); }
.kpi-card:nth-child(2) { background: linear-gradient(135deg, #F5F3FF 0%, #EDE9FE 100%); }
.kpi-card:nth-child(3) { background: linear-gradient(135deg, #ECFDF5 0%, #D1FAE5 100%); }
.kpi-card:nth-child(4) { background: linear-gradient(135deg, #FEF3C7 0%, #FDE68A 100%); }
.kpi-card:nth-child(1):hover { background: linear-gradient(135deg, #FFFFFF 0%, #EFF6FF 100%); }
.kpi-card:nth-child(2):hover { background: linear-gradient(135deg, #FFFFFF 0%, #F5F3FF 100%); }
.kpi-card:nth-child(3):hover { background: linear-gradient(135deg, #FFFFFF 0%, #ECFDF5 100%); }
.kpi-card:nth-child(4):hover { background: linear-gradient(135deg, #FFFFFF 0%, #FEF3C7 100%); }

.kpi-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    margin-bottom: 1.25rem;
}
.kpi-icon-wrapper {
    width: 52px; height: 52px;
    border-radius: var(--radius-lg);
    display: flex; align-items: center; justify-content: center;
    font-size: 1.5rem;
    box-shadow: var(--shadow-sm);
    transition: all 0.3s cubic-bezier(0.165, 0.84, 0.44, 1);
}
.kpi-card:hover .kpi-icon-wrapper {
    transform: scale(1.1) rotate(3deg);
    box-shadow: 0 6px 16px rgba(0,0,0,0.12);
}
.kpi-icon-wrapper.primary { background: linear-gradient(135deg, #DBEAFE 0%, #BFDBFE 100%); color: var(--primary-700); }
.kpi-icon-wrapper.purple  { background: linear-gradient(135deg, #EDE9FE 0%, #DDD6FE 100%); color: var(--accent-purple); }
.kpi-icon-wrapper.teal    { background: linear-gradient(135deg, #CCFBF1 0%, #99F6E4 100%); color: var(--accent-teal); }
.kpi-icon-wrapper.orange  { background: linear-gradient(135deg, #FEF3C7 0%, #FDE68A 100%); color: #D97706; }
.kpi-label {
    font-size: 0.8125rem;
    font-weight: 700;
    color: var(--text-tertiary);
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 0.25rem;
}
.kpi-value {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.875rem;
    font-weight: 700;
    color: var(--text-primary);
    margin-bottom: 0.75rem;
}
.kpi-trend {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.5rem 0.75rem;
    border-radius: var(--radius-md);
    font-size: 0.8125rem;
    font-weight: 700;
}
.kpi-trend.positive { background: var(--success-bg); color: var(--success-text); }
.kpi-trend.negative { background: var(--danger-bg);  color: var(--danger-text); }
.kpi-trend.neutral  { background: var(--info-bg);    color: var(--info-text); }
.kpi-trend.warning  { background: var(--warning-bg); color: var(--warning-text); }

/* ── Content Sections ── */
.content-section {
    background: linear-gradient(135deg, #FFFFFF 0%, #F9FAFB 100%);
    border: 1px solid var(--border-light);
    border-radius: var(--radius-lg);
    padding: 2rem;
    margin-bottom: 1.5rem;
    box-shadow: var(--shadow-sm);
    transition: box-shadow 0.3s ease;
    position: relative;
    overflow: hidden;
}
.content-section::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, var(--primary-600), var(--accent-purple), var(--accent-teal));
    z-index: 1;
}
.content-section:hover { box-shadow: var(--shadow-md); }

.section-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    padding: 1.25rem;
    background: linear-gradient(90deg, rgba(37,99,235,0.08) 0%, transparent 100%);
    margin: -2rem -2rem 1.5rem;
    border-radius: var(--radius-lg) var(--radius-lg) 0 0;
    border-bottom: 2px solid rgba(37,99,235,0.1);
    position: relative; z-index: 2;
}
.section-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.375rem;
    font-weight: 700;
    color: var(--text-primary);
    margin-bottom: 0.375rem;
}
.section-subtitle {
    font-size: 0.875rem;
    color: var(--text-secondary);
    font-weight: 500;
}
.section-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    background: linear-gradient(135deg, #FFFFFF 0%, #EFF6FF 100%);
    color: var(--primary-700);
    padding: 0.625rem 1rem;
    border-radius: var(--radius-md);
    font-size: 0.8125rem;
    font-weight: 600;
    border: 1px solid rgba(37,99,235,0.2);
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.75rem;
    background: linear-gradient(90deg, #EFF6FF 0%, #E0E7FF 50%, #EFF6FF 100%);
    border-bottom: 2px solid rgba(37,99,235,0.2);
    padding: 0.75rem;
    margin-bottom: 2rem;
    border-radius: var(--radius-lg);
}
.stTabs [data-baseweb="tab"] {
    padding: 0.875rem 1.5rem;
    font-weight: 600;
    color: var(--text-tertiary);
    border-radius: var(--radius-md);
    transition: all 0.2s ease;
}
.stTabs [data-baseweb="tab"]:hover {
    background: rgba(255,255,255,0.6);
    color: var(--primary-700);
}
.stTabs [aria-selected="true"] {
    color: var(--primary-700);
    background: linear-gradient(135deg, #FFFFFF 0%, #F0F9FF 100%);
    box-shadow: var(--shadow-md);
}

/* ── Tables ── */
div[data-testid="stDataFrame"], div.stDataFrame {
    background: white;
    border-radius: var(--radius-lg);
    box-shadow: var(--shadow-md);
    overflow: hidden;
    margin: 1.25rem 0;
    border: 1px solid var(--border-light);
    transition: box-shadow 0.3s ease;
}
div[data-testid="stDataFrame"]:hover,
div.stDataFrame:hover {
    box-shadow: var(--shadow-lg);
    border-color: #BFDBFE;
}

/* ── Alert / Warning banners ── */
.alert-warning {
    background: var(--warning-bg);
    border: 1px solid #FCD34D;
    border-left: 4px solid #F59E0B;
    border-radius: var(--radius-lg);
    padding: 1.25rem 1.5rem;
    margin: 1rem 0;
    display: flex;
    align-items: flex-start;
    gap: 0.875rem;
}
.alert-warning-icon {
    font-size: 1.375rem;
    flex-shrink: 0;
    margin-top: 0.125rem;
}
.alert-warning-text {
    font-size: 0.9375rem;
    color: var(--warning-text);
    font-weight: 500;
    line-height: 1.6;
}

.alert-success {
    background: var(--success-bg);
    border: 1px solid #A7F3D0;
    border-left: 4px solid #10B981;
    border-radius: var(--radius-lg);
    padding: 1.25rem 1.5rem;
    margin: 1rem 0;
    display: flex;
    align-items: flex-start;
    gap: 0.875rem;
}
.alert-success-text {
    font-size: 0.9375rem;
    color: var(--success-text);
    font-weight: 500;
    line-height: 1.6;
}

/* ── Slab table styling (st.table) ── */
table {
    width: 100%;
    border-collapse: separate;
    border-spacing: 0;
    font-size: 0.9375rem;
    background: white;
    border-radius: var(--radius-lg);
    overflow: hidden;
    box-shadow: var(--shadow-sm);
}
table thead tr th {
    background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%) !important;
    color: var(--text-primary) !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.8125rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.1em !important;
    padding: 1rem 1.25rem !important;
    border-bottom: 2px solid var(--border-medium) !important;
}
table tbody tr:nth-child(even) { background-color: #FAFBFC; }
table tbody tr:hover {
    background: linear-gradient(135deg, #f0f5ff 0%, #e6eeff 100%) !important;
}
table tbody td {
    padding: 0.875rem 1.25rem !important;
    font-weight: 500 !important;
    color: var(--text-primary) !important;
    border-bottom: 1px solid var(--border-light) !important;
    font-family: 'Inter', sans-serif !important;
}
table tbody td:last-child { border-bottom: none !important; }

/* ── Insight panel ── */
.insight-panel {
    background: linear-gradient(135deg, #EFF6FF 0%, #DBEAFE 50%, #E0E7FF 100%);
    border: 1px solid rgba(37,99,235,0.2);
    border-left: 4px solid var(--primary-600);
    border-radius: var(--radius-lg);
    padding: 1.75rem;
    margin: 1.5rem 0;
    box-shadow: var(--shadow-md);
    position: relative;
    overflow: hidden;
}
.insight-panel::before {
    content: '';
    position: absolute;
    top: -50%; right: -50%;
    width: 200%; height: 200%;
    background: radial-gradient(circle, rgba(37,99,235,0.08) 0%, transparent 70%);
    z-index: 0;
    pointer-events: none;
}
.insight-header {
    display: flex;
    align-items: center;
    gap: 1rem;
    margin-bottom: 1rem;
    position: relative; z-index: 1;
}
.insight-icon {
    width: 44px; height: 44px;
    background: linear-gradient(135deg, var(--primary-600) 0%, var(--accent-purple) 100%);
    color: white;
    border-radius: var(--radius-lg);
    display: flex; align-items: center; justify-content: center;
    font-size: 1.375rem;
    box-shadow: 0 4px 12px rgba(37,99,235,0.3);
}
.insight-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1rem;
    font-weight: 700;
    color: var(--primary-700);
}
.insight-content {
    font-size: 0.9375rem;
    color: var(--text-primary);
    line-height: 1.8;
    position: relative; z-index: 1;
}

/* ── Comparison table (base vs proposed) ── */
.delta-pos { color: #DC2626; font-weight: 700; }   /* rate went up */
.delta-neg { color: #059669; font-weight: 700; }   /* rate went down */
.delta-zero { color: var(--text-muted); }

/* ── Separator divider ── */
.section-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, var(--border-medium), transparent);
    margin: 1.75rem 0;
}

/* ── Data editor override ── */
div[data-testid="stDataEditor"] {
    border-radius: var(--radius-lg) !important;
    box-shadow: var(--shadow-md) !important;
    border: 1px solid var(--border-light) !important;
    overflow: hidden;
}

/* ── Responsive ── */
@media (max-width: 768px) {
    .executive-header { padding: 1.5rem 1.5rem; }
    .header-content { flex-direction: column; align-items: flex-start; gap: 1rem; }
    .section-header { flex-direction: column; align-items: flex-start; }
}
@media (prefers-reduced-motion: reduce) {
    * { transition: none !important; animation: none !important; }
}
</style>
""", unsafe_allow_html=True)

# ───────────────────────── Logo Helper ─────────────────────────

def get_sidebar_brand(logo_path="img.jpg"):
    """Render sidebar brand — uses logo if found, otherwise emoji fallback."""
    logo_variants = [logo_path, "img.png", "img.jpeg", "logo.jpg", "logo.png", "static/img.jpg"]
    logo_data = None
    used_path = None
    for p in logo_variants:
        if os.path.exists(p):
            try:
                with open(p, "rb") as f:
                    logo_data = base64.b64encode(f.read()).decode()
                    used_path = p
                    break
            except Exception:
                continue

    if logo_data:
        img_html = f'<div class="brand-icon-large"><img src="data:image/{used_path.split(".")[-1]};base64,{logo_data}" alt="Logo"></div>'
    else:
        img_html = '<div class="brand-emoji">⚖️</div>'

    return f"""
    <div class="sidebar-brand">
        {img_html}
        <div class="brand-text-container">
            <div class="brand-name">PIT Reform</div>
            <div class="brand-tagline">Optimization Engine</div>
        </div>
    </div>
    """

# ───────────────────────── Data Loading ─────────────────────────
slab_path, grid_path = get_data_paths()
try:
    df_slabs_agg = load_slab_data(slab_path)
    df_grid_baseline = load_grid_data(grid_path)
except Exception as e:
    st.error(f"Error loading data: {e}")
    st.stop()

# ───────────────────────── Session State ─────────────────────────
if "results" not in st.session_state:
    st.session_state.results = {}
if "lab_slabs" not in st.session_state:
    st.session_state.lab_slabs = None
if "auto_initialized" not in st.session_state:
    st.session_state.auto_initialized = False

# ───────────────────────── Helpers ─────────────────────────

def _norm(s):
    return str(s).lower().replace("-", " ").replace("_", " ").strip()

def _fmt_table(df):
    if df.empty:
        return df
    out = df.copy()
    if "upper_bound" in out.columns and "lower_bound" in out.columns:
        out = out[out["upper_bound"] > out["lower_bound"]].copy()
    out = out.reset_index(drop=True)

    def _rng(row):
        lo = f"{row['lower_bound']:,.0f}"
        hi = "Above" if not np.isfinite(row["upper_bound"]) else f"{row['upper_bound']:,.0f}"
        return f"{lo} – {hi}"

    out["Income Range"] = out.apply(_rng, axis=1)
    out["Marginal Rate"] = out["marginal_rate"].map("{:.2%}".format)
    return out[["Income Range", "Marginal Rate"]]

def _merged_table(base_df, prop_df):
    all_b = sorted(set(
        list(base_df["lower_bound"]) + list(prop_df["lower_bound"]) +
        [b for b in base_df["upper_bound"] if np.isfinite(b)] +
        [b for b in prop_df["upper_bound"] if np.isfinite(b)]
    ))
    rows = []
    for j in range(len(all_b)):
        lo = all_b[j]
        hi = all_b[j + 1] if j + 1 < len(all_b) else np.inf
        bm = base_df[(base_df["lower_bound"] <= lo) & (base_df["upper_bound"] > lo)]
        br = bm.iloc[0]["marginal_rate"] if not bm.empty else None
        pm = prop_df[(prop_df["lower_bound"] <= lo) & (prop_df["upper_bound"] > lo)]
        pr = pm.iloc[0]["marginal_rate"] if not pm.empty else None
        hi_s = "Above" if not np.isfinite(hi) else f"{hi:,.0f}"
        delta = "—"
        if br is not None and pr is not None:
            d = (pr - br) * 100
            delta = f"{d:+.2f} pp"
        rows.append({
            "Band": f"{lo:,.0f} – {hi_s}",
            "Base Rate": f"{br:.2%}" if br is not None else "—",
            "Proposed Rate": f"{pr:.2%}" if pr is not None else "—",
            "Δ Change": delta,
        })
    return pd.DataFrame(rows)

def _get_historical_data(grid_df, g_type, target_y):
    t_norm = "Salaried" if "salaried" in g_type.lower() and "non" not in g_type.lower() else "Non_Salaried"
    subset = grid_df[grid_df["Type_Tax"] == t_norm].sort_values("Annual Income")
    if subset.empty:
        return {}, {}
    etr_out, detr_out = {}, {}
    years = [("2018", "ETR_FY18"), ("2019", "ETR_FY19"), ("2023", "ETR_FY23"), ("2024", "ETR_FY24")]
    for label, col in years:
        if col in subset.columns:
            h_etr = np.interp(target_y, subset["Annual Income"], subset[col])
            etr_out[label] = h_etr
            detr_out[label] = np.diff(h_etr, prepend=0.0) * 100.0
    return etr_out, detr_out

# ───────────────────────── Sidebar ─────────────────────────
with st.sidebar:
    st.markdown(get_sidebar_brand(), unsafe_allow_html=True)

    st.markdown("### ⚙️ Design Mode")
    mode = st.radio(
        "Optimization Strategy",
        ["Auto Optimize", "Policy Lab"],
        help="Auto: System finds the best schedule. Lab: You design it.",
    )

    is_auto = mode == "Auto Optimize"
    mode_badge_class = "auto" if is_auto else "lab"
    mode_icon = "🚀" if is_auto else "🧪"
    st.markdown(
        f'<div class="mode-badge {mode_badge_class}">{mode_icon} {mode}</div>',
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown("### 📋 General Settings")

    years_avail = sorted(df_slabs_agg["year"].unique(), reverse=True)
    selected_year = st.selectbox("Baseline Year", years_avail)

    st.markdown("### 🎯 Revenue Target")
    uplift_target = st.slider("Target Uplift (%)", 0.0, 15.0, 0.0, 0.5,
                               help="Revenue increase to achieve over baseline")

    if is_auto:
        st.markdown("---")
        st.markdown("### 🔍 Optimization Scope")
        run_sal  = st.checkbox("Optimize Salaried",     value=True)
        run_nsal = st.checkbox("Optimize Non-Salaried", value=True)

        st.markdown("---")

        # ── Helper: run auto-optimization (shared by button + first-load) ──
        def _run_auto_optimize():
            st.session_state.results = {}
            y_grid = np.arange(0, 20_000_001, 100_000)
            groups = []
            if run_sal:  groups.append("Salaried")
            if run_nsal: groups.append("Non-Salaried")

            for g_type in groups:
                df_slabs_agg["_norm"] = df_slabs_agg["taxpayer_type"].apply(_norm)
                g_agg = df_slabs_agg[
                    (df_slabs_agg["year"] == selected_year) &
                    (df_slabs_agg["_norm"] == _norm(g_type))
                ].copy()
                if g_agg.empty:
                    continue
                total_tax = g_agg["normal_income_tax_920000"].sum()
                base_slabs = (
                    g_agg[["lower_bound", "upper_bound", "marginal_rate"]]
                    .drop_duplicates()
                    .sort_values("lower_bound")
                    .copy()
                )
                if base_slabs["marginal_rate"].max() > 1.0:
                    base_slabs["marginal_rate"] /= 100.0

                with st.spinner(f"⏳ Optimizing {g_type}…"):
                    t0 = time.time()
                    res = optimize_schedule(
                        g_agg, base_slabs, total_tax, y_grid,
                        total_tax * (1 + uplift_target / 100),
                    )
                    res.update({
                        "g_type": g_type,
                        "elapsed": time.time() - t0,
                        "base_slabs_df": base_slabs,
                    })
                    st.session_state.results[g_type] = res

            st.session_state.auto_initialized = True

        # Auto-run on first load (before user clicks anything)
        if not st.session_state.auto_initialized:
            _run_auto_optimize()

        if st.button("🚀 Re-Optimize Policy", type="primary"):
            _run_auto_optimize()
            st.success("✅ Optimization complete!")

    else:  # Policy Lab
        st.markdown("---")
        st.markdown("### 🧪 Policy Lab Setup")
        lab_type = st.selectbox("Taxpayer Type", ["Salaried", "Non-Salaried"])

        if "lab_type_active" not in st.session_state:
            st.session_state.lab_type_active = lab_type

        df_slabs_agg["_norm"] = df_slabs_agg["taxpayer_type"].apply(_norm)
        g_agg = df_slabs_agg[
            (df_slabs_agg["year"] == selected_year) &
            (df_slabs_agg["_norm"] == _norm(lab_type))
        ].copy()
        total_tax = g_agg["normal_income_tax_920000"].sum()
        base_slabs_raw = (
            g_agg[["lower_bound", "upper_bound", "marginal_rate"]]
            .drop_duplicates()
            .sort_values("lower_bound")
            .copy()
        )
        if base_slabs_raw["marginal_rate"].max() > 1.0:
            base_slabs_raw["marginal_rate"] /= 100.0
        base_list_calib = _schedule_to_list(base_slabs_raw)

        if st.session_state.lab_slabs is None or st.session_state.lab_type_active != lab_type:
            st.session_state.lab_slabs = (
                base_slabs_raw[base_slabs_raw["upper_bound"] > base_slabs_raw["lower_bound"]]
                .copy()
                .reset_index(drop=True)
            )
            st.session_state.lab_type_active = lab_type

        st.markdown("---")
        if st.button("🔄 Reset to Current Law"):
            st.session_state.lab_slabs = None
            st.rerun()

        st.info(
            "💡 **Policy Lab Guide**\n\n"
            "• **Double-click** a cell to edit\n"
            "• **Add Slabs**: Click '+' at the bottom\n"
            "• **Remove Slabs**: Select row → Delete\n"
            "• **Final Slab**: Leave upper bound empty"
        )

    # Dataset info footer
    st.markdown("---")
    st.markdown("### 📊 Dataset")
    st.info(
        f"**Baseline Year:** {selected_year}\n\n"
        f"**Tax Heads:** Salaried · Non-Salaried\n\n"
        f"**Mode:** {mode}"
    )

# ───────────────────────── HEADER ─────────────────────────
mode_display = "Auto-Optimize" if is_auto else "Policy Lab"
st.markdown(f"""
<div class="executive-header">
    <div class="header-content">
        <div>
            <div class="header-title">PIT Reform Optimization Engine</div>
            <div class="header-subtitle">
                Personal Income Tax Schedule Design &amp; Optimization •
                Progressivity Analysis • Revenue Simulation • Policy Comparison
            </div>
        </div>
        <div class="status-badge">
            <div class="status-indicator"></div>
            <span>{'🚀 ' if is_auto else '🧪 '}{mode_display} Active</span>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ───────────────────────── POLICY LAB EDITOR ─────────────────────────
if not is_auto:
    st.markdown(f"""
    <div class="content-section">
        <div class="section-header">
            <div>
                <div class="section-title">🧪 Policy Lab — {lab_type}</div>
                <div class="section-subtitle">Design your tax schedule below — changes apply instantly</div>
            </div>
            <div class="section-badge">✏️ Live Editor</div>
        </div>
    """, unsafe_allow_html=True)

    edited_df = st.data_editor(
        st.session_state.lab_slabs,
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "lower_bound": st.column_config.NumberColumn(
                "Lower Bound (PKR)", format="%d", min_value=0
            ),
            "upper_bound": st.column_config.NumberColumn(
                "Upper Bound (PKR)", format="%d"
            ),
            "marginal_rate": st.column_config.NumberColumn(
                "Tax Rate (0–1)", format="%.4f", min_value=0.0, max_value=1.0
            ),
        },
    )

    # Enforce contiguity and last-slab infinity
    if not edited_df.empty:
        edited_df = edited_df.sort_values("lower_bound").reset_index(drop=True)
        last_idx = edited_df.index[-1]
        val = edited_df.loc[last_idx, "upper_bound"]
        if pd.isna(val) or val > 500_000_000 or val <= edited_df.loc[last_idx, "lower_bound"]:
            edited_df.loc[last_idx, "upper_bound"] = np.inf
        for i in range(1, len(edited_df)):
            edited_df.loc[i - 1, "upper_bound"] = edited_df.loc[i, "lower_bound"]

    st.session_state.lab_slabs = edited_df

    if not edited_df.empty:
        refine_col, _ = st.columns([1, 3])
        with refine_col:
            if st.button("🪄 Refine Within My Slab Structure"):
                y_grid = np.arange(0, 20_000_001, 100_000)
                sch_list = _schedule_to_list(edited_df)
                with st.spinner("Refining rates…"):
                    res = optimize_schedule_constrained(
                        g_agg, sch_list,
                        total_tax * (1 + uplift_target / 100),
                        y_grid, base_list=base_list_calib,
                    )
                    res.update({
                        "g_type": lab_type, "elapsed": 0.1,
                        "base_slabs_df": base_slabs_raw,
                    })
                    st.session_state.results = {lab_type: res}
                    st.session_state.lab_slabs = res["schedule_df"]
                    st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)

    # Instant simulation
    if edited_df.empty:
        st.warning("⚠️ Please add at least one tax slab.")
        st.session_state.results = {}
    else:
        sch_list = _schedule_to_list(edited_df)
        is_v, err = validate_schedule(sch_list)
        if not is_v:
            st.markdown(f"""
            <div class="alert-warning">
                <div class="alert-warning-icon">⚠️</div>
                <div class="alert-warning-text"><strong>Invalid Schedule:</strong> {err}</div>
            </div>
            """, unsafe_allow_html=True)
            st.session_state.results = {}
        else:
            y_grid = np.arange(0, 20_000_001, 100_000)
            res = run_manual_simulation(
                sch_list, g_agg, y_grid, total_tax, base_list=base_list_calib
            )
            res.update({
                "g_type": lab_type, "elapsed": 0.0,
                "base_slabs_df": base_slabs_raw,
            })
            st.session_state.results = {lab_type: res}

# ───────────────────────── RESULTS DASHBOARD ─────────────────────────
results = st.session_state.results

if not results:
    # Empty state
    st.markdown("""
    <div class="insight-panel">
        <div class="insight-header">
            <div class="insight-icon">💡</div>
            <div class="insight-title">Getting Started</div>
        </div>
        <div class="insight-content">
            <strong>Auto Optimize:</strong> Click <em>Auto-Optimize Policy</em> in the sidebar to let the engine
            find the revenue-maximizing schedule subject to your progressivity constraints.<br><br>
            <strong>Policy Lab:</strong> Switch to <em>Policy Lab</em> mode, design your own slab structure,
            and see results update in real time.
        </div>
    </div>
    """, unsafe_allow_html=True)

else:
    tab_labels = list(results.keys())
    tabs = st.tabs([f"{'👔' if 'Non' not in g else '🏢'} {g}" for g in tab_labels])

    for i, g_type in enumerate(tab_labels):
        res = results[g_type]
        m        = res["metrics"]
        bm       = compute_metrics(_schedule_to_list(res["base_slabs_df"]), m["y"])
        rev      = m["revenue"]
        base_rev = res["base_revenue"]
        uplift   = (rev - base_rev) / base_rev if base_rev > 0 else 0
        elapsed  = res.get("elapsed", 0)

        with tabs[i]:

            # Revenue safety alert
            if uplift < -0.001:
                st.markdown(f"""
                <div class="alert-warning">
                    <div class="alert-warning-icon">⚠️</div>
                    <div class="alert-warning-text">
                        <strong>Revenue Below Baseline</strong> — Proposed schedule yields
                        PKR {rev/1e9:,.1f}B vs baseline PKR {base_rev/1e9:,.1f}B.
                        This policy is <strong>fiscally unsafe</strong>.
                    </div>
                </div>
                """, unsafe_allow_html=True)
            elif uplift >= 0:
                elapsed_note = f" Optimized in {elapsed:.1f}s." if elapsed > 0.1 else ""
                st.markdown(
                    f'<div class="alert-success">'
                    f'<div style="font-size:1.375rem;flex-shrink:0;">✅</div>'
                    f'<div class="alert-success-text">'
                    f'Schedule is <strong>fiscally safe</strong> — revenue uplift of '
                    f'<strong>{uplift:+.2%}</strong> over baseline.{elapsed_note}'
                    f'</div></div>',
                    unsafe_allow_html=True,
                )

            # ── KPI Row ──
            col1, col2, col3, col4 = st.columns(4)
            trend_class = "positive" if uplift >= 0 else "negative"
            trend_sym   = "↗" if uplift >= 0 else "↘"

            with col1:
                st.markdown(f"""
                <div class="kpi-card">
                    <div class="kpi-header"><div class="kpi-icon-wrapper primary">🏦</div></div>
                    <div class="kpi-label">Base Revenue</div>
                    <div class="kpi-value">PKR {base_rev/1e9:,.1f}B</div>
                    <div class="kpi-trend neutral">FY {selected_year} Actual</div>
                </div>""", unsafe_allow_html=True)

            with col2:
                st.markdown(f"""
                <div class="kpi-card">
                    <div class="kpi-header"><div class="kpi-icon-wrapper purple">📈</div></div>
                    <div class="kpi-label">Proposed Revenue</div>
                    <div class="kpi-value">PKR {rev/1e9:,.1f}B</div>
                    <div class="kpi-trend {trend_class}">{trend_sym} {uplift:+.2%}</div>
                </div>""", unsafe_allow_html=True)

            with col3:
                top1 = m.get("top_1pct_share", 0)
                st.markdown(f"""
                <div class="kpi-card">
                    <div class="kpi-header"><div class="kpi-icon-wrapper teal">🎯</div></div>
                    <div class="kpi-label">Top 1% Tax Share</div>
                    <div class="kpi-value">{top1:.1%}</div>
                    <div class="kpi-trend neutral">Progressivity Signal</div>
                </div>""", unsafe_allow_html=True)

            with col4:
                avg_etr = m.get("avg_etr", 0)
                st.markdown(f"""
                <div class="kpi-card">
                    <div class="kpi-header"><div class="kpi-icon-wrapper orange">⚖️</div></div>
                    <div class="kpi-label">Avg Effective Rate</div>
                    <div class="kpi-value">{avg_etr:.2%}</div>
                    <div class="kpi-trend neutral">Population Weighted</div>
                </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # ── Inner Tabs ──
            t_ana, t_cmp = st.tabs(["📊 Analysis & Heatmaps", "📋 Schedule Comparison"])

            # ─── Analysis Tab ───
            with t_ana:
                stage_label = res.get("stage_selected", "Optimized")

                st.markdown(f"""
                <div class="content-section">
                    <div class="section-header">
                        <div>
                            <div class="section-title">Effective Tax Rate Heatmap</div>
                            <div class="section-subtitle">Proposed vs Baseline ETR across the income distribution</div>
                        </div>
                        <div class="section-badge">🏆 {stage_label}</div>
                    </div>
                """, unsafe_allow_html=True)

                y_grid = m["y"]
                etr_hist, detr_hist = _get_historical_data(df_grid_baseline, g_type, y_grid)
                cmap = "Viridis" if "non" not in g_type.lower() else "Inferno"

                fig_etr = plot_etr_heatmap(
                    build_heatmap_dataframe(m["etr"], y_grid, bm["etr"]),
                    colorscale=cmap,
                )
                st.plotly_chart(fig_etr, use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)

                st.markdown("""
                <div class="content-section">
                    <div class="section-header">
                        <div>
                            <div class="section-title">Δ Effective Tax Rate Heatmap</div>
                            <div class="section-subtitle">Change in ETR relative to baseline at each income point</div>
                        </div>
                        <div class="section-badge">📉 Delta Analysis</div>
                    </div>
                """, unsafe_allow_html=True)

                fig_detr = plot_detr_heatmap(
                    build_heatmap_dataframe(m["delta_etr"], y_grid, bm["delta_etr"]),
                    colorscale=cmap,
                )
                st.plotly_chart(fig_detr, use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)

                with st.expander("📈 Advanced Policy Charts", expanded=False):
                    from src.viz import plot_staircase_rates, plot_revenue_contribution

                    ca, cb = st.columns(2)
                    with ca:
                        st.plotly_chart(
                            plot_staircase_rates(m, res["schedule_list"]),
                            use_container_width=True,
                        )
                    with cb:
                        st.plotly_chart(
                            plot_revenue_contribution(res["agg_df"], res["schedule_list"]),
                            use_container_width=True,
                        )

                    st.plotly_chart(
                        plot_progressivity_slope(m, bm),
                        use_container_width=True,
                    )
                    st.plotly_chart(
                        plot_etr_curve(
                            m, bm,
                            historical_benchmarks=etr_hist,
                            title=f"{g_type} — ETR Comparison",
                        ),
                        use_container_width=True,
                    )

                # Insight panel
                delta_rev = rev - base_rev
                st.markdown(f"""
                <div class="insight-panel">
                    <div class="insight-header">
                        <div class="insight-icon">💡</div>
                        <div class="insight-title">Policy Insight — {g_type}</div>
                    </div>
                    <div class="insight-content">
                        The <strong>{stage_label}</strong> schedule produces a revenue of
                        <strong>PKR {rev/1e9:,.1f}B</strong> versus a baseline of
                        <strong>PKR {base_rev/1e9:,.1f}B</strong>, representing a
                        <strong>{uplift:+.2%}</strong> change
                        ({'+' if delta_rev >= 0 else ''}PKR {delta_rev/1e9:,.1f}B).
                        The top 1% of taxpayers bear <strong>{top1:.1%}</strong> of the total tax burden,
                        and the population-weighted average effective rate is <strong>{avg_etr:.2%}</strong>.
                    </div>
                </div>
                """, unsafe_allow_html=True)

            # ─── Comparison Tab ───
            with t_cmp:
                st.markdown("""
                <div class="content-section">
                    <div class="section-header">
                        <div>
                            <div class="section-title">Schedule Comparison</div>
                            <div class="section-subtitle">Side-by-side view of current law vs proposed schedule</div>
                        </div>
                        <div class="section-badge">📋 Slab Detail</div>
                    </div>
                """, unsafe_allow_html=True)

                cb_col, cp_col = st.columns(2)
                with cb_col:
                    st.markdown("#### 🏛️ Current Law")
                    st.table(_fmt_table(res["base_slabs_df"]))
                with cp_col:
                    st.markdown("#### 🧪 Proposed Schedule")
                    st.table(_fmt_table(res["schedule_df"]))

                st.markdown("</div>", unsafe_allow_html=True)

                st.markdown("""
                <div class="content-section">
                    <div class="section-header">
                        <div>
                            <div class="section-title">Transition View</div>
                            <div class="section-subtitle">Detailed band-by-band comparison with rate changes</div>
                        </div>
                        <div class="section-badge">🔄 Delta Table</div>
                    </div>
                """, unsafe_allow_html=True)

                merged = _merged_table(res["base_slabs_df"], res["schedule_df"])
                st.dataframe(merged, use_container_width=True, hide_index=True)
                st.markdown("</div>", unsafe_allow_html=True)
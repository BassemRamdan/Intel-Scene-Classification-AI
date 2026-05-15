import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import streamlit as st
import glob
import json
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
from matplotlib.gridspec import GridSpec
from PIL import Image
import random
import torch.nn.functional as F
from torchvision import transforms
import base64
from io import BytesIO

# Uncomment and adjust if model_utils is in scope:
# from model_utils import SimpleCNN, SimpleFFNN, predict_image

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
CLASSES     = sorted(['buildings', 'forest', 'glacier', 'mountain', 'sea', 'street'])
CLASS_ICONS = {
    'buildings': '🏢', 'forest': '🌲', 'glacier': '🧊',
    'mountain': '⛰️',  'sea': '🌊',    'street': '🛣️'
}
CLASS_COLORS = {
    'buildings': '#FF6B6B', 'forest': '#51CF66', 'glacier': '#74C0FC',
    'mountain':  '#FAB005', 'sea':    '#4DABF7', 'street':  '#F06595'
}
DEVICE    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DATA_DIR  = '../data/seg_train/seg_train'
MODELS_DIR = '../models'

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Intel Scene AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────────────────────
# PREMIUM CSS  (Bootstrap 5 + custom design system)
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<!-- Bootstrap 5 -->
<link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" rel="stylesheet">
<!-- Bootstrap Icons -->
<link href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.3/font/bootstrap-icons.css" rel="stylesheet">
<!-- Google Fonts: Syne (display) + DM Sans (body) -->
<link href="https://fonts.googleapis.com/css2?family=Syne:wght@400;500;600;700;800&family=DM+Sans:ital,wght@0,300;0,400;0,500;0,600;1,400&display=swap" rel="stylesheet">

<style>
/* ══════════════════════════════════════════════════
   DESIGN TOKENS
══════════════════════════════════════════════════ */
:root {
  --bg-base:        #06070d;
  --bg-surface:     #0d0f1a;
  --bg-raised:      #131629;
  --bg-overlay:     #1a1e35;

  --border-subtle:  rgba(255,255,255,0.06);
  --border-med:     rgba(255,255,255,0.10);

  --accent-1:       #7C3AED;   /* violet */
  --accent-2:       #06B6D4;   /* cyan   */
  --accent-3:       #F59E0B;   /* amber  */
  --accent-4:       #10B981;   /* emerald*/
  --accent-danger:  #EF4444;

  --gradient-hero:  linear-gradient(135deg, #7C3AED 0%, #06B6D4 100%);
  --gradient-warm:  linear-gradient(135deg, #F59E0B 0%, #EF4444 100%);
  --gradient-cool:  linear-gradient(135deg, #06B6D4 0%, #10B981 100%);

  --text-primary:   #F1F3FC;
  --text-secondary: #8B93B8;
  --text-muted:     #525875;

  --radius-sm:  8px;
  --radius-md:  14px;
  --radius-lg:  20px;
  --radius-xl:  28px;

  --shadow-glow-violet: 0 0 40px rgba(124,58,237,0.25);
  --shadow-glow-cyan:   0 0 40px rgba(6,182,212,0.20);
  --shadow-card:        0 4px 24px rgba(0,0,0,0.5);

  --font-display: 'Syne', sans-serif;
  --font-body:    'DM Sans', sans-serif;
}

/* ══════════════════════════════════════════════════
   RESET / BASE
══════════════════════════════════════════════════ */
*, *::before, *::after { box-sizing: border-box; }

html, body,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
.stApp {
  background: var(--bg-base) !important;
  color: var(--text-primary) !important;
  font-family: var(--font-body) !important;
}

/* Hide Streamlit chrome */
#MainMenu, footer { visibility: hidden !important; display: none !important; }
header, [data-testid="stHeader"] { 
    background: transparent !important; 
    z-index: 999999 !important; 
    pointer-events: auto !important; 
}
[data-testid="collapsedControl"], 
[data-testid="stSidebarCollapsedControl"] { 
    visibility: visible !important; 
    display: block !important; 
    color: #ffffff !important; 
    background: rgba(124,58,237,0.3) !important;
    border-radius: 8px !important;
    z-index: 999999 !important; 
}

/* Remove default top padding */
.block-container { padding-top: 1.5rem !important; padding-bottom: 3rem !important; max-width: 1400px !important; }

/* ══════════════════════════════════════════════════
   ANIMATED BACKGROUND MESH
══════════════════════════════════════════════════ */
[data-testid="stAppViewContainer"]::before {
  content: '';
  position: fixed; inset: 0; z-index: 0; pointer-events: none;
  background:
    radial-gradient(ellipse 80% 60% at 10% 10%,  rgba(124,58,237,0.12) 0%, transparent 60%),
    radial-gradient(ellipse 60% 50% at 90% 80%,  rgba(6,182,212,0.10) 0%, transparent 60%),
    radial-gradient(ellipse 40% 40% at 50% 40%,  rgba(16,185,129,0.06) 0%, transparent 60%);
  animation: meshDrift 18s ease-in-out infinite alternate;
}
@keyframes meshDrift {
  0%   { opacity: 1; transform: scale(1) translateY(0); }
  100% { opacity: 0.8; transform: scale(1.05) translateY(-20px); }
}

/* ══════════════════════════════════════════════════
   SIDEBAR
══════════════════════════════════════════════════ */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0d0f1a 0%, #06070d 100%) !important;
  border-right: 1px solid var(--border-subtle) !important;
  padding-top: 0 !important;
}
[data-testid="stSidebar"] > div:first-child { padding: 0 !important; }

.sidebar-brand {
  padding: 28px 20px 24px;
  border-bottom: 1px solid var(--border-subtle);
  margin-bottom: 16px;
}
.sidebar-brand .brand-logo {
  width: 44px; height: 44px; border-radius: 12px;
  background: var(--gradient-hero);
  display: flex; align-items: center; justify-content: center;
  font-size: 1.4rem; margin-bottom: 12px;
  box-shadow: var(--shadow-glow-violet);
}
.sidebar-brand .brand-name {
  font-family: var(--font-display) !important;
  font-size: 1.15rem; font-weight: 700;
  color: var(--text-primary);
  letter-spacing: -0.02em; line-height: 1.2;
}
.sidebar-brand .brand-sub {
  font-size: 0.72rem; font-weight: 500;
  color: var(--text-muted);
  text-transform: uppercase; letter-spacing: 0.12em; margin-top: 2px;
}

.nav-section-label {
  font-size: 0.65rem; font-weight: 700;
  color: var(--text-muted);
  text-transform: uppercase; letter-spacing: 0.14em;
  padding: 0 20px; margin: 8px 0 4px;
}

.nav-item {
  display: flex; align-items: center; gap: 12px;
  padding: 11px 20px; margin: 2px 10px;
  border-radius: var(--radius-sm);
  cursor: pointer; transition: all 0.18s ease;
  color: var(--text-secondary); font-weight: 500;
  font-size: 0.88rem; text-decoration: none;
  border: 1px solid transparent;
  font-family: var(--font-body);
}
.nav-item:hover {
  background: rgba(124,58,237,0.12);
  color: var(--text-primary);
  border-color: rgba(124,58,237,0.2);
}
.nav-item.active {
  background: linear-gradient(90deg, rgba(124,58,237,0.22) 0%, rgba(6,182,212,0.10) 100%);
  color: #fff; border-color: rgba(124,58,237,0.35);
  box-shadow: 0 2px 12px rgba(124,58,237,0.18);
}
.nav-item.active .nav-icon { color: var(--accent-2); }
.nav-icon {
  width: 30px; height: 30px;
  display: flex; align-items: center; justify-content: center;
  border-radius: 8px; background: rgba(255,255,255,0.05);
  font-size: 0.9rem; flex-shrink: 0;
  transition: background 0.18s;
}
.nav-item.active .nav-icon { background: rgba(124,58,237,0.25); }

.sidebar-footer {
  padding: 16px 20px;
  margin-top: auto;
  border-top: 1px solid var(--border-subtle);
}
.device-badge {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 5px 10px; border-radius: 20px;
  background: rgba(16,185,129,0.12); border: 1px solid rgba(16,185,129,0.25);
  font-size: 0.75rem; color: var(--accent-4); font-weight: 600;
}
.device-badge::before {
  content: ''; width: 7px; height: 7px; border-radius: 50%;
  background: var(--accent-4);
  animation: pulse 2s infinite;
}
@keyframes pulse {
  0%, 100% { opacity: 1; box-shadow: 0 0 0 0 rgba(16,185,129,0.4); }
  50% { opacity: 0.7; box-shadow: 0 0 0 5px rgba(16,185,129,0); }
}

/* ══════════════════════════════════════════════════
   STREAMLIT BUTTON OVERRIDES (nav)
══════════════════════════════════════════════════ */
[data-testid="stSidebar"] div.stButton > button {
  background: transparent !important;
  color: var(--text-secondary) !important;
  border: 1px solid transparent !important;
  border-radius: var(--radius-sm) !important;
  padding: 10px 16px !important;
  font-family: var(--font-body) !important;
  font-size: 0.875rem !important; font-weight: 500 !important;
  width: 100% !important; text-align: left !important;
  transition: all 0.18s ease !important;
  box-shadow: none !important;
}
[data-testid="stSidebar"] div.stButton > button:hover {
  background: rgba(124,58,237,0.12) !important;
  color: var(--text-primary) !important;
  border-color: rgba(124,58,237,0.2) !important;
}

/* Main area buttons */
.main-area div.stButton > button {
  background: linear-gradient(135deg, var(--accent-1), var(--accent-2)) !important;
  color: #fff !important; border: none !important;
  border-radius: var(--radius-sm) !important;
  padding: 10px 22px !important;
  font-family: var(--font-body) !important;
  font-size: 0.88rem !important; font-weight: 600 !important;
  transition: all 0.2s ease !important;
  box-shadow: 0 4px 15px rgba(124,58,237,0.3) !important;
}
.main-area div.stButton > button:hover {
  transform: translateY(-2px) !important;
  box-shadow: 0 6px 22px rgba(124,58,237,0.45) !important;
}

/* Model toggle buttons */
.model-toggle div.stButton > button {
  background: var(--bg-raised) !important;
  color: var(--text-secondary) !important;
  border: 1px solid var(--border-med) !important;
  border-radius: 30px !important;
  padding: 8px 20px !important;
  font-weight: 600 !important; font-size: 0.82rem !important;
  transition: all 0.18s !important; box-shadow: none !important;
}
.model-toggle div.stButton > button:hover {
  background: rgba(124,58,237,0.15) !important;
  border-color: var(--accent-1) !important;
  color: var(--text-primary) !important;
  transform: none !important; box-shadow: none !important;
}

/* ══════════════════════════════════════════════════
   PAGE HEADER
══════════════════════════════════════════════════ */
.page-header {
  display: flex; align-items: flex-end; justify-content: space-between;
  margin-bottom: 32px; padding-bottom: 20px;
  border-bottom: 1px solid var(--border-subtle);
}
.page-title-wrap {}
.page-eyebrow {
  font-size: 0.7rem; font-weight: 700; letter-spacing: 0.15em;
  text-transform: uppercase;
  background: var(--gradient-hero);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  margin-bottom: 6px;
}
.page-title {
  font-family: var(--font-display) !important;
  font-size: 2.1rem; font-weight: 800;
  color: var(--text-primary); letter-spacing: -0.03em; line-height: 1.1;
  margin: 0;
}
.page-subtitle { color: var(--text-secondary); font-size: 0.9rem; margin-top: 6px; }

/* ══════════════════════════════════════════════════
   KPI CARDS
══════════════════════════════════════════════════ */
.kpi-card {
  background: var(--bg-raised);
  border: 1px solid var(--border-subtle);
  border-radius: var(--radius-lg);
  padding: 22px 24px;
  position: relative; overflow: hidden;
  transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
  cursor: default;
}
.kpi-card::before {
  content: '';
  position: absolute; top: 0; left: 0; right: 0; height: 3px;
  border-radius: var(--radius-lg) var(--radius-lg) 0 0;
}
.kpi-card.violet::before { background: var(--gradient-hero); }
.kpi-card.cyan::before   { background: var(--gradient-cool); }
.kpi-card.amber::before  { background: var(--gradient-warm); }
.kpi-card.green::before  { background: linear-gradient(90deg, #10B981, #06B6D4); }
.kpi-card:hover { transform: translateY(-5px); border-color: var(--border-med); box-shadow: var(--shadow-card); }

.kpi-icon {
  width: 40px; height: 40px; border-radius: 10px;
  display: flex; align-items: center; justify-content: center;
  font-size: 1.1rem; margin-bottom: 14px;
}
.kpi-card.violet .kpi-icon { background: rgba(124,58,237,0.15); }
.kpi-card.cyan   .kpi-icon { background: rgba(6,182,212,0.15); }
.kpi-card.amber  .kpi-icon { background: rgba(245,158,11,0.15); }
.kpi-card.green  .kpi-icon { background: rgba(16,185,129,0.15); }

.kpi-value {
  font-family: var(--font-display) !important;
  font-size: 2.2rem; font-weight: 800;
  letter-spacing: -0.04em; line-height: 1;
  margin-bottom: 4px;
}
.kpi-card.violet .kpi-value { color: #A78BFA; }
.kpi-card.cyan   .kpi-value { color: var(--accent-2); }
.kpi-card.amber  .kpi-value { color: var(--accent-3); }
.kpi-card.green  .kpi-value { color: var(--accent-4); }
.kpi-label { font-size: 0.8rem; font-weight: 600; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.08em; }
.kpi-trend {
  position: absolute; top: 18px; right: 18px;
  font-size: 0.72rem; font-weight: 600; padding: 3px 8px;
  border-radius: 20px;
}
.kpi-trend.up   { background: rgba(16,185,129,0.15); color: var(--accent-4); }
.kpi-trend.info { background: rgba(6,182,212,0.15); color: var(--accent-2); }

/* ══════════════════════════════════════════════════
   SECTION CARDS
══════════════════════════════════════════════════ */
.section-card {
  background: var(--bg-surface);
  border: 1px solid var(--border-subtle);
  border-radius: var(--radius-xl);
  padding: 28px 30px;
  position: relative; overflow: hidden;
}
.section-card-header {
  display: flex; align-items: center; justify-content: space-between;
  margin-bottom: 22px;
}
.section-card-title {
  font-family: var(--font-display) !important;
  font-size: 1.05rem; font-weight: 700; color: var(--text-primary);
  letter-spacing: -0.01em; display: flex; align-items: center; gap: 10px;
}
.section-pill {
  font-size: 0.68rem; font-weight: 700; letter-spacing: 0.08em;
  text-transform: uppercase; padding: 4px 10px; border-radius: 20px;
  background: rgba(124,58,237,0.15); color: var(--accent-1);
  border: 1px solid rgba(124,58,237,0.25);
}

/* ══════════════════════════════════════════════════
   IMAGE GRID
══════════════════════════════════════════════════ */
.img-grid-item {
  position: relative; border-radius: var(--radius-md); overflow: hidden;
  aspect-ratio: 1; transition: transform 0.22s ease;
  border: 1px solid var(--border-subtle);
}
.img-grid-item:hover { transform: scale(1.03); border-color: var(--border-med); }
.img-grid-item img { width: 100%; height: 100%; object-fit: cover; display: block; }
.img-badge {
  position: absolute; bottom: 8px; left: 8px;
  background: rgba(6,7,13,0.8); backdrop-filter: blur(8px);
  -webkit-backdrop-filter: blur(8px);
  border: 1px solid rgba(255,255,255,0.08);
  color: #fff; padding: 5px 10px; border-radius: 8px;
  font-size: 0.75rem; font-weight: 700; letter-spacing: 0.03em;
}

/* ══════════════════════════════════════════════════
   PREDICT PAGE
══════════════════════════════════════════════════ */
.upload-zone {
  border: 2px dashed rgba(124,58,237,0.3);
  border-radius: var(--radius-xl); padding: 40px 20px; text-align: center;
  background: rgba(124,58,237,0.04);
  transition: border-color 0.2s, background 0.2s;
}
.upload-zone:hover { border-color: rgba(124,58,237,0.6); background: rgba(124,58,237,0.08); }
.upload-icon { font-size: 2.5rem; margin-bottom: 12px; }
.upload-text { color: var(--text-secondary); font-size: 0.9rem; }
.upload-text strong { color: var(--text-primary); }

.result-card {
  background: linear-gradient(135deg, rgba(124,58,237,0.12) 0%, rgba(6,182,212,0.08) 100%);
  border: 1px solid rgba(124,58,237,0.25);
  border-radius: var(--radius-xl); padding: 30px;
  text-align: center; position: relative; overflow: hidden;
}
.result-card::after {
  content: '';
  position: absolute; inset: 0; pointer-events: none;
  background: radial-gradient(circle at 50% 0%, rgba(124,58,237,0.15) 0%, transparent 70%);
}
.result-emoji { font-size: 3.5rem; display: block; margin-bottom: 8px; line-height: 1; }
.result-label {
  font-family: var(--font-display) !important;
  font-size: 2rem; font-weight: 800; color: #fff;
  text-transform: uppercase; letter-spacing: -0.02em; margin-bottom: 6px;
}
.result-conf {
  display: inline-flex; align-items: center; gap: 8px;
  background: rgba(124,58,237,0.2); border: 1px solid rgba(124,58,237,0.3);
  border-radius: 20px; padding: 6px 16px;
  font-size: 0.9rem; font-weight: 700; color: #A78BFA;
}
.confidence-bar-wrap { margin-top: 20px; text-align: left; }
.conf-row {
  display: flex; align-items: center; gap: 10px;
  margin-bottom: 8px; font-size: 0.82rem;
}
.conf-label { width: 80px; color: var(--text-secondary); font-weight: 500; text-transform: capitalize; }
.conf-bar-bg {
  flex: 1; height: 8px; border-radius: 4px;
  background: rgba(255,255,255,0.07); overflow: hidden;
}
.conf-bar-fill { height: 100%; border-radius: 4px; transition: width 0.6s cubic-bezier(.4,0,.2,1); }
.conf-val { width: 42px; text-align: right; color: var(--text-muted); font-weight: 600; font-size: 0.78rem; }

/* Model select pills */
.model-pill {
  display: inline-flex; align-items: center; gap: 7px;
  padding: 7px 16px; border-radius: 30px; cursor: pointer;
  font-size: 0.82rem; font-weight: 700; letter-spacing: 0.02em;
  border: 1.5px solid var(--border-med);
  background: var(--bg-raised); color: var(--text-secondary);
  transition: all 0.16s; user-select: none; margin-right: 6px;
}
.model-pill.active-cnn { background: rgba(124,58,237,0.18); border-color: var(--accent-1); color: #A78BFA; box-shadow: 0 0 18px rgba(124,58,237,0.25); }
.model-pill.active-ffnn { background: rgba(245,158,11,0.15); border-color: var(--accent-3); color: var(--accent-3); box-shadow: 0 0 18px rgba(245,158,11,0.2); }
.model-dot { width: 8px; height: 8px; border-radius: 50%; }
.model-dot.cnn { background: var(--accent-1); }
.model-dot.ffnn { background: var(--accent-3); }

/* ══════════════════════════════════════════════════
   COMPARE PAGE
══════════════════════════════════════════════════ */
.cmp-table-wrap { overflow: hidden; border-radius: var(--radius-lg); border: 1px solid var(--border-subtle); }
.cmp-table { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
.cmp-table thead tr { background: var(--bg-overlay); }
.cmp-table th {
  padding: 14px 20px; text-align: left;
  font-family: var(--font-display); font-size: 0.78rem;
  font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase;
  color: var(--text-muted);
}
.cmp-table th:first-child { color: var(--text-secondary); }
.cmp-table td { padding: 14px 20px; color: var(--text-secondary); border-top: 1px solid var(--border-subtle); }
.cmp-table tbody tr { transition: background 0.14s; }
.cmp-table tbody tr:hover td { background: rgba(124,58,237,0.06); }
.cmp-table .metric-name { color: var(--text-primary); font-weight: 500; }
.cmp-table .winner { color: var(--accent-4) !important; font-weight: 700; }
.cmp-table .loser  { color: var(--text-muted) !important; }
.winner-badge {
  display: inline-flex; align-items: center; gap: 5px;
  padding: 3px 10px; border-radius: 20px;
  background: rgba(16,185,129,0.12); border: 1px solid rgba(16,185,129,0.25);
  font-size: 0.72rem; font-weight: 700; color: var(--accent-4); text-transform: uppercase;
}
.loser-badge {
  display: inline-flex; align-items: center; gap: 5px;
  padding: 3px 10px; border-radius: 20px;
  background: rgba(239,68,68,0.10); border: 1px solid rgba(239,68,68,0.2);
  font-size: 0.72rem; font-weight: 700; color: var(--accent-danger); text-transform: uppercase;
}
.cnn-pill  { color: #A78BFA; font-weight: 700; }
.ffnn-pill { color: var(--accent-3); font-weight: 700; }

/* ══════════════════════════════════════════════════
   ANALYTICS TABS
══════════════════════════════════════════════════ */
[data-testid="stTabs"] [role="tablist"] {
  background: var(--bg-raised) !important;
  border-radius: 30px !important; padding: 4px !important;
  border: 1px solid var(--border-subtle) !important;
  gap: 2px !important; width: fit-content !important;
}
[data-testid="stTabs"] [role="tab"] {
  border-radius: 24px !important; padding: 8px 22px !important;
  font-family: var(--font-body) !important; font-size: 0.85rem !important;
  font-weight: 600 !important; color: var(--text-muted) !important;
  border: none !important; background: transparent !important;
  transition: all 0.18s !important;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
  background: var(--gradient-hero) !important;
  color: #fff !important;
  box-shadow: 0 2px 12px rgba(124,58,237,0.3) !important;
}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] { display: none !important; }
[data-testid="stTabs"] [data-baseweb="tab-border"] { display: none !important; }

/* ══════════════════════════════════════════════════
   FILE UPLOADER
══════════════════════════════════════════════════ */
[data-testid="stFileUploader"] {
  background: transparent !important;
}
[data-testid="stFileUploader"] > div {
  background: rgba(124,58,237,0.04) !important;
  border: 2px dashed rgba(124,58,237,0.28) !important;
  border-radius: var(--radius-xl) !important;
  transition: all 0.2s !important;
}
[data-testid="stFileUploader"] > div:hover {
  border-color: rgba(124,58,237,0.55) !important;
  background: rgba(124,58,237,0.08) !important;
}
[data-testid="stFileUploader"] label {
  color: var(--text-secondary) !important;
  font-family: var(--font-body) !important;
}
[data-testid="stFileUploadDropzone"] p { color: var(--text-secondary) !important; }

/* ══════════════════════════════════════════════════
   MISC UTILITIES
══════════════════════════════════════════════════ */
.divider { height: 1px; background: var(--border-subtle); margin: 24px 0; }
.label-chip {
  display: inline-flex; align-items: center; gap: 5px;
  font-size: 0.72rem; font-weight: 700; letter-spacing: 0.08em;
  text-transform: uppercase; padding: 4px 10px;
  border-radius: 20px; border: 1px solid currentColor;
  opacity: 0.75;
}
.stWarning { color: var(--accent-3) !important; }
.stSpinner > div { border-top-color: var(--accent-1) !important; }

/* Alert-style warning */
div[data-testid="stAlert"] {
  background: rgba(245,158,11,0.08) !important;
  border: 1px solid rgba(245,158,11,0.25) !important;
  border-radius: var(--radius-md) !important;
  color: var(--accent-3) !important;
}

/* Spinner */
.stSpinner { color: var(--accent-1) !important; }

/* Image display */
[data-testid="stImage"] img { border-radius: var(--radius-lg) !important; }

/* Scrollbar */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: var(--bg-base); }
::-webkit-scrollbar-thumb { background: var(--bg-overlay); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--accent-1); }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# MATPLOTLIB THEME  (applied globally once)
# ─────────────────────────────────────────────────────────────────────────────
PLT_BG       = '#0d0f1a'
PLT_SURFACE  = '#131629'
PLT_ACCENT1  = '#7C3AED'
PLT_ACCENT2  = '#06B6D4'
PLT_ACCENT3  = '#F59E0B'
PLT_ACCENT4  = '#10B981'
PLT_TEXT     = '#C8CAD8'
PLT_MUTED    = '#525875'
PLT_GRID     = '#1a1e35'

def style_fig(fig, axes_list):
    """Apply premium dark theme to a matplotlib figure."""
    fig.patch.set_facecolor(PLT_BG)
    fig.patch.set_alpha(1.0)
    for ax in axes_list:
        ax.set_facecolor(PLT_SURFACE)
        for spine in ax.spines.values():
            spine.set_color(PLT_GRID)
            spine.set_linewidth(0.8)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(colors=PLT_MUTED, labelsize=8.5)
        ax.xaxis.label.set_color(PLT_MUTED)
        ax.yaxis.label.set_color(PLT_MUTED)
        ax.title.set_color(PLT_TEXT)
        ax.grid(color=PLT_GRID, linewidth=0.6, alpha=0.7)
        ax.set_axisbelow(True)

def header_line(ax, color):
    """Draw a coloured top border inside the axes."""
    ax.axhline(y=ax.get_ylim()[1] if ax.get_ylim()[1] != 0 else 1,
               color=color, linewidth=2, alpha=0.5)

# ─────────────────────────────────────────────────────────────────────────────
# STATE
# ─────────────────────────────────────────────────────────────────────────────
if 'page'       not in st.session_state: st.session_state.page       = 'Dashboard'
if 'pred_model' not in st.session_state: st.session_state.pred_model = 'CNN'

def nav_to(p):    st.session_state.page = p
def use_model(m): st.session_state.pred_model = m

# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_models():
    # Replace with your actual model classes
    try:
        from model_utils import SimpleCNN, SimpleFFNN
        cnn  = SimpleCNN(num_classes=len(CLASSES)).to(DEVICE)
        ffnn = SimpleFFNN(input_size=224*224*3, num_classes=len(CLASSES)).to(DEVICE)
        cnn.load_state_dict(torch.load(f'{MODELS_DIR}/cnn_model_weights.pth',  map_location=DEVICE))
        ffnn.load_state_dict(torch.load(f'{MODELS_DIR}/ffnn_model_weights.pth', map_location=DEVICE))
        cnn.eval(); ffnn.eval()
        return cnn, ffnn
    except Exception:
        return None, None

@st.cache_data(show_spinner=False)
def load_histories():
    try:
        with open(f'{MODELS_DIR}/cnn_history.json')  as f: c_h = json.load(f)
        with open(f'{MODELS_DIR}/ffnn_history.json') as f: f_h = json.load(f)
        return c_h, f_h
    except Exception:
        return None, None

@st.cache_data(show_spinner=False)
def get_stats():
    if not os.path.exists(DATA_DIR): return {}, 0
    stats = {c: len(glob.glob(os.path.join(DATA_DIR, c, '*.*')))
             for c in CLASSES if os.path.exists(os.path.join(DATA_DIR, c))}
    return stats, sum(stats.values())

@st.cache_data(show_spinner=False)
def get_dataset_splits():
    splits = {}
    data_root = os.path.normpath(os.path.join(DATA_DIR, '../..'))
    for folder in ['seg_train', 'seg_test', 'seg_pred']:
        path = os.path.join(data_root, folder)
        if os.path.exists(path):
            count = sum(1 for r, d, files in os.walk(path) for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png')))
            if count > 0:
                name = folder.replace('seg_', '').capitalize()
                splits[name] = count
    return splits

@st.cache_data(show_spinner=False)
def get_color_distribution():
    r_hist, g_hist, b_hist = np.zeros(256), np.zeros(256), np.zeros(256)
    count = 0
    if not os.path.exists(DATA_DIR): return None, None, None
    for c in CLASSES:
        img_paths = glob.glob(os.path.join(DATA_DIR, c, '*.*'))
        sample_paths = random.sample(img_paths, min(20, len(img_paths)))
        for p in sample_paths:
            try:
                arr = np.array(Image.open(p).convert('RGB'))
                r_hist += np.histogram(arr[:,:,0], bins=256, range=(0,256))[0]
                g_hist += np.histogram(arr[:,:,1], bins=256, range=(0,256))[0]
                b_hist += np.histogram(arr[:,:,2], bins=256, range=(0,256))[0]
                count += 1
            except Exception: pass
    if count > 0:
        return r_hist / count, g_hist / count, b_hist / count
    return None, None, None
def img_to_b64(pil_img, size=(220, 220)):
    buf = BytesIO()
    pil_img.resize(size, Image.LANCZOS).save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode()

cnn_model, ffnn_model  = load_models()
cnn_hist,  ffnn_hist   = load_histories()
class_stats, total_imgs = get_stats()

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
      <div class="brand-logo">🧠</div>
      <div class="brand-name">Intel Scene AI</div>
      <div class="brand-sub">Computer Vision Dashboard</div>
    </div>
    <div class="nav-section-label">Navigation</div>
    """, unsafe_allow_html=True)

    NAV = [
        ('Dashboard',  '<i class="bi bi-grid-1x2-fill"></i>',   'bi bi-grid-1x2-fill'),
        ('Predict',    '<i class="bi bi-crosshair2"></i>',       'bi bi-crosshair2'),
        ('Compare',    '<i class="bi bi-bar-chart-steps"></i>',  'bi bi-bar-chart-steps'),
        ('Analytics',  '<i class="bi bi-activity"></i>',         'bi bi-activity'),
    ]
    for page, _icon, _bi in NAV:
        if st.button(
            f"{'▶ ' if st.session_state.page == page else '   '}{page}",
            key=f"nav_{page}", use_container_width=True
        ):
            nav_to(page); st.rerun()

    st.markdown(f"""
    <div style="height:1px; background:var(--border-subtle); margin:28px 10px 16px;"></div>
    <div style="padding:0 16px;">
      <div class="device-badge">{'GPU Active' if DEVICE.type=='cuda' else 'CPU Mode'}</div>
    </div>
    <div style="padding:12px 16px 0; color:var(--text-muted); font-size:0.72rem;">
      Classes: {len(CLASSES)} &nbsp;·&nbsp; Images: {total_imgs:,}
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# ███  PAGE 1 : DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────
if st.session_state.page == 'Dashboard':
    c_acc_val = f"{max(cnn_hist['val_acc'])*100:.1f}%"  if cnn_hist  else "—"
    f_acc_val = f"{max(ffnn_hist['val_acc'])*100:.1f}%" if ffnn_hist else "—"

    st.markdown("""
    <div class="page-header">
      <div class="page-title-wrap">
        <div class="page-eyebrow">Overview</div>
        <h1 class="page-title">Dataset Dashboard</h1>
        <p class="page-subtitle">Intel Image Classification · 6 scene categories</p>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # KPIs
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    kpi_data = [
        (k1, "violet", "📂", f"{total_imgs:,}",  "Total Images",     "training set", "info"),
        (k2, "cyan",   "🗂",  str(len(CLASSES)),  "Scene Categories", "scene types",  "info"),
        (k3, "amber",  "🔵", c_acc_val,           "CNN Accuracy",     "best val acc", "up"),
        (k4, "green",  "🟠", f_acc_val,           "FFNN Accuracy",    "best val acc", "up"),
    ]
    for col, cls, icon, val, lbl, trend_txt, trend_cls in kpi_data:
        with col:
            st.markdown(f"""
            <div class="kpi-card {cls}">
              <span class="kpi-trend {trend_cls}">{trend_txt}</span>
              <div class="kpi-icon">{icon}</div>
              <div class="kpi-value">{val}</div>
              <div class="kpi-label">{lbl}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_dist, col_imgs = st.columns([1.1, 1], gap="large")

    # ── Distribution chart ─────────────────────────────────────────────────
    with col_dist:
        st.markdown("""
        <div class="section-card">
          <div class="section-card-header">
            <div class="section-card-title">📊 Class Distribution
              <span class="section-pill">Training Set</span>
            </div>
          </div>
        """, unsafe_allow_html=True)

        if class_stats:
            fig, ax = plt.subplots(figsize=(7.5, 4.6))
            style_fig(fig, [ax])

            classes  = list(class_stats.keys())
            counts   = [class_stats[c] for c in classes]
            y_pos    = np.arange(len(classes))
            bar_colors = [CLASS_COLORS.get(c, PLT_ACCENT1) for c in classes]

            bars = ax.barh(y_pos, counts, height=0.58, color=bar_colors, alpha=0.85)

            # Gradient-ish by overlaying lighter version
            for bar, col in zip(bars, bar_colors):
                bar.set_linewidth(0)

            ax.set_yticks(y_pos)
            ax.set_yticklabels(
                [f"{CLASS_ICONS.get(c,'')}  {c.capitalize()}" for c in classes],
                fontsize=9, color=PLT_TEXT, fontweight='600'
            )
            ax.invert_yaxis()
            ax.set_xlabel('Image Count', fontsize=8.5, labelpad=8)
            ax.set_title('Images per Category', fontsize=11, fontweight='700', pad=14, color=PLT_TEXT)

            max_val = max(counts) if counts else 1
            for bar, cnt, col in zip(bars, counts, bar_colors):
                ax.text(bar.get_width() + max_val*0.01, bar.get_y() + bar.get_height()/2,
                        f'{cnt:,}', va='center', ha='left',
                        color=col, fontsize=8.5, fontweight='700')

            ax.set_xlim(0, max_val * 1.15)
            fig.tight_layout(pad=1.5)
            st.pyplot(fig, use_container_width=True)
        else:
            st.info("No training data found at the configured path.")

        st.markdown("</div>", unsafe_allow_html=True)

    # ── Sample images ────────────────────────────────────────────────────────
    with col_imgs:
        st.markdown("""
        <div class="section-card" style="height:100%;">
          <div class="section-card-header">
            <div class="section-card-title">🖼 Sample Gallery
              <span class="section-pill">Random</span>
            </div>
          </div>
        """, unsafe_allow_html=True)

        if total_imgs > 0:
            sample_classes = random.sample(CLASSES, min(6, len(CLASSES)))
            rows = [sample_classes[:3], sample_classes[3:]]
            for row in rows:
                cols = st.columns(3, gap="small")
                for idx, cls in enumerate(row):
                    imgs = glob.glob(os.path.join(DATA_DIR, cls, '*.*'))
                    if imgs and idx < len(cols):
                        pil = Image.open(random.choice(imgs)).convert('RGB')
                        b64 = img_to_b64(pil)
                        with cols[idx]:
                            st.markdown(f"""
                            <div class="img-grid-item">
                              <img src="data:image/jpeg;base64,{b64}" alt="{cls}">
                              <div class="img-badge">{CLASS_ICONS.get(cls,'')} {cls.capitalize()}</div>
                            </div>
                            """, unsafe_allow_html=True)
        else:
            st.info("Dataset not found. Update `DATA_DIR` in constants.")

        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col_split, col_color = st.columns([1, 1], gap="large")

    # ── Dataset Split Chart ─────────────────────────────────────────────────
    with col_split:
        st.markdown("""
        <div class="section-card">
          <div class="section-card-header">
            <div class="section-card-title">🧩 Dataset Splits
              <span class="section-pill">Composition</span>
            </div>
          </div>
        """, unsafe_allow_html=True)
        
        splits = get_dataset_splits()
        if splits:
            fig, ax = plt.subplots(figsize=(7, 4.2))
            style_fig(fig, [ax])
            labels = list(splits.keys())
            sizes = list(splits.values())
            colors = [PLT_ACCENT1, PLT_ACCENT2, PLT_ACCENT4][:len(labels)]
            
            wedges, texts, autotexts = ax.pie(
                sizes, labels=labels, autopct='%1.1f%%',
                startangle=140, colors=colors, pctdistance=0.75,
                wedgeprops={'linewidth': 2, 'edgecolor': PLT_SURFACE}
            )
            
            # Make it a donut chart
            centre_circle = plt.Circle((0,0),0.55,fc=PLT_SURFACE)
            fig.gca().add_artist(centre_circle)
            
            for text in texts:
                text.set_color(PLT_TEXT)
                text.set_fontsize(10)
                text.set_fontweight('600')
            for autotext in autotexts:
                autotext.set_color('#ffffff')
                autotext.set_fontsize(9)
                autotext.set_fontweight('bold')
                
            ax.axis('equal')
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
        else:
            st.info("Split data not found.")
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Color Distribution ─────────────────────────────────────────────────
    with col_color:
        st.markdown("""
        <div class="section-card" style="height:100%;">
          <div class="section-card-header">
            <div class="section-card-title">🎨 Color Space Analysis
              <span class="section-pill">RGB Channels</span>
            </div>
          </div>
        """, unsafe_allow_html=True)
        
        r_hist, g_hist, b_hist = get_color_distribution()
        if r_hist is not None:
            fig, ax = plt.subplots(figsize=(7.5, 4.2))
            style_fig(fig, [ax])
            
            x = np.arange(256)
            ax.plot(x, r_hist, color='#EF4444', lw=1.5, label='Red', alpha=0.9)
            ax.fill_between(x, r_hist, color='#EF4444', alpha=0.15)
            
            ax.plot(x, g_hist, color='#10B981', lw=1.5, label='Green', alpha=0.9)
            ax.fill_between(x, g_hist, color='#10B981', alpha=0.15)
            
            ax.plot(x, b_hist, color='#3B82F6', lw=1.5, label='Blue', alpha=0.9)
            ax.fill_between(x, b_hist, color='#3B82F6', alpha=0.15)
            
            ax.set_xlim(0, 255)
            ax.set_xlabel('Pixel Intensity (0-255)', fontsize=8.5)
            ax.set_ylabel('Frequency', fontsize=8.5)
            ax.set_title('Average RGB Distribution (Sampled)', fontsize=10.5, fontweight='700', color=PLT_TEXT)
            
            ax.legend(facecolor=PLT_SURFACE, edgecolor=PLT_GRID, labelcolor=PLT_TEXT, fontsize=8)
            fig.tight_layout(pad=1.5)
            st.pyplot(fig, use_container_width=True)
        else:
            st.info("Not enough data to calculate color distribution.")
        st.markdown("</div>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# ███  PAGE 2 : PREDICT
# ─────────────────────────────────────────────────────────────────────────────
elif st.session_state.page == 'Predict':
    st.markdown("""
    <div class="page-header">
      <div class="page-title-wrap">
        <div class="page-eyebrow">Inference</div>
        <h1 class="page-title">Image Classifier</h1>
        <p class="page-subtitle">Upload any scene image and get an instant prediction</p>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Model toggle
    active = st.session_state.pred_model
    
    st.markdown('<div style="margin-bottom:12px; color:var(--text-muted); font-size:0.85rem; font-weight:700; text-transform:uppercase; letter-spacing:0.1em;">🤖 Select Active Model</div>', unsafe_allow_html=True)
    
    mc1, mc2, mc3 = st.columns([1.5, 1.5, 5])
    with mc1:
        st.button("🔵 CNN" if active == 'CNN' else "CNN", 
                  type="primary" if active == 'CNN' else "secondary", 
                  use_container_width=True, 
                  on_click=use_model, args=('CNN',))
    with mc2:
        st.button("🟠 FFNN" if active == 'FFNN' else "FFNN", 
                  type="primary" if active == 'FFNN' else "secondary", 
                  use_container_width=True, 
                  on_click=use_model, args=('FFNN',))

    active_model = cnn_model if st.session_state.pred_model == 'CNN' else ffnn_model

    st.markdown("<br>", unsafe_allow_html=True)
    col_up, col_res = st.columns([1, 1.15], gap="large")

    with col_up:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-card-title" style="margin-bottom:18px;">📤 Upload Image</div>', unsafe_allow_html=True)
        # Using a key so the image persists when switching models!
        uploaded = st.file_uploader("", type=["jpg", "jpeg", "png"], label_visibility="collapsed", key="predict_uploader")
        if uploaded:
            img = Image.open(uploaded).convert('RGB')
            st.image(img, use_container_width=True)
            st.markdown(f"""
            <div style="margin-top:10px; display:flex; gap:8px; flex-wrap:wrap;">
              <span class="label-chip" style="color:var(--accent-2);">W: {img.width}px</span>
              <span class="label-chip" style="color:var(--accent-2);">H: {img.height}px</span>
              <span class="label-chip" style="color:var(--accent-4);">RGB</span>
            </div>
            """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_res:
        if uploaded:
            with st.spinner("Running inference…"):
                transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
                ])
                img_t = transform(img).unsqueeze(0).to(DEVICE)

                if active_model:
                    with torch.no_grad():
                        out   = active_model(img_t)
                        probs = F.softmax(out, dim=1).squeeze().cpu().numpy()
                    pred_idx = int(np.argmax(probs))
                    label    = CLASSES[pred_idx]
                    conf     = float(probs[pred_idx])
                else:
                    # Demo fallback when models aren't loaded
                    probs    = np.random.dirichlet(np.ones(len(CLASSES)))
                    pred_idx = int(np.argmax(probs))
                    label    = CLASSES[pred_idx]
                    conf     = float(probs[pred_idx])

            # Result card
            st.markdown(f"""
            <div class="result-card" style="margin-bottom:22px;">
              <span class="result-emoji">{CLASS_ICONS.get(label,'🔍')}</span>
              <div class="result-label">{label}</div>
              <div style="margin-top:8px;">
                <span class="result-conf">⚡ {conf*100:.1f}% confidence</span>
              </div>
            </div>
            """, unsafe_allow_html=True)

            # Probability bars (HTML, no matplotlib needed)
            sorted_pairs = sorted(zip(CLASSES, probs), key=lambda x: -x[1])
            bars_html = ""
            for cls, p in sorted_pairs:
                fill_color = CLASS_COLORS.get(cls, PLT_ACCENT1)
                is_top     = cls == label
                box_shadow = f"box-shadow: 0 0 8px {fill_color}66;" if is_top else ""
                font_w     = "color:#fff;font-weight:700;" if is_top else ""
                
                bars_html += f"""
<div class="conf-row">
  <span class="conf-label" style="{font_w}">{CLASS_ICONS.get(cls,'')} {cls}</span>
  <div class="conf-bar-bg">
    <div class="conf-bar-fill" style="width:{p*100:.1f}%; background:{fill_color}; {box_shadow}"></div>
  </div>
  <span class="conf-val">{p*100:.1f}%</span>
</div>"""

            st.markdown(f"""
<div class="section-card">
  <div class="section-card-title" style="margin-bottom:16px;">📊 Confidence Breakdown</div>
  {bars_html}
</div>
""", unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="section-card" style="min-height:300px; display:flex; align-items:center; justify-content:center; text-align:center;">
              <div>
                <div style="font-size:3rem; margin-bottom:12px; opacity:.4;">🎯</div>
                <div style="color:var(--text-muted); font-size:0.9rem;">Upload an image to see predictions</div>
              </div>
            </div>
            """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# ███  PAGE 3 : COMPARE
# ─────────────────────────────────────────────────────────────────────────────
elif st.session_state.page == 'Compare':
    st.markdown("""
    <div class="page-header">
      <div class="page-title-wrap">
        <div class="page-eyebrow">Evaluation</div>
        <h1 class="page-title">Architecture Comparison</h1>
        <p class="page-subtitle">CNN vs FFNN — head-to-head performance analysis</p>
      </div>
    </div>
    """, unsafe_allow_html=True)

    if cnn_hist and ffnn_hist:
        c_acc  = max(cnn_hist['val_acc'])  * 100
        f_acc  = max(ffnn_hist['val_acc']) * 100
        c_loss = min(cnn_hist['val_loss'])
        f_loss = min(ffnn_hist['val_loss'])
        c_time = cnn_hist.get('total_time', 0) / 60
        f_time = ffnn_hist.get('total_time', 0) / 60

        def w(a, b, reverse=False):
            better = a < b if reverse else a > b
            return ('winner', 'loser') if better else ('loser', 'winner')

        cw_acc, fw_acc = w(c_acc, f_acc)
        cw_los, fw_los = w(c_loss, f_loss, reverse=True)
        cw_tim, fw_tim = w(c_time, f_time, reverse=True)

        # Score board KPIs
        k1, k2, k3 = st.columns(3, gap="medium")
        board = [
            (k1, "CNN wins accuracy" if cw_acc=='winner' else "FFNN wins accuracy",
             f"{abs(c_acc - f_acc):.1f}%", "Accuracy Gap", "violet"),
            (k2, "CNN lowers loss" if cw_los=='winner' else "FFNN lowers loss",
             f"{abs(c_loss - f_loss):.4f}", "Loss Gap", "cyan"),
            (k3, "CNN faster" if cw_tim=='winner' else "FFNN faster",
             f"{abs(c_time - f_time):.1f}m", "Time Diff", "amber"),
        ]
        for col, who, diff, lbl, cls in board:
            with col:
                st.markdown(f"""
                <div class="kpi-card {cls}" style="padding:18px 20px;">
                  <div class="kpi-value" style="font-size:1.7rem;">{diff}</div>
                  <div class="kpi-label">{lbl}</div>
                  <div style="margin-top:8px; font-size:0.75rem; color:var(--text-secondary);">{who}</div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Comparison table
        rows = [
            ("Top Validation Accuracy",
             f"{c_acc:.2f}%", cw_acc,
             f"{f_acc:.2f}%", fw_acc,
             "🏆 CNN" if cw_acc=='winner' else "🏆 FFNN"),
            ("Lowest Validation Loss",
             f"{c_loss:.4f}", cw_los,
             f"{f_loss:.4f}", fw_los,
             "🏆 CNN" if cw_los=='winner' else "🏆 FFNN"),
            ("Total Training Time",
             f"{c_time:.1f} min", cw_tim,
             f"{f_time:.1f} min", fw_tim,
             "⚡ CNN" if cw_tim=='winner' else "⚡ FFNN"),
        ]

        rows_html = ""
        for metric, cv, cc, fv, fc, result in rows:
            w_badge = '<span class="winner-badge">✓ BEST</span>'
            l_badge = '<span class="loser-badge">✗</span>'
            rows_html += f"""
            <tr>
              <td class="metric-name">{metric}</td>
              <td class="{cc} cnn-pill">{cv} {'&nbsp;' + w_badge if cc=='winner' else ''}</td>
              <td class="{fc} ffnn-pill">{fv} {'&nbsp;' + w_badge if fc=='winner' else ''}</td>
              <td style="color:var(--text-secondary);">{result}</td>
            </tr>"""

        st.markdown(f"""
        <div class="section-card">
          <div class="section-card-title" style="margin-bottom:20px;">⚖️ Metrics Breakdown</div>
          <div class="cmp-table-wrap">
            <table class="cmp-table">
              <thead><tr>
                <th>Metric</th>
                <th>🔵 CNN</th>
                <th>🟠 FFNN</th>
                <th>Verdict</th>
              </tr></thead>
              <tbody>{rows_html}</tbody>
            </table>
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Charts
        fig = plt.figure(figsize=(18, 5.5))
        fig.patch.set_facecolor(PLT_BG)
        gs = GridSpec(1, 3, figure=fig, wspace=0.35)

        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1])
        ax3 = fig.add_subplot(gs[0, 2])
        style_fig(fig, [ax1, ax2, ax3])

        epochs_c = range(1, len(cnn_hist['val_loss'])  + 1)
        epochs_f = range(1, len(ffnn_hist['val_loss']) + 1)

        # Loss overlay
        ax1.plot(epochs_c, cnn_hist['val_loss'],  color=PLT_ACCENT1, lw=2.5, label='CNN')
        ax1.plot(epochs_f, ffnn_hist['val_loss'], color=PLT_ACCENT3, lw=2.5, ls='--', label='FFNN', alpha=0.9)
        ax1.fill_between(epochs_c, cnn_hist['val_loss'],  alpha=0.08, color=PLT_ACCENT1)
        ax1.fill_between(epochs_f, ffnn_hist['val_loss'], alpha=0.06, color=PLT_ACCENT3)
        ax1.set_title('Validation Loss', fontsize=10.5, fontweight='700')
        ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss')
        ax1.legend(facecolor=PLT_SURFACE, edgecolor=PLT_GRID, labelcolor=PLT_TEXT, fontsize=8.5)

        # Accuracy overlay
        ax2.plot(epochs_c, [v*100 for v in cnn_hist['val_acc']],  color=PLT_ACCENT1, lw=2.5, label='CNN')
        ax2.plot(epochs_f, [v*100 for v in ffnn_hist['val_acc']], color=PLT_ACCENT3, lw=2.5, ls='--', label='FFNN', alpha=0.9)
        ax2.fill_between(epochs_c, [v*100 for v in cnn_hist['val_acc']],  alpha=0.08, color=PLT_ACCENT1)
        ax2.fill_between(epochs_f, [v*100 for v in ffnn_hist['val_acc']], alpha=0.06, color=PLT_ACCENT3)
        ax2.set_title('Validation Accuracy', fontsize=10.5, fontweight='700')
        ax2.set_xlabel('Epoch'); ax2.set_ylabel('Accuracy (%)')
        ax2.legend(facecolor=PLT_SURFACE, edgecolor=PLT_GRID, labelcolor=PLT_TEXT, fontsize=8.5)

        # Training time bar
        bar_data = [c_time, f_time]
        bar_colors = [PLT_ACCENT1, PLT_ACCENT3]
        bar_labels = ['CNN', 'FFNN']
        bars = ax3.bar(bar_labels, bar_data, color=bar_colors, width=0.42, alpha=0.85)
        for bar, val in zip(bars, bar_data):
            ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(bar_data)*0.025,
                     f'{val:.1f}m', ha='center', va='bottom',
                     color=PLT_TEXT, fontweight='700', fontsize=9.5)
        ax3.set_title('Training Time (min)', fontsize=10.5, fontweight='700')
        ax3.set_ylabel('Minutes')
        ax3.set_ylim(0, max(bar_data) * 1.18)
        ax3.tick_params(axis='x', colors=PLT_TEXT)

        fig.tight_layout(pad=2.0)
        st.markdown('<div class="section-card" style="padding:20px;">', unsafe_allow_html=True)
        st.markdown('<div class="section-card-title" style="margin-bottom:14px;">📉 Training Curves</div>', unsafe_allow_html=True)
        st.pyplot(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    else:
        st.warning("⚠️  History JSON files not found. Train your models first and ensure the MODELS_DIR path is correct.")


# ─────────────────────────────────────────────────────────────────────────────
# ███  PAGE 4 : ANALYTICS
# ─────────────────────────────────────────────────────────────────────────────
elif st.session_state.page == 'Analytics':
    st.markdown("""
    <div class="page-header">
      <div class="page-title-wrap">
        <div class="page-eyebrow">Deep Dive</div>
        <h1 class="page-title">Training Analytics</h1>
        <p class="page-subtitle">Epoch-level metrics, generalisation gap and timing breakdown</p>
      </div>
    </div>
    """, unsafe_allow_html=True)

    if cnn_hist and ffnn_hist:
        tab1, tab2 = st.tabs(["  🔵  CNN Analysis  ", "  🟠  FFNN Analysis  "])

        configs = [
            (tab1, cnn_hist,  'CNN',  PLT_ACCENT1, '#A78BFA'),
            (tab2, ffnn_hist, 'FFNN', PLT_ACCENT3, '#FCD34D'),
        ]

        for tab, hist, name, c1, c2 in configs:
            with tab:
                epochs = list(range(1, len(hist['train_loss']) + 1))
                best_e = int(np.argmin(hist['val_loss'])) + 1
                best_a = max(hist['val_acc']) * 100
                early  = hist.get('stopped_epoch', None)
                times  = hist.get('epoch_times', [0]*len(epochs))

                # Mini stat row
                s1, s2, s3, s4 = st.columns(4, gap="small")
                mini = [
                    (s1, f"{len(epochs)}", "Epochs Run",     'violet'),
                    (s2, f"{best_a:.1f}%", "Peak Val Acc",   'green'),
                    (s3, f"{min(hist['val_loss']):.4f}", "Best Val Loss", 'cyan'),
                    (s4, f"Ep {best_e}",   "Best Epoch",      'amber'),
                ]
                for col, v, l, cls in mini:
                    with col:
                        st.markdown(f"""
                        <div class="kpi-card {cls}" style="padding:14px 16px;">
                          <div class="kpi-value" style="font-size:1.5rem;">{v}</div>
                          <div class="kpi-label">{l}</div>
                        </div>
                        """, unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)

                # 2x2 grid of plots
                fig = plt.figure(figsize=(17, 10))
                fig.patch.set_facecolor(PLT_BG)
                gs = GridSpec(2, 2, figure=fig, wspace=0.3, hspace=0.42)

                axs = [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(2)]
                style_fig(fig, axs)

                # — 1. Loss progression
                axs[0].plot(epochs, hist['train_loss'], color=c1, lw=2.2, label='Train Loss')
                axs[0].plot(epochs, hist['val_loss'],   color=c2, lw=2.2, ls='--', label='Val Loss', alpha=0.9)
                axs[0].fill_between(epochs, hist['train_loss'], hist['val_loss'],
                                    alpha=0.08, color='white')
                if early:
                    axs[0].axvline(early, color='#EF4444', ls=':', lw=1.5, label=f'Early Stop (ep {early})')
                axs[0].axvline(best_e, color=PLT_ACCENT4, ls=':', lw=1.5, alpha=0.6, label=f'Best (ep {best_e})')
                axs[0].set_title('Loss Progression', fontsize=10.5, fontweight='700')
                axs[0].set_xlabel('Epoch'); axs[0].set_ylabel('Loss')
                axs[0].legend(facecolor=PLT_SURFACE, edgecolor=PLT_GRID, labelcolor=PLT_TEXT, fontsize=8)

                # — 2. Accuracy progression
                axs[1].plot(epochs, [v*100 for v in hist['train_acc']], color=c1, lw=2.2, label='Train Acc')
                axs[1].plot(epochs, [v*100 for v in hist['val_acc']],   color=c2, lw=2.2, ls='--', label='Val Acc', alpha=0.9)
                if early:
                    axs[1].axvline(early, color='#EF4444', ls=':', lw=1.5)
                axs[1].axvline(best_e, color=PLT_ACCENT4, ls=':', lw=1.5, alpha=0.6)
                axs[1].set_title('Accuracy Progression', fontsize=10.5, fontweight='700')
                axs[1].set_xlabel('Epoch'); axs[1].set_ylabel('Accuracy (%)')
                axs[1].legend(facecolor=PLT_SURFACE, edgecolor=PLT_GRID, labelcolor=PLT_TEXT, fontsize=8)

                # — 3. Per-epoch times
                bar_c = [c1 if t == max(times) else PLT_MUTED for t in times[:len(epochs)]]
                axs[2].bar(epochs[:len(times)], times[:len(epochs)], color=bar_c, width=0.75, alpha=0.85)
                avg_t = np.mean(times) if times else 0
                axs[2].axhline(avg_t, color=PLT_ACCENT3, ls='--', lw=1.5, label=f'Avg {avg_t:.1f}s')
                axs[2].set_title('Time per Epoch', fontsize=10.5, fontweight='700')
                axs[2].set_xlabel('Epoch'); axs[2].set_ylabel('Seconds')
                axs[2].legend(facecolor=PLT_SURFACE, edgecolor=PLT_GRID, labelcolor=PLT_TEXT, fontsize=8)

                # — 4. Generalisation gap
                gap = [abs(v - t) for v, t in zip(hist['val_loss'], hist['train_loss'])]
                axs[3].fill_between(epochs, gap, color='#EF4444', alpha=0.25)
                axs[3].plot(epochs, gap, color='#EF4444', lw=2.2)
                axs[3].axhline(np.mean(gap), color=PLT_ACCENT3, ls='--', lw=1.5, label=f'Mean gap {np.mean(gap):.4f}')
                axs[3].set_title('Generalisation Gap  |Val − Train Loss|', fontsize=10.5, fontweight='700')
                axs[3].set_xlabel('Epoch'); axs[3].set_ylabel('Gap')
                axs[3].legend(facecolor=PLT_SURFACE, edgecolor=PLT_GRID, labelcolor=PLT_TEXT, fontsize=8)

                fig.tight_layout(pad=2.5)
                st.markdown('<div class="section-card" style="padding:20px;">', unsafe_allow_html=True)
                st.pyplot(fig, use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

    else:
        st.warning("⚠️  History files not found. Train your models first.")

# ─────────────────────────────────────────────────────────────────────────────
# ███  PAGE 5 : VISUALIZATION
# ─────────────────────────────────────────────────────────────────────────────
elif st.session_state.page == 'Visualization':
    st.markdown("""
    <div class="page-header">
      <div class="page-title-wrap">
        <div class="page-eyebrow">Visual Inspection</div>
        <h1 class="page-title">CNN Feature Maps</h1>
        <p class="page-subtitle">Watch the first convolutional layer activate on your image</p>
      </div>
    </div>
    """, unsafe_allow_html=True)

    if MODEL_PATH_CNN.exists():
        try:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model = SimpleCNN(num_classes=6).to(device)
            model.load_state_dict(torch.load(MODEL_PATH_CNN, map_location=device)['model_state_dict'])
            
            uploaded_file = st.file_uploader("📁 Upload an image", type=['jpg', 'jpeg', 'png'], key="vis_uploader")
            if uploaded_file:
                image = Image.open(uploaded_file).convert('RGB')
                
                # Grid layout for image + feature maps
                col1, col2 = st.columns([0.8, 3.2], gap="large")
                
                with col1:
                    st.markdown('<div style="margin-top:12px; font-weight:700; color:#9CA3AF; font-size:10pt;">Input Image</div>', unsafe_allow_html=True)
                    st.image(image, width=210, use_container_width=False)
                    st.markdown('<div style="margin-top:24px; font-weight:700; color:#9CA3AF; font-size:10pt;">Layer 1 Output (32 filters)</div>', unsafe_allow_html=True)

                with col2:
                    transform = get_transform()
                    img_tensor = transform(image).unsqueeze(0).to(device)
                    
                    model.eval()
                    with torch.no_grad():
                        features = model.conv1(img_tensor)  # (1, 32, 224, 224)
                        
                    feature_maps = features.squeeze().cpu()  # (32, 224, 224)
                    
                    cols = st.columns(8, gap="small")  # 8 columns
                    for i in range(32):
                        with cols[i % 8]:
                            ax = plt.figure(figsize=(1.2, 1.2))
                            plt.imshow(feature_maps[i], cmap='viridis')
                            plt.axis('off')
                            plt.tight_layout(pad=0)
                            st.pyplot(ax, use_container_width=False)
                            plt.close()

                    st.markdown("<br><br>", unsafe_allow_html=True)
                    st.markdown("""
                    <div style="background:linear-gradient(90deg, #1F2937, #030712); border-radius:12px; padding:16px 20px; border-left:4px solid #F59E0B;">
                      <p style="font-size:14px; margin:0; color:#E5E7EB;"><strong>💡 How it works:</strong> We extracted the activations from the first convolutional layer of the CNN. Each of the 32 small grayscale images above represents a different filter looking for specific patterns (edges, textures, curves) in the input image.</p>
                    </div>
                    """, unsafe_allow_html=True)

        except Exception as e:
            st.error(f"Visualization error: {e}")
            st.info("Make sure your CNN model file is not corrupted.")
    else:
        st.warning("⚠️ CNN model not found. Please train the CNN first.")

# ─────────────────────────────────────────────────────────────────────────────
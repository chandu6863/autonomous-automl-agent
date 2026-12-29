"""Custom CSS design system for a modern, real-time AutoML Agent web interface."""

from __future__ import annotations

import streamlit as st

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
  --bg: #f4f7fb;
  --surface: #ffffff;
  --surface-alt: #f8fafc;
  --navy: #0f172a;
  --navy-soft: #1e293b;
  --text: #0f172a;
  --text-muted: #475569;
  --text-subtle: #64748b;
  --border: #e2e8f0;
  --teal: #0d9488;
  --teal-dark: #0f766e;
  --teal-soft: #ccfbf1;
  --blue: #2563eb;
  --blue-soft: #dbeafe;
  --amber: #d97706;
  --amber-soft: #fef3c7;
  --green: #16a34a;
  --green-soft: #dcfce7;
  --red: #dc2626;
  --red-soft: #fee2e2;
  --radius: 14px;
  --shadow: 0 4px 20px rgba(15, 23, 42, 0.05);
  --shadow-lg: 0 12px 32px rgba(15, 23, 42, 0.12);
}

html, body, [class*="css"], .stApp {
  font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
  color: var(--text);
}

.stApp {
  background: var(--bg);
}

code, pre, .mono {
  font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace !important;
}

/* Main container spacing */
.block-container {
  padding-top: 1.4rem !important;
  padding-bottom: 3rem !important;
  max-width: 1280px !important;
}

/* Sidebar styling */
section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0f172a 0%, #132238 100%) !important;
  border-right: 1px solid rgba(255,255,255,0.08);
}
section[data-testid="stSidebar"] * {
  color: #e2e8f0 !important;
}
section[data-testid="stSidebar"] a {
  border-radius: 10px !important;
  margin-bottom: 2px !important;
  transition: background 0.15s ease;
}
section[data-testid="stSidebar"] a:hover {
  background: rgba(255,255,255,0.09) !important;
}
section[data-testid="stSidebar"] a[aria-current="page"] {
  background: linear-gradient(90deg, rgba(13,148,136,0.35), rgba(37,99,235,0.22)) !important;
  border-left: 3px solid #2dd4bf !important;
}
section[data-testid="stSidebar"] hr {
  border-color: rgba(255,255,255,0.12) !important;
}

/* Hero Banner */
.hero-banner {
  background: linear-gradient(135deg, #0f172a 0%, #164e63 55%, #0d9488 100%);
  color: #ffffff;
  border-radius: 18px;
  padding: 28px 32px;
  margin-bottom: 20px;
  box-shadow: var(--shadow-lg);
  position: relative;
  overflow: hidden;
}
.hero-banner .eyebrow {
  display: inline-block;
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  padding: 4px 12px;
  border-radius: 999px;
  background: rgba(255,255,255,0.16);
  color: #ccfbf1;
  margin-bottom: 10px;
}
.hero-banner h1 {
  color: #ffffff !important;
  font-size: 1.9rem !important;
  font-weight: 800 !important;
  margin: 0 0 8px 0 !important;
  line-height: 1.2 !important;
  letter-spacing: -0.02em;
}
.hero-banner p {
  color: #e2e8f0 !important;
  font-size: 0.98rem;
  line-height: 1.55;
  margin: 0;
  max-width: 820px;
}

/* Compact page header */
.page-header {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 20px 24px;
  margin-bottom: 18px;
  box-shadow: var(--shadow);
  border-left: 5px solid var(--teal);
}
.page-header h1 {
  font-size: 1.48rem !important;
  font-weight: 800 !important;
  margin: 0 0 4px 0 !important;
  color: var(--navy) !important;
}
.page-header p {
  margin: 0;
  font-size: 0.94rem;
  color: var(--text-muted);
  line-height: 1.5;
}

/* KPI Cards */
.kpi-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 16px 18px;
  box-shadow: var(--shadow);
  height: 100%;
  transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.kpi-card:hover {
  transform: translateY(-2px);
  box-shadow: 0 8px 24px rgba(15,23,42,0.08);
}
.kpi-label {
  font-size: 0.76rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--text-subtle);
  margin-bottom: 6px;
}
.kpi-value {
  font-size: 1.65rem;
  font-weight: 800;
  color: var(--navy);
  line-height: 1.15;
  letter-spacing: -0.02em;
}
.kpi-sub {
  font-size: 0.80rem;
  color: var(--text-muted);
  margin-top: 6px;
  line-height: 1.35;
}
.kpi-delta-pos {
  display: inline-block;
  margin-top: 6px;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 0.76rem;
  font-weight: 700;
  background: var(--green-soft);
  color: #166534;
}
.kpi-delta-neg {
  display: inline-block;
  margin-top: 6px;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 0.76rem;
  font-weight: 700;
  background: var(--red-soft);
  color: #991b1b;
}

/* Info / Plain-English Guide Box */
.guide-box {
  background: linear-gradient(135deg, #f0fdfa 0%, #eff6ff 100%);
  border: 1px solid #99f6e4;
  border-radius: var(--radius);
  padding: 14px 18px;
  margin: 10px 0 16px 0;
  font-size: 0.91rem;
  line-height: 1.55;
  color: #134e4a;
}
.guide-box strong {
  color: #0f172a;
}

.warn-box {
  background: #fffbeb;
  border: 1px solid #fcd34d;
  border-radius: var(--radius);
  padding: 14px 18px;
  margin: 10px 0 16px 0;
  font-size: 0.91rem;
  line-height: 1.55;
  color: #78350f;
}

/* Step Cards on Home */
.step-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 18px;
  box-shadow: var(--shadow);
  min-height: 132px;
  height: 100%;
}
.step-num {
  width: 30px;
  height: 30px;
  border-radius: 9px;
  background: linear-gradient(135deg, #0d9488, #2563eb);
  color: #fff;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-weight: 800;
  font-size: 0.88rem;
  margin-bottom: 10px;
}
.step-title {
  font-size: 0.98rem;
  font-weight: 700;
  color: var(--navy);
  margin-bottom: 5px;
}
.step-desc {
  font-size: 0.85rem;
  color: var(--text-muted);
  line-height: 1.48;
}

/* Live Agent Pipeline Stepper */
.pipeline-wrap {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 16px 18px;
  margin: 12px 0 16px 0;
  box-shadow: var(--shadow);
}
.pipeline-title {
  font-size: 0.78rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--text-subtle);
  margin-bottom: 12px;
}
.pipeline-row {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
}
.stage-pill {
  padding: 7px 12px;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 700;
  border: 1px solid var(--border);
  background: #f1f5f9;
  color: #64748b;
  display: inline-flex;
  align-items: center;
  gap: 6px;
  transition: all 0.2s ease;
}
.stage-pill.done {
  background: var(--green-soft);
  border-color: #86efac;
  color: #166534;
}
.stage-pill.active {
  background: linear-gradient(135deg, #0d9488, #2563eb);
  border-color: #0d9488;
  color: #ffffff;
  box-shadow: 0 0 0 4px rgba(13, 148, 136, 0.22);
  animation: pulseGlow 1.5s infinite;
}
.stage-arrow {
  color: #cbd5e1;
  font-weight: 700;
  font-size: 0.85rem;
}
@keyframes pulseGlow {
  0% { box-shadow: 0 0 0 0 rgba(13, 148, 136, 0.40); }
  70% { box-shadow: 0 0 0 8px rgba(13, 148, 136, 0.0); }
  100% { box-shadow: 0 0 0 0 rgba(13, 148, 136, 0.0); }
}

/* Iteration Timeline / Story Card */
.story-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 18px 20px;
  margin-bottom: 14px;
  box-shadow: var(--shadow);
}
.story-card.accepted { border-left: 5px solid var(--green); }
.story-card.rejected { border-left: 5px solid #94a3b8; }
.story-card.invalid  { border-left: 5px solid var(--red); }
.story-card.active   { border-left: 5px solid var(--teal); }
.story-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 10px;
}
.story-title {
  font-size: 1.02rem;
  font-weight: 800;
  color: var(--navy);
}
.story-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px;
  margin-top: 8px;
}
@media (max-width: 760px) {
  .story-grid { grid-template-columns: 1fr; }
}
.story-sub {
  background: var(--surface-alt);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 10px 12px;
  font-size: 0.85rem;
  line-height: 1.45;
}
.story-sub .lbl {
  font-size: 0.70rem;
  font-weight: 800;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--text-subtle);
  margin-bottom: 4px;
}

/* Status Pills */
.ev-row {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 6px;
}
.pill {
  display: inline-block;
  padding: 3px 10px;
  margin: 2px 4px 2px 0;
  border-radius: 999px;
  font-size: 0.73rem;
  font-weight: 700;
  letter-spacing: 0.02em;
}
.pill-llm      { background: #0f766e; color: #fff; }
.pill-fallback { background: #d97706; color: #fff; }
.pill-system   { background: #475569; color: #fff; }
.pill-ok       { background: #dcfce7; color: #166534; border: 1px solid #86efac; }
.pill-bad      { background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }
.pill-muted    { background: #f1f5f9; color: #475569; border: 1px solid #cbd5e1; }
.pill-blue     { background: #dbeafe; color: #1e40af; border: 1px solid #93c5fd; }

/* Winner Card */
.winner-banner {
  background: linear-gradient(135deg, #065f46 0%, #0d9488 60%, #0284c7 100%);
  color: #ffffff;
  border-radius: 18px;
  padding: 24px 28px;
  margin-bottom: 18px;
  box-shadow: var(--shadow-lg);
}
.winner-banner h2 {
  color: #ffffff !important;
  margin: 4px 0 6px 0 !important;
  font-size: 1.55rem !important;
  font-weight: 800 !important;
}
.winner-banner p {
  color: #ecfdf5 !important;
  margin: 0;
  font-size: 0.94rem;
}

/* Primary Buttons */
div.stButton > button[kind="primary"] {
  background: linear-gradient(135deg, #0d9488 0%, #0f766e 100%) !important;
  border: none !important;
  border-radius: 10px !important;
  font-weight: 700 !important;
  padding: 0.55rem 1.2rem !important;
  box-shadow: 0 4px 12px rgba(13, 148, 136, 0.25) !important;
}
div.stButton > button[kind="primary"]:hover {
  transform: translateY(-1px);
  box-shadow: 0 6px 18px rgba(13, 148, 136, 0.35) !important;
}
div.stButton > button {
  border-radius: 10px !important;
  font-weight: 600 !important;
}

/* Sidebar Brand Card */
.sidebar-brand {
  padding: 6px 4px 12px 4px;
}
.sidebar-brand .brand-name {
  font-size: 1.12rem;
  font-weight: 800;
  color: #ffffff !important;
  letter-spacing: -0.02em;
}
.sidebar-brand .brand-tag {
  font-size: 0.76rem;
  color: #94a3b8 !important;
  margin-top: 2px;
}
.sidebar-status {
  border-radius: 10px;
  padding: 10px 12px;
  font-size: 0.78rem;
  line-height: 1.4;
  margin-top: 6px;
}
.sidebar-status.llm {
  background: rgba(13, 148, 136, 0.22);
  border: 1px solid rgba(45, 212, 191, 0.4);
  color: #ccfbf1 !important;
}
.sidebar-status.fb {
  background: rgba(217, 119, 6, 0.22);
  border: 1px solid rgba(251, 191, 36, 0.45);
  color: #fef3c7 !important;
}

/* Clean Glossary Cards */
.glossary-item {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 12px 14px;
  height: 100%;
}
.glossary-term {
  font-weight: 800;
  color: var(--teal-dark);
  font-size: 0.90rem;
  margin-bottom: 4px;
}
.glossary-def {
  font-size: 0.83rem;
  color: var(--text-muted);
  line-height: 1.45;
}

/* DataFrames & expanders */
div[data-testid="stExpander"] {
  background: var(--surface);
  border: 1px solid var(--border) !important;
  border-radius: 12px !important;
  box-shadow: 0 2px 10px rgba(15,23,42,0.03);
}
</style>
"""


def inject_theme() -> None:
    """Inject the unified design system CSS into the current Streamlit page."""
    st.markdown(_CSS, unsafe_allow_html=True)

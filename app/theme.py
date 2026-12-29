"""Minimal, Swiss-style engineering CSS design system."""

from __future__ import annotations

import streamlit as st

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
  --bg: #f8fafc;
  --surface: #ffffff;
  --surface-muted: #f1f5f9;
  --text: #0f172a;
  --text-2: #475569;
  --text-3: #64748b;
  --border: #e2e8f0;
  --accent: #0f766e;
  --accent-hover: #0d9488;
  --green: #15803d;
  --green-bg: #f0fdf4;
  --green-border: #bbf7d0;
  --amber: #b45309;
  --amber-bg: #fffbeb;
  --amber-border: #fde68a;
  --red: #b91c1c;
  --red-bg: #fef2f2;
  --red-border: #fecaca;
}

html, body, [class*="css"], .stApp {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
  color: var(--text);
}

.stApp { background: var(--bg); }
code, pre, .mono { font-family: 'JetBrains Mono', ui-monospace, monospace !important; }

.block-container {
  padding-top: 1.5rem !important;
  padding-bottom: 3rem !important;
  max-width: 1240px !important;
}

/* Sidebar: clean light-slate enterprise navigation */
section[data-testid="stSidebar"] {
  background: #ffffff !important;
  border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] a {
  border-radius: 7px !important;
  padding: 6px 10px !important;
  margin-bottom: 2px !important;
  font-size: 0.875rem !important;
  font-weight: 500 !important;
  color: #334155 !important;
}
section[data-testid="stSidebar"] a:hover {
  background: #f1f5f9 !important;
  color: #0f172a !important;
}
section[data-testid="stSidebar"] a[aria-current="page"] {
  background: #f0fdfa !important;
  color: #0f766e !important;
  font-weight: 600 !important;
  border-left: 3px solid #0f766e !important;
}

/* Brand block in sidebar */
.sb-brand {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 2px 2px 14px 2px;
  border-bottom: 1px solid var(--border);
  margin-bottom: 12px;
}
.sb-brand img {
  width: 32px;
  height: 32px;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: #fff;
  padding: 2px;
}
.sb-brand-name {
  font-size: 0.96rem;
  font-weight: 700;
  color: var(--text);
  letter-spacing: -0.02em;
  line-height: 1.1;
}
.sb-brand-ver {
  font-size: 0.72rem;
  color: var(--text-3);
  margin-top: 2px;
}
.sb-status {
  display: flex;
  align-items: center;
  gap: 7px;
  font-size: 0.78rem;
  color: var(--text-2);
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 8px 10px;
  margin-top: 8px;
}
.sb-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  flex-shrink: 0;
}
.sb-dot.on  { background: #16a34a; }
.sb-dot.fb  { background: #d97706; }
.sb-user {
  border-top: 1px solid var(--border);
  padding-top: 12px;
  margin-top: 16px;
}
.sb-user-name { font-size: 0.84rem; font-weight: 600; color: var(--text); line-height: 1.25; }
.sb-user-mail { font-size: 0.75rem; color: var(--text-3); margin-bottom: 8px; }

/* Page Header (clean, flat, sharp) */
.pg-head {
  padding-bottom: 14px;
  margin-bottom: 20px;
  border-bottom: 1px solid var(--border);
}
.pg-head h1 {
  font-size: 1.45rem !important;
  font-weight: 700 !important;
  letter-spacing: -0.025em;
  color: var(--text) !important;
  margin: 0 0 4px 0 !important;
  padding: 0 !important;
}
.pg-head p {
  font-size: 0.90rem;
  color: var(--text-2);
  margin: 0;
  line-height: 1.45;
}

/* KPI Metric Card */
.metric-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 14px 16px;
  height: 100%;
}
.metric-lbl {
  font-size: 0.74rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--text-3);
  margin-bottom: 6px;
}
.metric-val {
  font-size: 1.45rem;
  font-weight: 700;
  color: var(--text);
  letter-spacing: -0.02em;
  line-height: 1.15;
}
.metric-sub {
  font-size: 0.78rem;
  color: var(--text-3);
  margin-top: 5px;
}
.metric-delta {
  display: inline-block;
  margin-top: 5px;
  font-size: 0.75rem;
  font-weight: 600;
}
.metric-delta.pos { color: var(--green); }
.metric-delta.neg { color: var(--red); }

/* Subtle inline note */
.note-bar {
  background: var(--surface);
  border: 1px solid var(--border);
  border-left: 3px solid var(--accent);
  border-radius: 8px;
  padding: 10px 14px;
  font-size: 0.855rem;
  color: var(--text-2);
  margin: 8px 0 16px 0;
  line-height: 1.5;
}
.note-bar.warn {
  background: var(--amber-bg);
  border-color: var(--amber-border);
  border-left-color: var(--amber);
  color: #78350f;
}

/* Horizontal pipeline step bar (flat, calm, zero neon) */
.pipe-bar {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 12px 16px;
  margin: 12px 0 16px 0;
}
.pipe-meta {
  font-size: 0.72rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--text-3);
  margin-bottom: 10px;
}
.pipe-steps {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  align-items: center;
}
.pipe-item {
  font-size: 0.76rem;
  font-weight: 500;
  padding: 4px 10px;
  border-radius: 6px;
  border: 1px solid var(--border);
  background: var(--bg);
  color: var(--text-3);
}
.pipe-item.done {
  background: var(--green-bg);
  border-color: var(--green-border);
  color: var(--green);
  font-weight: 600;
}
.pipe-item.active {
  background: var(--accent);
  border-color: var(--accent);
  color: #ffffff;
  font-weight: 600;
}
.pipe-sep { color: #cbd5e1; font-size: 0.8rem; }

/* Iteration / Decision Row Cards */
.log-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 14px 18px;
  margin-bottom: 10px;
}
.log-card.accepted { border-left: 3px solid #16a34a; }
.log-card.rejected { border-left: 3px solid #cbd5e1; }
.log-card.invalid  { border-left: 3px solid #dc2626; }
.log-card.active   { border-left: 3px solid #0f766e; }
.log-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 8px;
}
.log-title {
  font-size: 0.94rem;
  font-weight: 600;
  color: var(--text);
}
.log-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 10px 18px;
  margin-top: 8px;
  padding-top: 8px;
  border-top: 1px solid #f1f5f9;
  font-size: 0.835rem;
  line-height: 1.45;
  color: var(--text-2);
}
@media (max-width: 760px) {
  .log-grid { grid-template-columns: 1fr; }
}
.log-k {
  font-size: 0.69rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--text-3);
  margin-bottom: 2px;
}

/* Badges (flat, restrained) */
.ev-row { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; }
.tag {
  display: inline-block;
  font-size: 0.72rem;
  font-weight: 600;
  padding: 2px 8px;
  margin-right: 4px;
  border-radius: 5px;
  border: 1px solid transparent;
}
.tag-llm      { background: #f0fdfa; border-color: #99f6e4; color: #0f766e; }
.tag-fallback { background: var(--amber-bg); border-color: var(--amber-border); color: var(--amber); }
.tag-system   { background: var(--surface-muted); border-color: var(--border); color: var(--text-2); }
.tag-ok       { background: var(--green-bg); border-color: var(--green-border); color: var(--green); }
.tag-bad      { background: var(--red-bg); border-color: var(--red-border); color: var(--red); }
.tag-muted    { background: var(--surface-muted); border-color: var(--border); color: var(--text-3); }

/* Summary winner bar */
.winner-bar {
  background: #0f172a;
  color: #ffffff;
  border-radius: 10px;
  padding: 18px 22px;
  margin-bottom: 16px;
}
.winner-bar .wk { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em; color: #94a3b8; font-weight: 600; }
.winner-bar h2 { color: #ffffff !important; margin: 4px 0 6px 0 !important; font-size: 1.35rem !important; font-weight: 700 !important; }
.winner-bar p { color: #cbd5e1; margin: 0; font-size: 0.88rem; }

/* Buttons */
div.stButton > button[kind="primary"] {
  background: var(--accent) !important;
  border: 1px solid var(--accent) !important;
  border-radius: 7px !important;
  font-weight: 600 !important;
  font-size: 0.875rem !important;
  box-shadow: none !important;
}
div.stButton > button[kind="primary"]:hover {
  background: var(--accent-hover) !important;
  border-color: var(--accent-hover) !important;
}
div.stButton > button {
  border-radius: 7px !important;
  font-weight: 500 !important;
  font-size: 0.875rem !important;
}

div[data-testid="stExpander"] {
  background: var(--surface);
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
}
</style>
"""


def inject_theme() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)

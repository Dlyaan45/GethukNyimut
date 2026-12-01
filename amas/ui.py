import base64
import html
import io
from urllib.parse import urlencode

import streamlit as st
from PIL import Image

STYLE = """
<style>
:root {
  --mas-bg: #080e1b;
  --mas-panel: #111a2d;
  --mas-panel-2: #172137;
  --mas-line: rgba(148, 163, 184, 0.16);
  --mas-text: #e9eef8;
  --mas-muted: #8fa2bd;
  --mas-gold: #ffb347;
  --mas-gold-2: #ffd889;
  --mas-teal: #3dd6b0;
  --mas-red: #ff7272;
  --mas-blue: #6ea8ff;
}

[data-testid="stAppViewContainer"] {
  background:
    radial-gradient(1100px 520px at 88% -8%, rgba(255, 179, 71, 0.13), transparent 62%),
    radial-gradient(900px 520px at -10% 18%, rgba(110, 168, 255, 0.10), transparent 60%),
    var(--mas-bg);
}
header[data-testid="stHeader"] { display: none; }
div.block-container { padding-top: 1.1rem; padding-bottom: 4rem; max-width: 1500px; }
h1, h2, h3, h4 { color: var(--mas-text); letter-spacing: -0.02em; }
p, li { color: var(--mas-muted); }
a { text-decoration: none; }

section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0e1729 0%, #0a1120 100%);
  border-right: 1px solid var(--mas-line);
}
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] { padding: 1.1rem 0.8rem; }
section[data-testid="stSidebar"] ::-webkit-scrollbar { width: 5px; }
section[data-testid="stSidebar"] ::-webkit-scrollbar-thumb { background: rgba(255, 179, 71, 0.35); border-radius: 9px; }

button[kind="primary"] {
  background: linear-gradient(95deg, #ff9f43, #ffd27a) !important;
  color: #2a1906 !important;
  border: none !important;
  border-radius: 12px !important;
  font-weight: 700 !important;
}
button[kind="secondary"] {
  border: 1px solid var(--mas-line) !important;
  border-radius: 12px !important;
  color: var(--mas-text) !important;
  background: rgba(255, 255, 255, 0.035) !important;
}
button:hover { transform: translateY(-1px); }
[data-testid="stExpander"] {
  border: 1px solid var(--mas-line) !important;
  border-radius: 16px !important;
  background: rgba(17, 26, 45, 0.65) !important;
  overflow: hidden;
}
[data-testid="stExpander"] summary { color: var(--mas-text) !important; }
[data-testid="stExpanderToggleIcon"] { color: var(--mas-gold) !important; }
[data-testid="stDataFrame"] {
  border: 1px solid var(--mas-line);
  border-radius: 16px;
  overflow: hidden;
}
[data-testid="stTabs"] [role="tab"] { color: var(--mas-muted) !important; font-weight: 600 !important; }
[data-testid="stTabs"] [aria-selected="true"] {
  color: var(--mas-gold) !important;
  border-color: var(--mas-gold) !important;
}
[data-testid="stAlert"] { border-radius: 14px !important; }
[data-testid="stMetric"] {
  background: rgba(17, 26, 45, 0.7);
  border: 1px solid var(--mas-line);
  border-radius: 16px;
  padding: 12px 14px;
}
[data-testid="stCameraInput"] [data-testid="stBaseButton-secondary"] { width: 100%; }

.mas-topbar {
  display: flex; align-items: center; justify-content: space-between; gap: 16px;
  padding: 12px 18px; margin-bottom: 24px;
  background: rgba(14, 22, 39, 0.78);
  border: 1px solid var(--mas-line);
  border-radius: 18px;
  backdrop-filter: blur(14px);
}
.mas-brand { display: flex; align-items: center; gap: 12px; }
.mas-logo {
  width: 40px; height: 40px; border-radius: 13px; display: grid; place-items: center;
  background: linear-gradient(140deg, #ff9f43, #ffd889);
  color: #2a1906; font-weight: 900; font-size: 14px; letter-spacing: -0.04em;
  box-shadow: 0 8px 24px rgba(255, 159, 67, 0.25);
}
.mas-brand-name { font-size: 15px; font-weight: 800; letter-spacing: 0.1em; color: var(--mas-text); }
.mas-brand-sub { font-size: 11px; color: var(--mas-muted); letter-spacing: 0.04em; }
.mas-topbar-right { display: flex; align-items: center; gap: 12px; }
.mas-version { font-size: 11px; color: var(--mas-muted); font-family: ui-monospace, monospace; }
.mas-pill {
  display: inline-flex; align-items: center; gap: 8px; padding: 7px 12px;
  border-radius: 999px; font-size: 11px; font-weight: 700; letter-spacing: 0.04em;
  border: 1px solid rgba(61, 214, 176, 0.28);
  background: rgba(61, 214, 176, 0.10); color: #9af0d8;
}
.mas-dot {
  width: 7px; height: 7px; border-radius: 50%; background: var(--mas-teal);
  box-shadow: 0 0 0 4px rgba(61, 214, 176, 0.12);
}

.mas-side-brand { display: flex; align-items: center; gap: 11px; margin: 2px 6px 22px; }
.mas-side-title { font-size: 15px; font-weight: 800; letter-spacing: 0.08em; color: var(--mas-text); }
.mas-side-sub { font-size: 10px; color: var(--mas-muted); letter-spacing: 0.06em; }
.mas-side-label {
  font-size: 10px; color: var(--mas-muted); font-weight: 700; letter-spacing: 0.16em;
  text-transform: uppercase; margin: 0 8px 10px;
}
.mas-nav { display: flex; flex-direction: column; gap: 5px; }
.mas-nav a {
  display: flex; align-items: center; gap: 12px; padding: 11px 13px;
  border-radius: 12px; border: 1px solid transparent;
  color: #9fb0c9; font-size: 13px; font-weight: 600; transition: all 0.18s ease;
}
.mas-nav a:hover { background: rgba(255, 255, 255, 0.055); color: #fff; transform: translateX(2px); }
.mas-nav a.active {
  background: linear-gradient(90deg, rgba(255, 179, 71, 0.20), rgba(255, 179, 71, 0.03));
  border-color: rgba(255, 179, 71, 0.30); color: #ffd9a8;
}
.mas-nav svg { width: 18px; height: 18px; flex: 0 0 18px; }
.mas-side-foot {
  margin: 22px 6px 4px; padding: 14px; border-radius: 14px;
  border: 1px solid var(--mas-line); background: rgba(255, 255, 255, 0.03);
}
.mas-side-foot-title { font-size: 11px; font-weight: 800; color: var(--mas-text); margin-bottom: 8px; }
.mas-side-foot p { font-size: 10px; line-height: 1.6; margin: 0; color: var(--mas-muted); }

.mas-hero {
  position: relative; overflow: hidden; padding: 34px 36px;
  border: 1px solid rgba(255, 179, 71, 0.22); border-radius: 24px;
  background:
    radial-gradient(520px 240px at 92% 0%, rgba(255, 179, 71, 0.20), transparent 70%),
    linear-gradient(135deg, rgba(24, 34, 56, 0.95), rgba(14, 21, 37, 0.96));
  box-shadow: 0 24px 70px rgba(0, 0, 0, 0.25);
}
.mas-hero::after {
  content: ""; position: absolute; right: -60px; bottom: -140px;
  width: 320px; height: 320px; border-radius: 50%;
  border: 1px solid rgba(255, 179, 71, 0.14);
  box-shadow: 0 0 0 38px rgba(255, 179, 71, 0.035), 0 0 0 76px rgba(255, 179, 71, 0.02);
}
.mas-eyebrow {
  font-size: 10px; font-weight: 800; letter-spacing: 0.2em;
  text-transform: uppercase; color: var(--mas-gold);
}
.mas-hero h1 {
  font-size: clamp(28px, 3.7vw, 44px); line-height: 1.1; margin: 12px 0 12px;
  background: linear-gradient(92deg, #ffffff 12%, #ffd889 96%);
  -webkit-background-clip: text; background-clip: text; color: transparent;
  max-width: 820px;
}
.mas-hero p { max-width: 720px; font-size: 14px; line-height: 1.65; margin: 0; }
.mas-hero-chips { display: flex; flex-wrap: wrap; gap: 9px; margin-top: 22px; position: relative; z-index: 1; }
.mas-chip {
  padding: 7px 12px; border-radius: 999px; font-size: 11px; font-weight: 600;
  color: #dce6f6; border: 1px solid var(--mas-line); background: rgba(255, 255, 255, 0.045);
}
.mas-chip b { color: var(--mas-gold-2); }

.mas-page-head {
  padding: 20px 24px; margin-bottom: 22px; border-radius: 20px;
  border: 1px solid var(--mas-line);
  background: linear-gradient(120deg, rgba(24, 34, 56, 0.9), rgba(14, 21, 37, 0.85));
}
.mas-page-head h1 { font-size: clamp(24px, 2.6vw, 34px); margin: 8px 0 6px; }
.mas-page-head p { margin: 0; font-size: 13px; line-height: 1.6; }
.mas-page-head .mas-badge { float: right; margin-top: 2px; }

.mas-section { margin: 30px 0 14px; }
.mas-section h2 { font-size: 20px; margin: 7px 0 4px; }
.mas-section p { font-size: 12px; margin: 0; }

.mas-grid { display: grid; gap: 16px; }
.mas-grid-4 { grid-template-columns: repeat(4, minmax(0, 1fr)); }
.mas-grid-3 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
.mas-grid-2 { grid-template-columns: minmax(0, 1.35fr) minmax(0, 1fr); }
.mas-samples { display: grid; grid-template-columns: repeat(auto-fill, minmax(148px, 1fr)); gap: 12px; }
@media (max-width: 1180px) {
  .mas-grid-4 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .mas-grid-3 { grid-template-columns: repeat(1, minmax(0, 1fr)); }
  .mas-grid-2 { grid-template-columns: 1fr; }
}
@media (max-width: 640px) {
  .mas-grid-4 { grid-template-columns: 1fr; }
  .mas-topbar { padding: 10px 14px; }
  .mas-hero { padding: 24px; }
}

.mas-card {
  padding: 19px; border-radius: 19px; border: 1px solid var(--mas-line);
  background: linear-gradient(160deg, rgba(255, 255, 255, 0.058), rgba(255, 255, 255, 0.018));
  box-shadow: 0 14px 34px rgba(0, 0, 0, 0.14);
}
.mas-kpi { position: relative; overflow: hidden; }
.mas-kpi::before {
  content: ""; position: absolute; inset: 0 auto 0 0; width: 3px;
  background: linear-gradient(180deg, var(--mas-gold), transparent);
}
.mas-kpi.teal::before { background: linear-gradient(180deg, var(--mas-teal), transparent); }
.mas-kpi.blue::before { background: linear-gradient(180deg, var(--mas-blue), transparent); }
.mas-kpi-label { font-size: 10px; font-weight: 800; letter-spacing: 0.14em; text-transform: uppercase; color: var(--mas-muted); }
.mas-kpi-value { font-size: 30px; font-weight: 800; color: var(--mas-text); margin: 10px 0 4px; letter-spacing: -0.04em; }
.mas-kpi-value.gold { color: var(--mas-gold-2); }
.mas-kpi-value.teal { color: #8cefd6; }
.mas-kpi-value.blue { color: #a9ceff; }
.mas-kpi-hint { font-size: 11px; color: var(--mas-muted); line-height: 1.45; }

.mas-module { display: block; color: inherit; transition: transform 0.18s ease, border-color 0.18s ease; }
.mas-module:hover { transform: translateY(-4px); border-color: rgba(255, 179, 71, 0.45); }
.mas-icon {
  width: 46px; height: 46px; border-radius: 15px; display: grid; place-items: center;
  background: rgba(255, 179, 71, 0.13); color: var(--mas-gold);
}
.mas-icon.teal { background: rgba(61, 214, 176, 0.13); color: var(--mas-teal); }
.mas-icon.blue { background: rgba(110, 168, 255, 0.13); color: var(--mas-blue); }
.mas-icon svg { width: 23px; height: 23px; }
.mas-module h3 { font-size: 17px; margin: 16px 0 7px; }
.mas-module p { font-size: 12px; line-height: 1.6; min-height: 58px; margin: 0; }
.mas-module-foot { display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-top: 16px; }
.mas-link { color: var(--mas-gold); font-size: 12px; font-weight: 700; display: inline-flex; align-items: center; gap: 6px; }
.mas-link svg { width: 15px; height: 15px; }
.mas-tag {
  font-size: 10px; padding: 4px 8px; border-radius: 999px;
  border: 1px solid var(--mas-line); color: var(--mas-muted); background: rgba(255, 255, 255, 0.03);
}

.mas-panel { padding: 20px; border-radius: 19px; border: 1px solid var(--mas-line); background: rgba(14, 21, 37, 0.72); }
.mas-panel h3 { font-size: 16px; margin: 0 0 3px; }
.mas-panel-sub { font-size: 11px; color: var(--mas-muted); margin-bottom: 16px; }
.mas-line-row { display: flex; align-items: center; justify-content: space-between; gap: 12px; padding: 11px 0; border-bottom: 1px solid rgba(148, 163, 184, 0.10); }
.mas-line-row:last-child { border-bottom: none; padding-bottom: 0; }
.mas-line-title { font-size: 12px; font-weight: 700; color: var(--mas-text); }
.mas-line-meta { font-size: 10px; color: var(--mas-muted); margin-top: 3px; }
.mas-line-value { font-size: 12px; font-weight: 700; color: var(--mas-gold-2); white-space: nowrap; }
.mas-progress { height: 5px; margin-top: 8px; border-radius: 99px; background: rgba(255, 255, 255, 0.08); overflow: hidden; }
.mas-progress span { display: block; height: 100%; border-radius: 99px; background: linear-gradient(90deg, #ff9f43, #ffd889); }
.mas-badge { display: inline-block; font-size: 10px; font-weight: 800; padding: 4px 9px; border-radius: 999px; letter-spacing: 0.03em; }
.mas-badge.ok { color: #9af0d8; background: rgba(61, 214, 176, 0.12); border: 1px solid rgba(61, 214, 176, 0.28); }
.mas-badge.warn { color: #ffe0a3; background: rgba(255, 179, 71, 0.12); border: 1px solid rgba(255, 179, 71, 0.28); }
.mas-badge.bad { color: #ffb3b3; background: rgba(255, 114, 114, 0.12); border: 1px solid rgba(255, 114, 114, 0.28); }
.mas-muted { color: var(--mas-muted); font-size: 11px; }

.mas-sample {
  display: block; overflow: hidden; border-radius: 14px; padding: 0;
  border: 1px solid var(--mas-line); background: rgba(255, 255, 255, 0.03); transition: all 0.18s ease;
}
.mas-sample:hover { transform: translateY(-3px); border-color: rgba(255, 179, 71, 0.5); }
.mas-sample.selected { border-color: var(--mas-gold); box-shadow: 0 0 0 1px rgba(255, 179, 71, 0.35); }
.mas-sample img { width: 100%; height: 92px; object-fit: cover; display: block; }
.mas-sample span { display: block; padding: 8px 9px; font-size: 10px; color: #c9d6e9; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

.mas-verdict {
  padding: 16px 20px; border-radius: 16px; margin-bottom: 16px;
  border: 1px solid var(--mas-line); border-left: 4px solid var(--mas-gold);
  background: linear-gradient(90deg, rgba(255, 179, 71, 0.12), rgba(255, 255, 255, 0.02));
}
.mas-verdict.ok { border-left-color: var(--mas-teal); background: linear-gradient(90deg, rgba(61, 214, 176, 0.12), rgba(255, 255, 255, 0.02)); }
.mas-verdict.bad { border-left-color: var(--mas-red); background: linear-gradient(90deg, rgba(255, 114, 114, 0.12), rgba(255, 255, 255, 0.02)); }
.mas-verdict h3 { margin: 0 0 4px; font-size: 18px; }
.mas-verdict p { margin: 0; font-size: 11px; }
.mas-metric-row { display: flex; justify-content: space-between; gap: 12px; padding: 8px 0; border-bottom: 1px dashed rgba(148, 163, 184, 0.14); }
.mas-metric-row:last-child { border-bottom: none; }
.mas-metric-key { font-size: 11px; color: var(--mas-muted); text-transform: capitalize; }
.mas-metric-val { font-size: 11px; font-weight: 700; color: var(--mas-text); text-align: right; }
.mas-empty { padding: 22px; text-align: center; border: 1px dashed var(--mas-line); border-radius: 16px; }
.mas-empty strong { display: block; font-size: 12px; color: var(--mas-text); margin-bottom: 5px; }
.mas-empty span { font-size: 11px; color: var(--mas-muted); }
.mas-footer {
  margin-top: 34px; padding-top: 16px; border-top: 1px solid var(--mas-line);
  display: flex; justify-content: space-between; gap: 12px;
  font-size: 10px; color: var(--mas-muted); letter-spacing: 0.04em;
}
</style>
"""

ICONS = {
    "grid": '<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
    "cassava": '<path d="M20 4c-8 0-14 3-14 10a6 6 0 0 0 6 6c7 0 10-6 8-16Z"/><path d="M4 20c3-5 7-8 12-10"/>',
    "frying": '<path d="M12 3s5 4 5 9a5 5 0 0 1-10 0c0-2 1-4 2-5 0 2 1 3 2 3 1-3 1-5 1-7Z"/>',
    "dough": '<path d="M12 3c4 4 7 7 7 11a7 7 0 1 1-14 0c0-4 3-7 7-11Z"/><path d="M9 15c1 1 2 1 3 0s2-1 3 0"/>',
    "calibration": '<path d="M4 7h16M4 17h16"/><circle cx="9" cy="7" r="2"/><circle cx="15" cy="17" r="2"/>',
    "database": '<ellipse cx="12" cy="5" rx="7" ry="3"/><path d="M5 5v7c0 1.7 3.1 3 7 3s7-1.3 7-3V5"/><path d="M5 12v7c0 1.7 3.1 3 7 3s7-1.3 7-3v-7"/>',
    "spark": '<path d="M12 2v4M12 18v4M2 12h4M18 12h4M5 5l3 3M16 16l3 3M19 5l-3 3M8 16l-3 3"/>',
    "check": '<path d="m5 13 4 4L19 7"/>',
    "arrow": '<path d="M5 12h14M13 6l6 6-6 6"/>',
}


def esc(value):
    return html.escape(str(value), quote=True)


def icon(name, size=None):
    style = f' width="{size}" height="{size}"' if size else ""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"{style} fill="none" '
        f'stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{ICONS.get(name, ICONS["spark"])}</svg>'
    )


def page_link(slug, **params):
    return "?" + urlencode({"page": slug, **params})


def apply_theme():
    st.markdown(STYLE, unsafe_allow_html=True)


def topbar(version, status="Sistem siap"):
    st.markdown(
        f'<div class="mas-topbar"><div class="mas-brand">'
        f'<span class="mas-logo">AC</span><div><div class="mas-brand-name">AMAS·CV</div>'
        f'<div class="mas-brand-sub">PRODUCTION INTELLIGENCE</div></div></div>'
        f'<div class="mas-topbar-right"><span class="mas-pill"><span class="mas-dot"></span>{esc(status)}</span>'
        f'<span class="mas-version">v{esc(version)}</span></div></div>',
        unsafe_allow_html=True,
    )


def sidebar(items, active, ready_text):
    links = []
    for item in items:
        active_class = " active" if item["slug"] == active else ""
        links.append(
            f'<a class="{active_class}" href="{esc(page_link(item["slug"]))}">'
            f'{icon(item["icon"])}<span>{esc(item["label"])}</span></a>'
        )
    st.sidebar.markdown(
        f'<div class="mas-side-brand"><span class="mas-logo">AC</span><div>'
        f'<div class="mas-side-title">AMAS·CV</div><div class="mas-side-sub">INSPEKSI GETRUK CERDAS</div></div></div>'
        f'<div class="mas-side-label">Navigasi</div><nav class="mas-nav">{"".join(links)}</nav>'
        f'<div class="mas-side-foot"><div class="mas-side-foot-title">Status model</div><p>{esc(ready_text)}</p></div>',
        unsafe_allow_html=True,
    )


def hero(kicker, title, subtitle, chips):
    chips_html = "".join(f'<span class="mas-chip">{chip}</span>' for chip in chips)
    st.markdown(
        f'<section class="mas-hero"><div class="mas-eyebrow">{esc(kicker)}</div>'
        f'<h1>{esc(title)}</h1><p>{esc(subtitle)}</p>'
        f'<div class="mas-hero-chips">{chips_html}</div></section>',
        unsafe_allow_html=True,
    )


def page_head(eyebrow, title, subtitle, badge=None, tone="ok"):
    badge_html = f'<span class="mas-badge {tone}">{esc(badge)}</span>' if badge else ""
    st.markdown(
        f'<section class="mas-page-head">{badge_html}<div class="mas-eyebrow">{esc(eyebrow)}</div>'
        f'<h1>{esc(title)}</h1><p>{esc(subtitle)}</p></section>',
        unsafe_allow_html=True,
    )


def section(eyebrow, title, subtitle=""):
    sub = f'<p>{esc(subtitle)}</p>' if subtitle else ""
    st.markdown(
        f'<div class="mas-section"><div class="mas-eyebrow">{esc(eyebrow)}</div>'
        f'<h2>{esc(title)}</h2>{sub}</div>',
        unsafe_allow_html=True,
    )


def kpi(label, value, hint, tone="gold"):
    st.markdown(
        f'<div class="mas-card mas-kpi {tone}"><div class="mas-kpi-label">{esc(label)}</div>'
        f'<div class="mas-kpi-value {tone}">{esc(value)}</div>'
        f'<div class="mas-kpi-hint">{esc(hint)}</div></div>',
        unsafe_allow_html=True,
    )


def module_card(slug, title, description, tag, icon_name, tone="gold"):
    st.markdown(
        f'<a class="mas-card mas-module" href="{esc(page_link(slug))}">'
        f'<span class="mas-icon {tone}">{icon(icon_name)}</span><h3>{esc(title)}</h3>'
        f'<p>{esc(description)}</p><div class="mas-module-foot">'
        f'<span class="mas-link">Buka modul {icon("arrow")}</span><span class="mas-tag">{esc(tag)}</span>'
        f'</div></a>',
        unsafe_allow_html=True,
    )


def badge(text, tone="ok"):
    return f'<span class="mas-badge {tone}">{esc(text)}</span>'


def line_row(title, meta, value, progress=None):
    bar = f'<div class="mas-progress"><span style="width:{max(0, min(100, progress))}%"></span></div>' if progress is not None else ""
    return (
        f'<div class="mas-line-row"><div><div class="mas-line-title">{esc(title)}</div>'
        f'<div class="mas-line-meta">{esc(meta)}</div>{bar}</div>'
        f'<div class="mas-line-value">{value}</div></div>'
    )


def panel(title, subtitle, rows_html):
    st.markdown(
        f'<div class="mas-panel"><h3>{esc(title)}</h3><div class="mas-panel-sub">{esc(subtitle)}</div>'
        f'{"".join(rows_html)}</div>',
        unsafe_allow_html=True,
    )


def metric_rows(pairs):
    rows = "".join(
        f'<div class="mas-metric-row"><span class="mas-metric-key">{esc(key)}</span>'
        f'<span class="mas-metric-val">{esc(value)}</span></div>'
        for key, value in pairs
    )
    st.markdown(f'<div class="mas-card" style="padding:14px 16px">{rows}</div>', unsafe_allow_html=True)


def verdict(level, title, detail):
    tone = {"ok": "ok", "warn": "", "bad": "bad"}.get(level, "")
    st.markdown(
        f'<div class="mas-verdict {tone}"><h3>{esc(title)}</h3><p>{esc(detail)}</p></div>',
        unsafe_allow_html=True,
    )


def empty_state(title, body):
    st.markdown(
        f'<div class="mas-empty"><strong>{esc(title)}</strong><span>{esc(body)}</span></div>',
        unsafe_allow_html=True,
    )


def image_data_uri(path):
    with Image.open(path) as source:
        thumb = source.convert("RGB")
        thumb.thumbnail((360, 200))
        buffer = io.BytesIO()
        thumb.save(buffer, format="JPEG", quality=78)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def sample_gallery(samples, selected, current_page="beranda"):
    cards = []
    for name in samples:
        selected_class = " selected" if name == selected else ""
        cards.append(
            f'<a class="mas-sample{selected_class}" href="{esc(page_link(current_page, sample=name))}">'
            f'<img src="{image_data_uri(samples[name])}" alt="{esc(name)}">'
            f'<span>{esc(name)}</span></a>'
        )
    st.markdown(f'<div class="mas-samples">{"".join(cards)}</div>', unsafe_allow_html=True)


def footer(version):
    st.markdown(
        f'<div class="mas-footer"><span>AMAS·CV · ASMORO AI MONITORING SYSTEM</span>'
        f'<span>Computer Vision v{esc(version)} · Lokal &amp; offline</span></div>',
        unsafe_allow_html=True,
    )

"""
PepMosaic: peptide-resolved mapping, statistics and visualization of quantitative proteomics data.

Developed by Deeptarup Biswas (Steen lab, Boston Children's Hospital).
The Woods plot module is adapted from PlotaPep (J. Saturno, Boston Children's Hospital)
and re-implemented in Python with corrected fold-change direction and per-figure data binding.
"""

import hashlib
import io
import re
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy import stats

# ---------------------------------------------------------------------------
# PAGE SETUP
# ---------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
LOGO_PATH = APP_DIR / "assets" / "pepmosaic_logo.png"
FAVICON_PATH = APP_DIR / "assets" / "favicon.png"

st.set_page_config(
    page_title="PepMosaic",
    page_icon=str(FAVICON_PATH) if FAVICON_PATH.exists() else "🧩",
    layout="wide",
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

DOMAIN_GREYS = ["#D9D9D9", "#A6A6A6"]  # alternating light and mid grey for domain blocks
DEFAULT_HEXES = ["#EF553B", "#00CC96", "#AB63FA", "#FFA15A", "#19D3F3",
                 "#FF6692", "#B6E880", "#FF97FF", "#FECB52"]

THEMES = {
    "light": dict(template="plotly_white", paper="#FFFFFF", bg="#FFFFFF", fg="#000000",
                  grid="#E5E5E5", sub="#F0F2F6", muted="#9E9E9E",
                  mapped="#0044CC", unmapped="#9A9A9A"),
    "dark": dict(template="plotly_dark", paper="#0E1117", bg="#0E1117", fg="#FAFAFA",
                 grid="#2B3038", sub="#262730", muted="#6B6F76",
                 mapped="#4DA3FF", unmapped="#6B6F76"),
}

MIME = {"png": "image/png", "svg": "image/svg+xml", "pdf": "application/pdf",
        "html": "text/html", "csv": "text/csv", "zip": "application/zip"}


# ---------------------------------------------------------------------------
# GENERAL HELPERS
# ---------------------------------------------------------------------------
def extract_clean_sequence(mod_seq):
    seq = re.sub(r'^[a-z]\(UniMod:\d+\)', '', str(mod_seq))
    seq = re.sub(r'\(UniMod:\d+\)', '', seq)
    return seq


def has_missed_cleavage(seq):
    return bool(re.search(r'[KR](?!P)(?!$)', str(seq)))


def hex_to_rgb(hex_color):
    h = str(hex_color).lstrip('#')
    if len(h) == 3:
        h = ''.join(c * 2 for c in h)
    if len(h) != 6:
        return (128, 128, 128)
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def hex_to_rgba(hex_color, opacity):
    """Hex colour to an rgba() string so fills can be transparent while borders stay solid."""
    if str(hex_color).startswith("rgb"):
        return hex_color
    r, g, b = hex_to_rgb(hex_color)
    return f"rgba({r},{g},{b},{opacity})"


def text_on(hex_color):
    """Black or white text, whichever reads better on the given background colour."""
    r, g, b = hex_to_rgb(hex_color)
    return "#000000" if (0.299 * r + 0.587 * g + 0.114 * b) > 150 else "#FFFFFF"


def nice_step(span):
    if span <= 0 or not np.isfinite(span):
        return 1.0
    raw = span / 4.0
    mag = 10 ** np.floor(np.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * mag:
            return m * mag
    return 10 * mag


def mirror_ticks(max_abs):
    """Symmetric range with absolute-value tick labels for mirrored plots."""
    max_abs = float(max_abs) if np.isfinite(max_abs) and max_abs > 0 else 1.0
    step = nice_step(max_abs)
    top = np.ceil(max_abs / step) * step
    vals = np.arange(-top, top + step / 2, step)
    text = [f"{abs(v):g}" for v in vals]
    return [-top * 1.05, top * 1.05], vals.tolist(), text


def bh_adjust(pvals):
    p = np.asarray(pvals, dtype=float)
    out = np.full(p.shape, np.nan)
    mask = np.isfinite(p)
    n = int(mask.sum())
    if n == 0:
        return out
    ps = p[mask]
    order = np.argsort(ps)
    ranked = ps[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(n)
    adj[order] = np.clip(ranked, 0, 1)
    out[mask] = adj
    return out


@st.cache_data(show_spinner=False)
def load_csv(file):
    return pd.read_csv(file)


@st.cache_data(show_spinner=False)
def load_fasta(file):
    fasta_dict = {}
    content = file.getvalue().decode("utf-8").splitlines()
    current_id, current_seq = "", []
    for line in content:
        if line.startswith(">"):
            if current_id:
                fasta_dict[current_id] = "".join(current_seq)
            match = re.search(r'\|([^|]+)\|', line)
            current_id = match.group(1) if match else line.strip()[1:].split()[0]
            current_seq = []
        else:
            current_seq.append(line.strip())
    if current_id:
        fasta_dict[current_id] = "".join(current_seq)
    return fasta_dict


# ---------------------------------------------------------------------------
# STATISTICS (Woods plot module)
# ---------------------------------------------------------------------------
def t_test_matrix(A, B, equal_var, min_n):
    """Row-wise two-sample t-test on matrices with NaNs. Returns diff, p, ci_half, nA, nB."""
    nA = np.sum(np.isfinite(A), axis=1).astype(float)
    nB = np.sum(np.isfinite(B), axis=1).astype(float)
    with np.errstate(all="ignore"):
        mA, mB = np.nanmean(A, axis=1), np.nanmean(B, axis=1)
        vA, vB = np.nanvar(A, axis=1, ddof=1), np.nanvar(B, axis=1, ddof=1)
        diff = mA - mB
        if equal_var:
            dof = nA + nB - 2
            sp = ((nA - 1) * vA + (nB - 1) * vB) / dof
            se = np.sqrt(sp * (1 / nA + 1 / nB))
        else:
            se = np.sqrt(vA / nA + vB / nB)
            dof = se ** 4 / ((vA / nA) ** 2 / (nA - 1) + (vB / nB) ** 2 / (nB - 1))
        tval = diff / se
        p = 2 * stats.t.sf(np.abs(tval), dof)
        ci = stats.t.ppf(0.975, dof) * se
    bad = (nA < min_n) | (nB < min_n) | ~np.isfinite(se) | (se == 0)
    p[bad] = np.nan
    ci[bad] = np.nan
    diff[(nA < min_n) | (nB < min_n)] = np.nan
    return diff, p, ci, nA, nB


def mw_test_matrix(A, B, min_n):
    nA = np.sum(np.isfinite(A), axis=1).astype(float)
    nB = np.sum(np.isfinite(B), axis=1).astype(float)
    with np.errstate(all="ignore"):
        diff = np.nanmean(A, axis=1) - np.nanmean(B, axis=1)
    p = np.full(A.shape[0], np.nan)
    for i in range(A.shape[0]):
        if nA[i] >= min_n and nB[i] >= min_n:
            a, b = A[i][np.isfinite(A[i])], B[i][np.isfinite(B[i])]
            try:
                p[i] = stats.mannwhitneyu(a, b, alternative="two-sided").pvalue
            except ValueError:
                p[i] = np.nan
    diff[(nA < min_n) | (nB < min_n)] = np.nan
    return diff, p, np.full(A.shape[0], np.nan), nA, nB


def run_test(A, B, test, min_n):
    if test == "Welch t-test":
        return t_test_matrix(A, B, equal_var=False, min_n=min_n)
    if test == "Student t-test":
        return t_test_matrix(A, B, equal_var=True, min_n=min_n)
    return mw_test_matrix(A, B, min_n=min_n)


@st.cache_data(show_spinner=False)
def dedup_dataset(df_raw, cols, zero_blank):
    d = df_raw[['Protein.Group', 'Stripped.Sequence', 'Modified.Sequence'] + list(cols)].copy()
    if zero_blank:
        d[list(cols)] = d[list(cols)].replace(0, np.nan)
    d['_freq'] = d[list(cols)].notna().sum(axis=1)
    d['_avg'] = d[list(cols)].mean(axis=1)
    d = d.sort_values(['Protein.Group', 'Modified.Sequence', '_freq', '_avg'],
                      ascending=[True, True, False, False])
    d = d.drop_duplicates(subset=['Protein.Group', 'Modified.Sequence'], keep='first')
    return d.drop(columns=['_freq', '_avg']).reset_index(drop=True)


def to_log2_matrix(values, already_log):
    X = np.asarray(values, dtype=float)
    if already_log:
        return X
    with np.errstate(all="ignore"):
        X = np.where(X > 0, np.log2(X), np.nan)
    return X


@st.cache_data(show_spinner=False)
def detect_outliers(dd, group_files, already_log, k_sd):
    """Sample QC inspired by PlotaPep: correlation of each sample with the per-peptide median of its group.
    Samples with correlation below mean - k * SD (of the group's correlations) are flagged.
    PlotaPep used 1 - k * SD, which flags almost every sample when correlations are tight.
    A group is never reduced below 3 samples."""
    flagged = {}
    for g, files in group_files.items():
        files = list(files)
        if len(files) < 3:
            flagged[g] = []
            continue
        X = to_log2_matrix(dd[files].values, already_log)
        med = np.nanmedian(X, axis=1)
        cors = []
        for j in range(X.shape[1]):
            m = np.isfinite(X[:, j]) & np.isfinite(med)
            cors.append(np.corrcoef(X[m, j], med[m])[0, 1] if m.sum() > 2 else np.nan)
        cors = np.array(cors)
        thr = np.nanmean(cors) - k_sd * np.nanstd(cors, ddof=1)
        out = [f for f, c in zip(files, cors) if np.isfinite(c) and c < thr]
        flagged[g] = out if len(files) - len(out) >= 3 else []
    return flagged


@st.cache_data(show_spinner="Running peptide-level statistics on the full dataset...")
def dataset_stats(dd, files_a, files_b, test, min_n, already_log):
    A = to_log2_matrix(dd[list(files_a)].values, already_log)
    B = to_log2_matrix(dd[list(files_b)].values, already_log)
    diff, p, ci, nA, nB = run_test(A, B, test, min_n)
    res = dd[['Protein.Group', 'Modified.Sequence']].copy()
    res['log2FC'], res['p'], res['ci'], res['nA'], res['nB'] = diff, p, ci, nA, nB
    res['p_adj'] = bh_adjust(p)
    return res


# ---------------------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------------------
if LOGO_PATH.exists():
    st.logo(str(LOGO_PATH), size="large")

with st.sidebar:
    st.header("1. Upload Data")
    raw_file = st.file_uploader("Raw Input CSV", type=["csv"])
    meta_file = st.file_uploader("Metadata CSV", type=["csv"])
    fasta_file = st.file_uploader("FASTA File (Optional)", type=["fasta", "fa", "txt"])
    EXAMPLE_DIR = APP_DIR / "example_data"
    DEMO_FILES = {
        "raw": ("PepMosaic_demo_report.pr_matrix.csv", "text/csv"),
        "meta": ("PepMosaic_demo_metadata.csv", "text/csv"),
        "fasta": ("PepMosaic_demo.fasta", "text/plain"),
        "tsv": ("PepMosaic_demo_report.pr_matrix.tsv", "text/tab-separated-values"),
        "readme": ("README_demo.md", "text/markdown"),
    }
    DEMO_OK = all((EXAMPLE_DIR / DEMO_FILES[k][0]).exists() for k in ("raw", "meta", "fasta"))
    USING_UPLOADS = bool(raw_file and meta_file)
    if DEMO_OK and not USING_UPLOADS:
        if st.checkbox("Use demo data (simulated DIA-NN)", key="use_demo",
                       help="4 simulated proteins, 3 groups x 6 samples. "
                            "See the 'Demo Data & Guide' tab for details and downloads."):
            raw_file = io.BytesIO((EXAMPLE_DIR / DEMO_FILES["raw"][0]).read_bytes())
            meta_file = io.BytesIO((EXAMPLE_DIR / DEMO_FILES["meta"][0]).read_bytes())
            fasta_file = io.BytesIO((EXAMPLE_DIR / DEMO_FILES["fasta"][0]).read_bytes())
            st.caption("✅ Demo data loaded.")
    elif DEMO_OK and USING_UPLOADS:
        st.caption("Your uploaded files are in use (demo data is off).")

    st.divider()
    st.header("2. Appearance")
    theme_choice = st.radio("Plot theme", ["Light", "Dark", "Auto (follow app theme)"], index=0,
                            help="Light (default) gives white backgrounds with black text. "
                                 "Auto follows the app theme chosen in the menu > Settings.")
    base_font = st.slider("Global font size", 8, 32, 14,
                          help="Scales every plot: axis ticks, axis titles, legends, colour bars, "
                               "titles, hover labels and domain labels.")
    font_family = st.selectbox("Font family", ["Arial", "Helvetica", "Open Sans",
                                               "Times New Roman", "Courier New"])

    st.divider()
    st.header("3. Figure Export")
    exp_scale = st.slider("Image resolution (scale)", 1, 6, 3,
                          help="PNG pixel multiplier. 3 = roughly 300 dpi at journal column width.")
    exp_white = st.checkbox("Export with light background (publication style)", value=False,
                            help="Exports white background and black text even when dark mode is on.")
    exp_w = st.number_input("Export width (px)", 400, 4000, 1400, 50)
    exp_h_default = st.number_input("Export height (px, when the plot has none)", 300, 3000, 650, 50)


def resolve_mode(choice):
    if choice == "Light":
        return "light"
    if choice == "Dark":
        return "dark"
    try:
        t = st.context.theme.type
        if t in ("light", "dark"):
            return t
    except Exception:
        pass
    return "light"


MODE = resolve_mode(theme_choice)
T = THEMES[MODE]
FIGS = {}  # every figure rendered in this run, for the "Export all" ZIP


# ---------------------------------------------------------------------------
# PLOT STYLING AND EXPORT
# ---------------------------------------------------------------------------
def style_fig(fig, mode=None):
    """Apply theme colours and the global font size to every element of a figure."""
    th = THEMES[mode or MODE]
    b = int(base_font)
    fg = th["fg"]
    fig.update_layout(
        template=th["template"],
        paper_bgcolor=th["paper"],
        plot_bgcolor=th["bg"],
        font=dict(family=font_family, size=b, color=fg),
        title=dict(font=dict(size=b + 6, color=fg)),
        legend=dict(font=dict(size=b, color=fg), title=dict(font=dict(size=b + 1, color=fg)),
                    bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(font=dict(size=max(b - 1, 8), family=font_family)),
    )
    axis_style = dict(tickfont=dict(size=b, color=fg), title_font=dict(size=b + 2, color=fg),
                      linecolor=fg, tickcolor=fg, gridcolor=th["grid"], zerolinecolor=fg)
    fig.update_xaxes(**axis_style)
    fig.update_yaxes(**axis_style)
    for name in fig.layout:
        if name.startswith("xaxis"):
            ax = fig.layout[name]
            if ax.rangeslider is not None and ax.rangeslider.visible:
                ax.rangeslider.bgcolor = th["sub"]
                ax.rangeslider.bordercolor = th["grid"]
    for tr in fig.data:
        meta = getattr(tr, "meta", None)
        if meta == "tl":  # outlines that should follow the text colour
            if hasattr(tr, "marker") and tr.marker is not None and tr.marker.line is not None:
                tr.marker.line.color = fg
            if tr.type == "scatter" and tr.error_y is not None:
                tr.error_y.color = fg
        if meta == "dom":
            tr.textfont = dict(size=b, family=font_family, color=text_on(tr.marker.color))
        if hasattr(tr, "marker") and tr.marker is not None:
            try:
                if tr.marker.showscale:
                    tr.marker.colorbar.tickfont = dict(size=b, color=fg)
                    tr.marker.colorbar.title.font = dict(size=b + 1, color=fg)
            except Exception:
                pass
    for shp in fig.layout.shapes or []:
        if shp.name == "tl":
            shp.line.color = fg
    for ann in fig.layout.annotations or []:
        ann.font = dict(size=b, color=fg, family=font_family)
    return fig


def fig_hash(fig):
    return hashlib.md5(fig.to_json().encode()).hexdigest()


def export_fig_bytes(fig, fmt):
    f = go.Figure(fig)
    if exp_white:
        style_fig(f, "light")
    for name in f.layout:
        if name.startswith("xaxis") and fmt != "html":
            f.layout[name].rangeslider.visible = False
    width = int(f.layout.width or exp_w)
    height = int(f.layout.height or exp_h_default)
    if fmt == "html":
        return f.to_html(include_plotlyjs="cdn", full_html=True,
                         config={"displaylogo": False, "scrollZoom": True}).encode("utf-8")
    scale = exp_scale if fmt == "png" else 1
    return f.to_image(format=fmt, width=width, height=height, scale=scale)


def show_fig(fig, key, fname, fit=True, width=None):
    """Render a themed figure with a per-figure download menu."""
    style_fig(fig)
    FIGS[fname] = fig
    cfg = {"scrollZoom": True, "displaylogo": False,
           "toImageButtonOptions": {"format": "png", "filename": fname, "scale": exp_scale}}
    st.plotly_chart(fig, theme=None, width="stretch" if fit or not width else int(width),
                    config=cfg, key=key)
    with st.popover("Download figure", icon=":material/download:"):
        fmt = st.selectbox("Format", ["PNG", "SVG", "PDF", "HTML"], key=f"{key}_fmt")
        state_key = f"{key}_dl"
        if st.button("Prepare file", key=f"{key}_prep", type="primary"):
            with st.spinner("Rendering..."):
                try:
                    st.session_state[state_key] = (fmt, fig_hash(fig),
                                                   export_fig_bytes(fig, fmt.lower()))
                except Exception as e:
                    st.error(f"Export failed: {e}")
        saved = st.session_state.get(state_key)
        if saved and saved[0] == fmt and saved[1] == fig_hash(fig):
            st.download_button(f"Save {fmt}", data=saved[2], file_name=f"{fname}.{fmt.lower()}",
                               mime=MIME[fmt.lower()], key=f"{key}_save", icon=":material/save:")


def new_fig(with_domains):
    if with_domains:
        return make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.82, 0.18],
                             vertical_spacing=0.06), dict(row=1, col=1)
    return go.Figure(), {}


def add_domain_track(fig, domains, row=2):
    for dom in domains:
        width = dom['end'] - dom['start'] + 1
        fig.add_trace(go.Bar(
            x=[width], y=["Domains"], base=[dom['start'] - 0.5], orientation='h',
            name=dom['name'], text=f"<b>{dom['name']}</b>", textposition='inside',
            insidetextanchor='middle', meta="dom",
            marker=dict(color=dom['color'], line=dict(color='black', width=1.2)),
            hoverinfo="text",
            hovertext=f"<b>{dom['name']}</b><br>Start: {dom['start']}<br>End: {dom['end']}<br>Length: {width} AA",
            showlegend=False), row=row, col=1)


def finish_axes(fig, with_domains, y_title, x_range=None, y_range=None, zeroline=False,
                y_tickvals=None, y_ticktext=None):
    common_x = dict(showline=True, mirror=True, ticks="outside")
    yk = dict(title=y_title, fixedrange=True, showline=True, mirror=True, ticks="outside",
              zeroline=zeroline, zerolinewidth=2)
    if y_range is not None:
        yk['range'] = list(y_range)
    if y_tickvals is not None:
        yk.update(tickvals=y_tickvals, ticktext=y_ticktext)
    xr = dict(range=list(x_range)) if x_range is not None else {}
    if with_domains:
        fig.update_xaxes(**common_x, **xr, row=1, col=1)
        fig.update_xaxes(title="Amino Acid Position", rangeslider=dict(visible=True, thickness=0.06),
                         **common_x, **xr, row=2, col=1)
        fig.update_yaxes(**yk, row=1, col=1)
        fig.update_yaxes(visible=False, showgrid=False, zeroline=False, fixedrange=True, row=2, col=1)
    else:
        fig.update_xaxes(title="Amino Acid Position", rangeslider=dict(visible=True, thickness=0.06),
                         **common_x, **xr)
        fig.update_yaxes(**yk)


def base_layout(title, height, fit, width, legend_title="Groups", barmode="overlay"):
    kw = dict(title=title, barmode=barmode, boxmode="overlay", hovermode="closest",
              margin=dict(b=50, t=90, l=70, r=40), height=height,
              legend=dict(title=legend_title, orientation="h", yanchor="bottom", y=1.02,
                          xanchor="right", x=1))
    if not fit and width:
        kw['width'] = int(width)
    return kw


def dims_controls(prefix, default_h=520):
    d1, d2, d3 = st.columns(3)
    with d1:
        fit = st.checkbox("Fit plot to column width", value=True, key=f"{prefix}_fit")
    with d2:
        w = st.slider("Custom width (px)", 300, 2000, 1000, disabled=fit, key=f"{prefix}_w")
    with d3:
        h = st.slider("Height (px)", 300, 1400, default_h, key=f"{prefix}_h")
    return fit, w, h


# ---------------------------------------------------------------------------
# DEMO DATA & GUIDE TAB
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def build_demo_zip():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for fname, _ in DEMO_FILES.values():
            path = EXAMPLE_DIR / fname
            if path.exists():
                zf.write(path, arcname=f"PepMosaic_demo/{fname}")
    return buf.getvalue()


def _load_demo():
    st.session_state["use_demo"] = True


def render_demo_guide():
    st.subheader("Try PepMosaic with the demo dataset")
    st.markdown(
        "The demo is a small **simulated DIA-NN dataset**: four artificial proteins (DEMO01 to DEMO04), "
        "three groups (Control, AD, PD) with six samples each, and 277 precursors. Each protein was "
        "built with a known pattern, so you can see what every PepMosaic plot is meant to show. "
        "The files follow the DIA-NN `report.pr_matrix` layout, so they also show you how to "
        "prepare your own data.")
    if not DEMO_OK:
        st.warning("Demo files are not available in this installation.")
        return

    b1, b2 = st.columns([1, 2], vertical_alignment="center")
    b1.button("▶ Load demo data", type="primary", on_click=_load_demo, disabled=USING_UPLOADS,
              width="stretch")
    if USING_UPLOADS:
        b2.info("Your own files are loaded. Remove them in the sidebar to use the demo.")
    elif st.session_state.get("use_demo"):
        b2.success("Demo data is loaded. Open the **🔬 Analysis** tab and pick a protein.")
    else:
        b2.caption("Loads the three demo files below into the app (same as the sidebar checkbox).")

    st.markdown("#### 1. Download the demo files")
    d = st.columns(4)
    labels = {"raw": "Raw input (CSV)", "meta": "Metadata (CSV)", "fasta": "FASTA", "tsv": "Raw input (DIA-NN TSV)"}
    for col, key in zip(d, ["raw", "meta", "fasta", "tsv"]):
        fname, mime = DEMO_FILES[key]
        col.download_button(f"⬇ {labels[key]}", (EXAMPLE_DIR / fname).read_bytes(), file_name=fname,
                            mime=mime, width="stretch", key=f"demo_dl_{key}")
    st.download_button("⬇ All demo files + guide (ZIP)", build_demo_zip(), file_name="PepMosaic_demo.zip",
                       mime="application/zip", key="demo_dl_zip", type="secondary")

    st.markdown("#### 2. What each demo protein shows")
    st.markdown("""
| Protein | Length | Built-in pattern | Where to look |
|---|---|---|---|
| **DEMO01** | 520 AA | AD up about 3x in residues 150 to 260; AD down at the C-terminus (440 onward); phosphopeptides higher in AD; PD mildly up at the N-terminus | Woods Plot (AD vs Control), Fold Change, Mirror |
| **DEMO02** | 300 AA | Whole protein down in PD (about 2.8x), slightly down in AD | Woods Plot (PD vs Control), Skyline (mirror) |
| **DEMO03** | 410 AA | N-terminal fragment (before residue 120) lost in AD: lower and often undetected; rest mildly up in AD | Woods Plot, Peptide Map (Frequency), Coverage |
| **DEMO04** | 360 AA | No change (negative control), with oxidized and acetylated forms | Woods Plot shows nothing significant |
""")

    st.markdown("#### 3. Suggested walkthrough")
    st.markdown("""
1. Click **Load demo data** (or tick *Use demo data* in the sidebar), then open **🔬 Analysis**.
2. Select **DEMO01** as the protein of interest.
3. In **Comparisons**, set 2 comparisons: `AD` vs `Control` and `PD` vs `Control`.
4. Optional, in **Protein Domain Information**: 3 domains, 1 to 149 *N-term*, 150 to 260 *Core*, 261 to 520 *C-term*.
5. Open **🌲 Woods Plot**: the Core region is up in AD and the C-terminus is down.
6. Switch to **DEMO03** and check **🗺️ Peptide Map** with *Frequency* on the y-axis: N-terminal peptides are often missing in AD.
7. Try **DEMO04**: nothing should be significant. This is the negative control.
8. Use **💾 Export All** to download every figure and table.
""")

    st.markdown("#### 4. Look inside the files")
    pv1, pv2, pv3 = st.tabs(["Raw input (DIA-NN pr_matrix)", "Metadata", "FASTA"])
    with pv1:
        raw_prev = pd.read_csv(EXAMPLE_DIR / DEMO_FILES["raw"][0])
        st.caption(f"{raw_prev.shape[0]} rows x {raw_prev.shape[1]} columns. One row per precursor; "
                   "blank cells mean not detected. Showing the first 12 rows.")
        st.dataframe(raw_prev.head(12), hide_index=True)
    with pv2:
        st.caption("`File_Name` must match the sample column headers of the raw input exactly, including the path.")
        st.dataframe(pd.read_csv(EXAMPLE_DIR / DEMO_FILES["meta"][0]), hide_index=True)
    with pv3:
        st.caption("UniProt-style headers: PepMosaic matches the accession between the `|` characters to `Protein.Group`.")
        fasta_lines = (EXAMPLE_DIR / DEMO_FILES["fasta"][0]).read_text().splitlines()
        st.code("\n".join(fasta_lines[:14]) + "\n...", language="text")

    st.markdown("#### 5. Preparing your own DIA-NN data")
    st.markdown("""
| File | Required columns | From DIA-NN |
|---|---|---|
| **Raw input CSV** | `Protein.Group`, `Stripped.Sequence`, `Modified.Sequence`, plus one intensity column per run | `report.pr_matrix.tsv`, saved as CSV (other columns are ignored) |
| **Metadata CSV** | `File_Name`, `Group`, `Sample_Name` | Write it yourself: one row per run |
| **FASTA** (recommended) | UniProt format | The same FASTA you searched with |

* **Convert TSV to CSV:** open the `.tsv` in Excel and *Save As* CSV, or in Python run
  `pd.read_csv("report.pr_matrix.tsv", sep="\\t").to_csv("report.pr_matrix.csv", index=False)`.
* **File_Name** must be copied exactly from the run column headers (for example `D:\\DIA\\Run_01.d`).
* **Modified.Sequence** stays in DIA-NN UniMod notation, e.g. `PEPS(UniMod:21)TIDE`, `(UniMod:1)MPEPTIDE`.
* Blank cells and zeros are treated as *not detected* (with "Consider 0 as blank" ticked).
""")
    st.caption("All demo data are simulated and do not represent real proteins or samples.")


# ---------------------------------------------------------------------------
# HEADER
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <style>
      .pm-title {{ font-size: 3rem; font-weight: 800; letter-spacing: -1px; margin-bottom: 0; line-height: 1.1;
                   background: linear-gradient(90deg, #E6455A, #7B4FD6, #1FA7C9, #F2A33A);
                   -webkit-background-clip: text; background-clip: text; color: transparent; }}
      .pm-tag {{ font-size: 1.15rem; opacity: 0.85; margin-top: 4px; }}
    </style>
    """, unsafe_allow_html=True)

h1, h2 = st.columns([1, 7], vertical_alignment="center")
with h1:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=120)
with h2:
    st.markdown('<div class="pm-title">PepMosaic</div>', unsafe_allow_html=True)
    st.markdown('<div class="pm-tag">Every peptide in its place: peptide-resolved mapping, '
                'statistics and visualization for quantitative proteomics</div>', unsafe_allow_html=True)

st.markdown(
    "PepMosaic reads a peptide or precursor intensity matrix (for example a DIA-NN report), "
    "a sample metadata table and an optional FASTA file. For any protein you choose, it places each "
    "detected peptidoform on the amino acid sequence and summarizes it per group. "
    "You get sequence coverage, peptide intensity and detection-frequency maps, mirror comparisons, "
    "fold-change maps, a statistical **Woods plot** (peptide fold change with t-test or Mann-Whitney "
    "p-values, BH-adjusted), a residue-level skyline, single-peptide profiles and protein domain tracks. "
    "Every figure follows the light or dark theme, uses one global font size and can be downloaded "
    "as PNG, SVG, PDF or interactive HTML."
)

main_tab, demo_tab = st.tabs(["🔬 Analysis", "📦 Demo Data & Guide"])

with demo_tab:
    render_demo_guide()

with main_tab:
    if not (raw_file and meta_file):
        st.info("👈 Upload your Raw Input and Metadata CSV files in the sidebar to begin, "
                "or open the **📦 Demo Data & Guide** tab to load and download the demo dataset.")

    # -----------------------------------------------------------------------
    # MAIN APP
    # -----------------------------------------------------------------------
    if raw_file and meta_file:
        df_raw = load_csv(raw_file)
        df_meta = load_csv(meta_file)

        req_raw_cols = ['Protein.Group', 'Stripped.Sequence', 'Modified.Sequence']
        req_meta_cols = ['File_Name', 'Group', 'Sample_Name']
        if not all(c in df_raw.columns for c in req_raw_cols) or not all(c in df_meta.columns for c in req_meta_cols):
            st.error("Missing required headers in uploaded files. Please check the format.")
            st.stop()

        df_meta['File_Name'] = df_meta['File_Name'].astype(str)
        meta_files = df_meta['File_Name'].tolist()
        missing_in_raw = [f for f in meta_files if f not in df_raw.columns]
        if missing_in_raw:
            st.error(f"Mismatch! {len(missing_in_raw)} files from metadata not found in raw input columns: "
                     f"{missing_in_raw[:5]}{' ...' if len(missing_in_raw) > 5 else ''}")
            st.stop()

        fasta_dict = {}
        if fasta_file:
            fasta_dict = load_fasta(fasta_file)
            st.sidebar.success(f"FASTA loaded: {len(fasta_dict)} sequences")

        groups = list(pd.unique(df_meta['Group']))
        group_files = {g: df_meta.loc[df_meta['Group'] == g, 'File_Name'].tolist() for g in groups}
        group_samples = {g: df_meta.loc[df_meta['Group'] == g, 'Sample_Name'].astype(str).tolist() for g in groups}

        with st.sidebar:
            st.divider()
            st.header("4. Group Colors")
            st.caption("Applied to every plot.")
            group_colors = {}
            for idx, g in enumerate(groups):
                group_colors[g] = st.color_picker(f"{g}", DEFAULT_HEXES[idx % len(DEFAULT_HEXES)],
                                                  key=f"global_col_{g}")

        # --- Global summary --------------------------------------------------
        with st.expander("📊 Global Dataset Summary", expanded=False):
            mod_mask = df_raw['Modified.Sequence'].astype(str).str.contains(r'\(UniMod:\d+\)', na=False)
            unimod_types = sorted(set(re.findall(r'\(UniMod:\d+\)', " ".join(df_raw['Modified.Sequence'].dropna().astype(str)))))
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Proteins", df_raw['Protein.Group'].nunique())
            c2.metric("Total Peptide Fragments", len(df_raw))
            c3.metric("Samples", len(meta_files))
            c4.metric("Groups", len(groups))
            st.write(f"**Modifications:** {int(mod_mask.sum())} modified | {int((~mod_mask).sum())} unmodified")
            st.write(f"**UniMod Types ({len(unimod_types)}):** {', '.join(unimod_types) if unimod_types else 'none'}")
            st.write(f"**Samples per group:** {df_meta['Group'].value_counts().to_dict()}")

        with st.expander("📝 Data Handling Notes", expanded=False):
            st.markdown("""
    * **Zeros:** zeros skew averages. Keep "Consider 0 as blank" checked to treat them as missing values.
    * **Duplicate peptidoforms:** when a modified sequence appears more than once (for example several charge states), the row detected in the most samples is kept, then the one with the highest average intensity. Ties keep the first row in the file.
    * **Fold change (FC maps):** computed from the *raw-scale group means*, whichever comparison metric (average or median) you choose for display. log2 FC is log2 of that ratio.
    * **Woods plot statistics:** run on log2 intensities per peptidoform. log2 FC is mean log2(numerator) minus mean log2(denominator), so positive values always mean higher in the numerator group.
    * **Pre-transformed data:** if you choose "already logtransformed", FC ratios are ratios of log values and are flagged in the table. Prefer the log2 FC view, which then uses the difference of log means.
    """)

        # --- Target selection & settings ------------------------------------
        st.header("Target Selection & Settings")
        colA, colB = st.columns([1, 1])
        with colA:
            all_proteins = sorted(df_raw['Protein.Group'].dropna().astype(str).unique())
            selected_poi = st.selectbox("🔍 Search and Select Protein of Interest (start typing):", all_proteins)
        with colB:
            st.write("**Processing Options**")
            zero_action = st.checkbox("Consider 0 as blank (Recommended)", value=True)
            log_action = st.radio("Log Transformation:", ["log10", "log2", "already logtransformed"], horizontal=True)
            stat_action = st.radio("Comparison metric:", ["average", "median"], horizontal=True)
        already_log = log_action == "already logtransformed"
        stat_col = stat_action.capitalize()

        clean_poi_name = selected_poi.split('-')[0] if selected_poi else ""
        poi_seq = fasta_dict.get(clean_poi_name, "") or fasta_dict.get(selected_poi, "")
        poi_length = len(poi_seq)

        # --- Domains ----------------------------------------------------------
        domains, domain_valid = [], False
        with st.expander("🧱 Protein Domain Information", expanded=False):
            use_domains = st.checkbox("Enable domain track (synced below every sequence plot)")
            if use_domains:
                if poi_length == 0:
                    st.error("⚠️ FASTA sequence not found for this protein, so domains cannot be mapped.")
                else:
                    st.markdown("Domain sources: [UniProt](https://www.uniprot.org/) · "
                                "[SMART](https://smart.embl.de/) · [InterPro](https://www.ebi.ac.uk/interpro/)")
                    num_domains = st.number_input("Number of domains:", 1, 20, 2, 1)
                    hc = st.columns([3, 2, 2, 1])
                    for lab, col in zip(["Domain Name", "Start", "End", "Color"], hc):
                        col.write(f"**{lab}**")
                    n_dom = int(num_domains)
                    for i in range(n_dom):
                        dc1, dc2, dc3, dc4 = st.columns([3, 2, 2, 1])
                        default_start = 1 if i == 0 else min(i * 50 + 1, poi_length)
                        default_end = poi_length if i == n_dom - 1 else min((i + 1) * 50, poi_length)
                        d_name = dc1.text_input(f"Name {i}", f"Domain {i + 1}", key=f"d_name_{i}",
                                                label_visibility="collapsed")
                        d_start = dc2.number_input(f"Start {i}", 1, poi_length, default_start, key=f"d_start_{i}",
                                                   label_visibility="collapsed")
                        d_end = dc3.number_input(f"End {i}", 1, poi_length, default_end, key=f"d_end_{i}",
                                                 label_visibility="collapsed")
                        d_color = dc4.color_picker(f"Color {i}", DOMAIN_GREYS[i % 2],
                                                   key=f"d_col_{i}", label_visibility="collapsed")
                        domains.append({'name': d_name, 'start': int(d_start), 'end': int(d_end), 'color': d_color})

                    domains = sorted(domains, key=lambda x: x['start'])
                    error_msg = None
                    for d in domains:
                        if d['end'] < d['start']:
                            error_msg = f"'{d['name']}' ends before it starts."
                            break
                    if not error_msg:
                        for i in range(1, len(domains)):
                            if domains[i - 1]['end'] >= domains[i]['start']:
                                error_msg = f"Overlap between '{domains[i - 1]['name']}' and '{domains[i]['name']}'."
                                break
                    if error_msg:
                        st.error(f"⚠️ **Validation failed:** {error_msg}")
                    else:
                        domain_valid = True
                        gaps = sum(1 for i in range(1, len(domains)) if domains[i]['start'] > domains[i - 1]['end'] + 1)
                        st.success("✅ Domain map is valid and synced to the sequence plots below."
                                   + (f" ({gaps} unannotated gap(s) left blank.)" if gaps else ""))
                        fig_dom = go.Figure()
                        for dom in domains:
                            width = dom['end'] - dom['start'] + 1
                            fig_dom.add_trace(go.Bar(
                                x=[width], y=["Domains"], base=[dom['start'] - 0.5], orientation='h',
                                name=dom['name'], text=f"<b>{dom['name']}</b>", textposition='inside',
                                insidetextanchor='middle', meta="dom",
                                marker=dict(color=dom['color'], line=dict(color='black', width=1.2)),
                                hoverinfo="text",
                                hovertext=f"<b>{dom['name']}</b><br>Start: {dom['start']}<br>End: {dom['end']}<br>Length: {width} AA"))
                        fig_dom.update_layout(barmode='overlay', height=190, showlegend=False,
                                              margin=dict(b=50, t=20, l=40, r=40))
                        fig_dom.update_xaxes(title="Amino Acid Position", range=[0, poi_length + 10],
                                             showline=True, mirror=True, ticks="outside")
                        fig_dom.update_yaxes(visible=False)
                        show_fig(fig_dom, "domain_map_preview", f"{clean_poi_name}_domain_map")

        plot_domains = bool(use_domains and domain_valid and domains)

        # --- Fold change configuration -----------------------------------------
        with st.expander("⚖️ Comparisons (Fold Change and Woods plot)", expanded=True):
            if already_log:
                st.warning("⚠️ Data are already log-transformed. FC ratios become ratios of log values; "
                           "use the log2 FC views, which use differences of log means instead.")
            num_fcs = st.number_input("Number of pairwise comparisons:", 0, 50, 1 if len(groups) > 1 else 0, 1)
            fc_configs = []
            for i in range(int(num_fcs)):
                fc_c1, fc_c2 = st.columns(2)
                num_g = fc_c1.selectbox(f"Numerator (case) for comparison {i + 1}", groups, key=f"num_{i}")
                den_g = fc_c2.selectbox(f"Denominator (reference) for comparison {i + 1}", groups,
                                        index=1 if len(groups) > 1 else 0, key=f"den_{i}")
                if num_g == den_g:
                    st.caption(f"Comparison {i + 1} uses the same group twice and will be skipped.")
                elif (num_g, den_g) not in fc_configs:
                    fc_configs.append((num_g, den_g))

        def fc_label(n, d):
            return f"Fold_Change({n}/{d})"

        def log2fc_label(n, d):
            return f"log2FC({n}/{d})"

        # -----------------------------------------------------------------------
        # PROCESSING (per protein of interest)
        # -----------------------------------------------------------------------
        df_poi = df_raw[df_raw['Protein.Group'].astype(str) == selected_poi].copy()
        poi_total_seqs_pre = len(df_poi)
        poi_mod_mask_pre = df_poi['Modified.Sequence'].astype(str).str.contains(r'\(UniMod:\d+\)', na=False)
        poi_unimod_types = sorted(set(re.findall(r'\(UniMod:\d+\)', " ".join(df_poi['Modified.Sequence'].dropna().astype(str)))))

        intensity_cols = meta_files
        df_poi[intensity_cols] = df_poi[intensity_cols].apply(pd.to_numeric, errors='coerce')
        if zero_action:
            df_poi[intensity_cols] = df_poi[intensity_cols].replace(0, np.nan)
        df_poi['Temp_Freq'] = df_poi[intensity_cols].notna().sum(axis=1)
        df_poi['Temp_Avg'] = df_poi[intensity_cols].mean(axis=1)
        df_poi = df_poi.sort_values(['Modified.Sequence', 'Temp_Freq', 'Temp_Avg'], ascending=[True, False, False])
        df_poi = df_poi.drop_duplicates(subset=['Modified.Sequence'], keep='first')
        df_poi_raw = df_poi.copy()

        if log_action == 'log10':
            df_poi[intensity_cols] = np.log10(df_poi[intensity_cols].where(df_poi[intensity_cols] > 0))
        elif log_action == 'log2':
            df_poi[intensity_cols] = np.log2(df_poi[intensity_cols].where(df_poi[intensity_cols] > 0))
        is_log = True

        output_rows, covered_aas = [], set()
        for idx, row in df_poi.iterrows():
            mod_seq = str(row['Modified.Sequence'])
            clean_seq = extract_clean_sequence(mod_seq)
            pep_len = len(clean_seq)
            pos_start = poi_seq.find(clean_seq) + 1 if poi_seq else -1
            position = f"{pos_start}-{pos_start + pep_len - 1}" if pos_start > 0 else "Unknown"
            if pos_start > 0:
                covered_aas.update(range(pos_start - 1, pos_start - 1 + pep_len))

            row_raw = df_poi_raw.loc[idx]
            group_stats = {}
            for g in groups:
                g_data = pd.to_numeric(row[group_files[g]], errors='coerce').dropna()
                g_raw = pd.to_numeric(row_raw[group_files[g]], errors='coerce').dropna()
                group_stats[g] = {'freq': len(g_data),
                                  'val': g_data.median() if stat_action == 'median' else g_data.mean(),
                                  'raw_mean': g_raw.mean(), 'raw_sum': g_raw.sum()}

            out_row = {'Protein.Group': row['Protein.Group'], 'Stripped.Sequence': row['Stripped.Sequence'],
                       'Modified.Sequence': mod_seq, 'Position': position, 'Start_Pos': pos_start,
                       'Peptide_Length': pep_len,
                       'Number_of_UniMods': len(re.findall(r'\(UniMod:\d+\)', mod_seq)),
                       'Missed_Cleavage': "Yes" if has_missed_cleavage(row['Stripped.Sequence']) else "No"}
            for g in groups:
                out_row[f'{g}_Frequency'] = group_stats[g]['freq']
                out_row[f'{g}_{stat_col}'] = group_stats[g]['val']
                out_row[f'{g}_Raw_Mean'] = group_stats[g]['raw_mean']
                out_row[f'{g}_Raw_Sum'] = group_stats[g]['raw_sum']
            for (num_g, den_g) in fc_configs:
                nv, dv = group_stats[num_g]['raw_mean'], group_stats[den_g]['raw_mean']
                fc_val = nv / dv if (pd.notna(nv) and pd.notna(dv) and dv != 0) else np.nan
                out_row[fc_label(num_g, den_g)] = fc_val
                if already_log:
                    out_row[log2fc_label(num_g, den_g)] = (nv - dv) if (pd.notna(nv) and pd.notna(dv)) else np.nan
                else:
                    out_row[log2fc_label(num_g, den_g)] = np.log2(fc_val) if (pd.notna(fc_val) and fc_val > 0) else np.nan
            out_row['FC_Data_Type'] = "Log-Transformed Data" if already_log else "Raw Data"
            out_row['Warning_Log_FC'] = "Yes" if already_log else "No"
            for _, m_row in df_meta.iterrows():
                out_row[str(m_row['Sample_Name'])] = row[m_row['File_Name']]
            output_rows.append(out_row)

        df_out = pd.DataFrame(output_rows)
        if df_out.empty:
            st.warning("No peptides found for this protein.")
            st.stop()
        df_out = df_out.sort_values(['Start_Pos', 'Modified.Sequence']).reset_index(drop=True)
        mapped_df = df_out[df_out['Start_Pos'] > 0]

        st.divider()
        st.header(f"Results: {selected_poi}")
        if not poi_seq:
            st.warning(f"⚠️ {clean_poi_name} not found in the FASTA (or no FASTA uploaded). "
                       "Sequence plots need the protein sequence and are disabled.")

        tabs = st.tabs(["📋 Summary & Table", "🧬 Coverage", "🗺️ Peptide Map", "🪞 Mirror",
                        "📈 Fold Change", "🌲 Woods Plot", "🏙️ Skyline", "🔬 Peptide of Interest",
                        "💾 Export All"])

        # =======================================================================
        # TAB 1: SUMMARY & TABLE
        # =======================================================================
        with tabs[0]:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Fragments Detected", poi_total_seqs_pre)
            c2.metric("Unique Peptidoforms", len(df_out))
            c3.metric("Fragments w/ Modification", int(poi_mod_mask_pre.sum()))
            c4.metric("Unmodified Fragments", int((~poi_mod_mask_pre).sum()))
            if poi_seq:
                st.info(f"**Protein Length:** {poi_length} AA | **Sequence Coverage:** "
                        f"{len(covered_aas) / poi_length * 100:.2f}% | **Mapped peptidoforms:** {len(mapped_df)}")
            if poi_unimod_types:
                st.write(f"**UniMod Types Detected ({len(poi_unimod_types)}):** {', '.join(poi_unimod_types)}")
            st.dataframe(df_out.drop(columns=['Start_Pos']), hide_index=True)
            st.download_button("📥 Download Extracted Data CSV",
                               data=df_out.drop(columns=['Start_Pos']).to_csv(index=False).encode('utf-8'),
                               file_name=f"{clean_poi_name}_Peptides_{'LogT' if is_log else 'Raw'}.csv",
                               mime="text/csv")

        # =======================================================================
        # TAB 2: COVERAGE
        # =======================================================================
        with tabs[1]:
            if not poi_seq:
                st.info("Upload a FASTA containing this protein to see coverage.")
            else:
                cc1, cc2, cc3 = st.columns(3)
                chunk_size = cc1.number_input("Amino acids per line:", 10, 200, 60, 10)
                mapped_color = cc2.color_picker("Mapped residue color", T["mapped"], key=f"cov_map_{MODE}")
                unmapped_color = cc3.color_picker("Unmapped residue color", T["unmapped"], key=f"cov_unmap_{MODE}")
                fs = base_font
                seq_html = (f"<div style='font-family: Courier New, monospace; font-size:{fs}px; "
                            f"background-color:{T['sub']}; color:{T['fg']}; padding:15px; border-radius:6px; "
                            f"overflow-x:auto; white-space:pre; line-height:1.7;'>")
                for i in range(0, poi_length, int(chunk_size)):
                    chunk = poi_seq[i:i + int(chunk_size)]
                    line = f"<span style='font-weight:bold;'>{i + 1:>5}</span>  "
                    for j, aa in enumerate(chunk):
                        if (i + j) in covered_aas:
                            line += f"<span style='color:{mapped_color};font-weight:bold;'>{aa}</span>"
                        else:
                            line += f"<span style='color:{unmapped_color};'>{aa}</span>"
                    line += " " * (int(chunk_size) - len(chunk))
                    line += f"  <span style='font-weight:bold;'>{i + len(chunk):<5}</span><br>"
                    seq_html += line
                seq_html += "</div>"
                st.markdown(f"Coverage: **{len(covered_aas) / poi_length * 100:.2f}%**. Mapped residues in "
                            f"<b style='color:{mapped_color}'>this colour</b>, unmapped in "
                            f"<span style='color:{unmapped_color}'>this colour</span>.", unsafe_allow_html=True)
                st.markdown(seq_html, unsafe_allow_html=True)

                # Coverage depth track (number of peptidoforms per residue)
                depth = np.zeros(poi_length)
                for _, r in mapped_df.iterrows():
                    s = int(r['Start_Pos']) - 1
                    depth[s:s + int(r['Peptide_Length'])] += 1
                fig_cov, rc = new_fig(plot_domains)
                fig_cov.add_trace(go.Bar(x=np.arange(1, poi_length + 1), y=depth, width=1,
                                         marker=dict(color=mapped_color, line=dict(width=0)),
                                         name="Peptidoforms covering residue",
                                         customdata=list(poi_seq),
                                         hovertemplate="Residue %{customdata}%{x}<br>Depth: %{y}<extra></extra>",
                                         showlegend=False), **rc)
                if plot_domains:
                    add_domain_track(fig_cov, domains)
                fig_cov.update_layout(**base_layout(f"Coverage depth: {clean_poi_name}", 360 + (120 if plot_domains else 0), True, None))
                finish_axes(fig_cov, plot_domains, "Peptidoforms", x_range=(0, poi_length + 1))
                show_fig(fig_cov, "coverage_depth", f"{clean_poi_name}_coverage_depth")

        # =======================================================================
        # TAB 3: PEPTIDE MAP
        # =======================================================================
        with tabs[2]:
            if not poi_seq:
                st.info("Upload a FASTA containing this protein to see the peptide map.")
            else:
                f_col1, f_col2 = st.columns(2)
                mod_filter = f_col1.radio("Modification status:", ["All Peptides", "Only Modified Peptides",
                                                                   "Only Unmodified Peptides"], key="pm_mod")
                mc_filter = f_col2.radio("Missed cleavages (trypsin):", ["All Peptides", "No Missed Cleavage",
                                                                         "With Missed Cleavage"], key="pm_mc")
                filtered_df = mapped_df.copy()
                if mod_filter == "Only Modified Peptides":
                    filtered_df = filtered_df[filtered_df['Number_of_UniMods'] > 0]
                elif mod_filter == "Only Unmodified Peptides":
                    filtered_df = filtered_df[filtered_df['Number_of_UniMods'] == 0]
                if mc_filter == "No Missed Cleavage":
                    filtered_df = filtered_df[filtered_df['Missed_Cleavage'] == "No"]
                elif mc_filter == "With Missed Cleavage":
                    filtered_df = filtered_df[filtered_df['Missed_Cleavage'] == "Yes"]
                st.markdown(f"#### Currently displaying {filtered_df['Modified.Sequence'].nunique()} unique peptidoforms")

                col1, col2, col3, col4, col5 = st.columns(5)
                selected_groups = col1.multiselect("Groups to plot:", groups, default=groups, key="pm_groups")
                plot_type = col2.radio("Plot type:", ["Bar Plot", "Box Plot"], key="pm_type")
                if plot_type == "Bar Plot":
                    y_axis_metric = col3.radio("Y-axis metric:", ["Intensity", "Frequency"], key="pm_y")
                    color_metric = col4.radio("Fill colour metric:", ["None (Solid Color)", "Frequency", "Intensity"], key="pm_c")
                else:
                    y_axis_metric, color_metric = "Intensity", "None (Solid Color)"
                    col3.info("Y-axis fixed to intensity for boxes.")
                theme_color = col5.selectbox("Colour scale", ["Blues", "Viridis", "Reds", "Plasma", "Cividis"], key="pm_cs")
                lo1, lo2 = st.columns(2)
                fill_opacity = lo1.slider("Fill opacity", 0.0, 1.0, 0.6, 0.05, key="pm_op")
                pm_layout = lo2.radio("Group layout:", ["Side-by-side (split each peptide span)", "Overlay"],
                                      key="pm_layout", horizontal=True,
                                      help="Side-by-side keeps every group visible; overlay draws all groups "
                                           "across the full peptide span.")
                side = pm_layout.startswith("Side")

                if y_axis_metric == "Intensity":
                    ycols = [f'{g}_{stat_col}' for g in groups]
                    max_y_val = filtered_df[ycols].replace([np.inf, -np.inf], np.nan).max().max() if len(filtered_df) else np.nan
                    if plot_type == "Box Plot" and len(filtered_df):
                        svals = filtered_df[[s for g in groups for s in group_samples[g]]].apply(pd.to_numeric, errors='coerce')
                        max_y_val = np.nanmax([max_y_val, svals.max().max()])
                else:
                    max_y_val = filtered_df[[f'{g}_Frequency' for g in groups]].max().max() if len(filtered_df) else np.nan
                if pd.isna(max_y_val) or max_y_val <= 0:
                    max_y_val = 10.0
                sl1, sl2 = st.columns(2)
                x_range = sl1.slider("X-axis (sequence position)", 0, poi_length + 10, (0, poi_length + 10), key="pm_xr")
                y_range = sl2.slider(f"Y-axis ({y_axis_metric})", 0.0, float(max_y_val * 1.5),
                                     (0.0, float(max_y_val * 1.15)), key="pm_yr")
                fit, w, h = dims_controls("pm")

                if not selected_groups:
                    st.info("Select at least one group.")
                else:
                    fig, rc1 = new_fig(plot_domains)
                    n_sel = len(selected_groups)
                    for idx, g in enumerate(selected_groups):
                        if plot_type == "Bar Plot":
                            xs, ws, ys, cs, hv = [], [], [], [], []
                            for _, row in filtered_df.iterrows():
                                gi, gf = row[f'{g}_{stat_col}'], row[f'{g}_Frequency']
                                if pd.isna(gi):
                                    continue
                                L = row['Peptide_Length']
                                if side and n_sel > 1:
                                    sub_w = L / n_sel
                                    xs.append(row['Start_Pos'] - 0.5 + sub_w * (idx + 0.5))
                                    ws.append(sub_w)
                                else:
                                    xs.append(row['Start_Pos'] + L / 2.0 - 0.5)
                                    ws.append(L)
                                ys.append(gi if y_axis_metric == "Intensity" else gf)
                                cs.append(gf if color_metric == "Frequency" else gi)
                                hv.append(f"<b>{row['Modified.Sequence']}</b><br>Group: {g}<br>Position: {row['Position']}"
                                          f"<br>{stat_col} ({log_action}): {gi:.3f}<br>Frequency: {gf}/{len(group_files[g])} samples"
                                          f"<br>Missed cleavage: {row['Missed_Cleavage']}")
                            if not xs:
                                continue
                            if color_metric == "None (Solid Color)":
                                fig.add_trace(go.Bar(x=xs, y=ys, width=ws, hovertext=hv, hoverinfo="text", name=g,
                                                     marker=dict(color=hex_to_rgba(group_colors[g], fill_opacity),
                                                                 line=dict(color=group_colors[g], width=1.6))), **rc1)
                            else:
                                fig.add_trace(go.Bar(x=xs, y=ys, width=ws, hovertext=hv, hoverinfo="text",
                                                     marker=dict(color=cs, colorscale=theme_color, showscale=(idx == 0),
                                                                 colorbar=dict(title=color_metric, len=0.75) if idx == 0 else None,
                                                                 line=dict(width=0)),
                                                     opacity=fill_opacity, name=f"{g} fill", showlegend=False), **rc1)
                                fig.add_trace(go.Bar(x=xs, y=ys, width=ws, hoverinfo="skip", name=g,
                                                     marker=dict(color='rgba(0,0,0,0)',
                                                                 line=dict(color=group_colors[g], width=2))), **rc1)
                        else:
                            show_leg = True
                            for _, row in filtered_df.iterrows():
                                vals = pd.to_numeric(row[group_samples[g]], errors='coerce').dropna()
                                if len(vals) == 0:
                                    continue
                                L = row['Peptide_Length']
                                bw = L / n_sel if (side and n_sel > 1) else L
                                cx = (row['Start_Pos'] - 0.5 + bw * (idx + 0.5)) if (side and n_sel > 1) else (row['Start_Pos'] + L / 2.0 - 0.5)
                                hover = (f"<b>{row['Modified.Sequence']}</b><br>Group: {g}<br>Position: {row['Position']}"
                                         f"<br>Missed cleavage: {row['Missed_Cleavage']}")
                                fig.add_trace(go.Box(x=[cx] * len(vals), y=vals.tolist(), name=g,
                                                     text=[hover] * len(vals), hoverinfo="y+text",
                                                     fillcolor=hex_to_rgba(group_colors[g], fill_opacity),
                                                     line=dict(color=group_colors[g], width=1.5),
                                                     marker=dict(color=group_colors[g], size=4),
                                                     width=bw, legendgroup=g,
                                                     showlegend=show_leg), **rc1)
                                show_leg = False
                    if plot_domains:
                        add_domain_track(fig, domains)
                    fig.update_layout(**base_layout(f"Peptide map: {clean_poi_name}", h + (130 if plot_domains else 0), fit, w))
                    y_title = (f"{stat_col} intensity ({log_action})" if y_axis_metric == "Intensity"
                               else "Detection frequency (samples)")
                    finish_axes(fig, plot_domains, y_title, x_range=x_range, y_range=y_range)
                    st.caption("💡 Scroll to zoom along the sequence; the domain track stays in sync.")
                    show_fig(fig, "interactive_peptide_map", f"{clean_poi_name}_peptide_map", fit, w)

        # =======================================================================
        # TAB 4: MIRROR
        # =======================================================================
        with tabs[3]:
            if not poi_seq:
                st.info("Upload a FASTA containing this protein to see the mirror plot.")
            else:
                m1, m2 = st.columns(2)
                mirror_groups = m1.multiselect("Select exactly 2 groups (top, bottom):", groups,
                                               default=groups[:2], max_selections=2, key="mir_groups")
                mir_metric = m2.radio("Metric:", ["Intensity", "Frequency"], horizontal=True, key="mir_metric")
                mir_op = st.slider("Fill opacity", 0.0, 1.0, 0.65, 0.05, key="mir_op")
                fit, w, h = dims_controls("mir")
                if len(mirror_groups) != 2:
                    st.warning("Please select exactly 2 groups to enable the mirror plot.")
                else:
                    fig_m, rc1 = new_fig(plot_domains)
                    max_abs = 0
                    for idx, g in enumerate(mirror_groups):
                        mult = 1 if idx == 0 else -1
                        xs, ws, ys, hv = [], [], [], []
                        for _, row in mapped_df.iterrows():
                            gi, gf = row[f'{g}_{stat_col}'], row[f'{g}_Frequency']
                            if pd.isna(gi):
                                continue
                            val = gi if mir_metric == "Intensity" else gf
                            xs.append(row['Start_Pos'] + row['Peptide_Length'] / 2.0 - 0.5)
                            ws.append(row['Peptide_Length'])
                            ys.append(val * mult)
                            max_abs = max(max_abs, abs(val))
                            hv.append(f"<b>{row['Modified.Sequence']}</b><br>Group: {g}<br>Position: {row['Position']}"
                                      f"<br>{stat_col}: {gi:.3f}<br>Frequency: {gf}/{len(group_files[g])}")
                        if xs:
                            fig_m.add_trace(go.Bar(x=xs, y=ys, width=ws, hovertext=hv, hoverinfo="text",
                                                   name=f"{g} ({'top' if idx == 0 else 'bottom'})",
                                                   marker=dict(color=hex_to_rgba(group_colors[g], mir_op),
                                                               line=dict(color=group_colors[g], width=1.6))), **rc1)
                    if plot_domains:
                        add_domain_track(fig_m, domains)
                    yr, tv, tt = mirror_ticks(max_abs)
                    fig_m.update_layout(**base_layout(f"Mirrored peptide comparison: {clean_poi_name}",
                                                      h + (130 if plot_domains else 0), fit, w))
                    ylab = f"{stat_col} intensity ({log_action})" if mir_metric == "Intensity" else "Detection frequency"
                    finish_axes(fig_m, plot_domains, f"{ylab}<br>▲ {mirror_groups[0]} | ▼ {mirror_groups[1]}",
                                x_range=(0, poi_length + 10), y_range=yr, zeroline=True, y_tickvals=tv, y_ticktext=tt)
                    show_fig(fig_m, "mirror_plot_chart", f"{clean_poi_name}_mirror_plot", fit, w)

        # =======================================================================
        # TAB 5: FOLD CHANGE
        # =======================================================================
        with tabs[4]:
            if not poi_seq:
                st.info("Upload a FASTA containing this protein to see the fold-change map.")
            elif not fc_configs:
                st.info("Add at least one comparison in the **Comparisons** panel above.")
            else:
                fc1, fc2, fc3 = st.columns(3)
                fc_scale = fc1.radio("Scale:", ["log2 Fold Change", "Fold Change (ratio)"], key="fc_scale")
                use_log2 = fc_scale.startswith("log2")
                labels = [(log2fc_label if use_log2 else fc_label)(n, d) for n, d in fc_configs]
                selected_fcs = fc2.multiselect("Comparison(s) to plot:", labels, default=labels[:1], key="fc_sel")
                fc_style = fc3.radio("Style:", ["Overlay", "Mirror (exactly 2, ratio scale)"], key="fc_style",
                                     disabled=use_log2)
                mirror_fc = (not use_log2) and fc_style.startswith("Mirror")
                fc_op = st.slider("Fill opacity", 0.0, 1.0, 0.65, 0.05, key="fc_opacity")
                fc_colors = {}
                if selected_fcs:
                    ccols = st.columns(len(selected_fcs))
                    for i, name in enumerate(selected_fcs):
                        fc_colors[name] = ccols[i].color_picker(name, DEFAULT_HEXES[i % len(DEFAULT_HEXES)], key=f"fc_col_{name}")
                fit, w, h = dims_controls("fc")

                if not selected_fcs:
                    st.info("Select at least one comparison.")
                elif mirror_fc and len(selected_fcs) != 2:
                    st.warning("⚠️ Select exactly 2 comparisons for the mirror style.")
                else:
                    vals = mapped_df[selected_fcs].replace([np.inf, -np.inf], np.nan)
                    vmax = float(np.nanmax(np.abs(vals.values))) if vals.notna().any().any() else 1.0
                    fig_fc, rc1 = new_fig(plot_domains)
                    for i, name in enumerate(selected_fcs):
                        mult = -1 if (mirror_fc and i == 1) else 1
                        xs, ws, ys, hv = [], [], [], []
                        for _, row in mapped_df.iterrows():
                            v = row[name]
                            if pd.isna(v) or not np.isfinite(v):
                                continue
                            xs.append(row['Start_Pos'] + row['Peptide_Length'] / 2.0 - 0.5)
                            ws.append(row['Peptide_Length'])
                            ys.append(v * mult)
                            hv.append(f"<b>{row['Modified.Sequence']}</b><br>Comparison: {name}<br>Position: {row['Position']}"
                                      f"<br>Value: {v:.4f}<br>Missed cleavage: {row['Missed_Cleavage']}")
                        if xs:
                            fig_fc.add_trace(go.Bar(x=xs, y=ys, width=ws, hovertext=hv, hoverinfo="text", name=name,
                                                    marker=dict(color=hex_to_rgba(fc_colors[name], fc_op),
                                                                line=dict(color=fc_colors[name], width=1.6))), **rc1)
                    if use_log2:
                        fig_fc.add_hline(y=0, line=dict(width=1.5), name="tl", **rc1)
                    if plot_domains:
                        add_domain_track(fig_fc, domains)
                    fig_fc.update_layout(**base_layout(f"Fold-change peptide map: {clean_poi_name}",
                                                       h + (130 if plot_domains else 0), fit, w, legend_title="Comparisons"))
                    if mirror_fc:
                        yr, tv, tt = mirror_ticks(vmax)
                        finish_axes(fig_fc, plot_domains, "Fold change (mirrored)", x_range=(0, poi_length + 10),
                                    y_range=yr, zeroline=True, y_tickvals=tv, y_ticktext=tt)
                    elif use_log2:
                        lim = vmax * 1.15 if vmax > 0 else 1
                        finish_axes(fig_fc, plot_domains,
                                    "Δ mean (input log scale)" if already_log else "log2 Fold Change",
                                    x_range=(0, poi_length + 10), y_range=(-lim, lim), zeroline=True)
                    else:
                        finish_axes(fig_fc, plot_domains, "Fold change (ratio)", x_range=(0, poi_length + 10),
                                    y_range=(0, vmax * 1.15), zeroline=True)
                        fig_fc.add_hline(y=1, line=dict(dash="dash", width=1), name="tl", **rc1)
                    show_fig(fig_fc, "fold_change_plot", f"{clean_poi_name}_fold_change_map", fit, w)

        # =======================================================================
        # TAB 6: WOODS PLOT (PlotaPep module)
        # =======================================================================
        with tabs[5]:
            st.markdown(
                "**Woods plot** (adapted from *PlotaPep*): every peptidoform is a horizontal bar spanning its "
                "residues, drawn at its log2 fold change, and coloured by statistical significance. "
                "Statistics run on log2 intensities per peptidoform; positive log2 FC always means higher in "
                "the numerator (case) group.")
            if not poi_seq:
                st.info("Upload a FASTA containing this protein to draw the Woods plot.")
            elif not fc_configs:
                st.info("Add at least one comparison in the **Comparisons** panel above.")
            else:
                cmp_labels = [f"{n} vs {d}" for n, d in fc_configs]
                w1, w2, w3, w4 = st.columns(4)
                woods_cmps = w1.multiselect("Comparison(s):", cmp_labels, default=cmp_labels[:1], key="wd_cmps")
                woods_test = w2.selectbox("Statistical test:", ["Welch t-test", "Student t-test", "Mann-Whitney U"], key="wd_test")
                adj_method = w3.selectbox("Significance based on:", ["BH-adjusted p (FDR)", "Raw p-value"], key="wd_adj")
                scope = w4.selectbox("BH correction scope:", ["This protein", "Whole dataset"], key="wd_scope",
                                     help="Whole dataset corrects across all peptidoforms in the file (as PlotaPep). "
                                          "Mann-Whitney on the whole dataset can take a while.")
                w5, w6, w7, w8 = st.columns(4)
                p_cut = w5.number_input("p cut-off", 0.0001, 0.5, 0.05, 0.005, format="%.4f", key="wd_p")
                fc_cut = w6.number_input("|log2 FC| cut-off", 0.0, 10.0, 0.0, 0.1, key="wd_fc")
                min_n = w7.number_input("Min. valid values per group", 2, 50, 3, 1, key="wd_minn",
                                        help="Peptidoforms quantified in fewer samples are not tested.")
                bar_h = w8.number_input("Bar thickness (log2 units)", 0.02, 1.0, 0.10, 0.02, key="wd_bh")
                w9, w10, w11 = st.columns(3)
                rm_out = w9.checkbox("Remove outlier samples (PlotaPep QC)", value=False, key="wd_out",
                                     help="Drops samples whose correlation with their group's per-peptide median "
                                          "is below mean - k * SD of that group, computed on the whole dataset. "
                                          "A group always keeps at least 3 samples.")
                k_sd = w10.number_input("k (SD multiplier)", 0.5, 5.0, 2.0, 0.5, key="wd_k", disabled=not rm_out)
                show_ci = w11.checkbox("Show 95% CI whiskers (t-tests)", value=False, key="wd_ci",
                                       disabled=woods_test == "Mann-Whitney U")
                color_by_p = st.checkbox("Shade bars by significance (darker = smaller p)", value=False, key="wd_shade")

                single = len(woods_cmps) == 1
                if single:
                    k1, k2, k3 = st.columns(3)
                    col_up = k1.color_picker("Up (significant)", "#D62728", key="wd_cup")
                    col_dn = k2.color_picker("Down (significant)", "#1F77B4", key="wd_cdn")
                    col_ns = k3.color_picker("Not significant", "#9E9E9E", key="wd_cns")
                fit, w, h = dims_controls("wd", 560)

                if not woods_cmps:
                    st.info("Select at least one comparison.")
                else:
                    dd = dedup_dataset(df_raw, tuple(meta_files), zero_action)
                    flagged = detect_outliers(dd, {g: tuple(f) for g, f in group_files.items()},
                                              already_log, float(k_sd)) if rm_out else {g: [] for g in groups}
                    if rm_out:
                        dropped = [f"{g}: {', '.join(v)}" for g, v in flagged.items() if v]
                        st.caption("Outlier samples removed: " + ("; ".join(dropped) if dropped else "none"))

                    key_cols = df_poi_raw[['Modified.Sequence']].copy()
                    pos_map = mapped_df.set_index('Modified.Sequence')[['Start_Pos', 'Peptide_Length', 'Position']]
                    all_res = []
                    for lab in woods_cmps:
                        n_g, d_g = fc_configs[cmp_labels.index(lab)]
                        fa = [f for f in group_files[n_g] if f not in flagged.get(n_g, [])]
                        fb = [f for f in group_files[d_g] if f not in flagged.get(d_g, [])]
                        if scope == "Whole dataset":
                            res_all = dataset_stats(dd, tuple(fa), tuple(fb), woods_test, int(min_n), already_log)
                            res = res_all[res_all['Protein.Group'].astype(str) == selected_poi][
                                ['Modified.Sequence', 'log2FC', 'p', 'p_adj', 'ci', 'nA', 'nB']].copy()
                        else:
                            A = to_log2_matrix(df_poi_raw[fa].values, already_log)
                            B = to_log2_matrix(df_poi_raw[fb].values, already_log)
                            diff, p, ci, nA, nB = run_test(A, B, woods_test, int(min_n))
                            res = key_cols.copy()
                            res['log2FC'], res['p'], res['ci'], res['nA'], res['nB'] = diff, p, ci, nA, nB
                            res['p_adj'] = bh_adjust(p)
                        res['Comparison'] = lab
                        all_res.append(res)
                    wres = pd.concat(all_res, ignore_index=True)
                    wres = wres.merge(pos_map, left_on='Modified.Sequence', right_index=True, how='left')
                    sig_col = 'p_adj' if adj_method.startswith("BH") else 'p'
                    wres['Significant'] = (wres[sig_col] < p_cut) & (wres['log2FC'].abs() >= fc_cut)
                    wres['Direction'] = np.where(~wres['Significant'], "n.s.",
                                                 np.where(wres['log2FC'] > 0, "Up", "Down"))
                    wres.loc[wres['log2FC'].isna(), 'Direction'] = "not tested"
                    plot_res = wres.dropna(subset=['log2FC', 'Start_Pos'])
                    plot_res = plot_res[plot_res['Start_Pos'] > 0]

                    n_tested = int(wres['p'].notna().sum())
                    n_sig = int(wres['Significant'].sum())
                    st.info(f"Tested {n_tested} peptidoform-comparisons | significant: **{n_sig}** "
                            f"({sig_col} < {p_cut}{f', |log2FC| ≥ {fc_cut}' if fc_cut > 0 else ''}) | "
                            f"not tested (too few values): {int(wres['log2FC'].isna().sum())}")

                    if plot_res.empty:
                        st.warning("No peptidoforms passed the minimum-value filter. Lower the minimum or check groups.")
                    else:
                        fig_w, rc1 = new_fig(plot_domains)
                        max_sig = max(2.0, float(np.nanmax(-np.log10(plot_res[sig_col].clip(lower=1e-300)))) if plot_res[sig_col].notna().any() else 2.0)

                        def add_woods_bars(sub, color, name, legendgroup, alpha):
                            if sub.empty:
                                return
                            cx = sub['Start_Pos'] + sub['Peptide_Length'] / 2.0 - 0.5
                            if color_by_p:
                                s = -np.log10(sub[sig_col].clip(lower=1e-300)).fillna(0)
                                fills = [hex_to_rgba(color, round(0.25 + 0.7 * min(v / max_sig, 1), 3)) for v in s]
                            else:
                                fills = hex_to_rgba(color, alpha)
                            hv = [(f"<b>{r['Modified.Sequence']}</b><br>{r['Comparison']}<br>Position: {r['Position']}"
                                   f"<br>log2FC: {r['log2FC']:.3f}" + (f" ± {r['ci']:.3f}" if pd.notna(r['ci']) else "") +
                                   f"<br>p: {r['p']:.2e}<br>BH p: {r['p_adj']:.2e}<br>n: {int(r['nA'])} vs {int(r['nB'])}")
                                  for _, r in sub.iterrows()]
                            fig_w.add_trace(go.Bar(x=cx, y=[2 * bar_h] * len(sub), base=sub['log2FC'] - bar_h,
                                                   width=sub['Peptide_Length'] + 0.0, name=name, legendgroup=legendgroup,
                                                   hovertext=hv, hoverinfo="text", meta="tl",
                                                   marker=dict(color=fills, line=dict(color="black", width=0.8))), **rc1)

                        if single:
                            for d, c, nm in [("n.s.", col_ns, "Not significant"), ("Down", col_dn, "Down (significant)"),
                                             ("Up", col_up, "Up (significant)")]:
                                add_woods_bars(plot_res[plot_res['Direction'] == d], c, nm, d, 0.85)
                        else:
                            cmp_cols = st.columns(len(woods_cmps))
                            for i, lab in enumerate(woods_cmps):
                                c = cmp_cols[i].color_picker(lab, DEFAULT_HEXES[i % len(DEFAULT_HEXES)], key=f"wd_cc_{lab}")
                                sub = plot_res[plot_res['Comparison'] == lab]
                                add_woods_bars(sub[~sub['Significant']], c, f"{lab} (n.s.)", lab, 0.28)
                                add_woods_bars(sub[sub['Significant']], c, f"{lab} (significant)", lab, 0.9)

                        if show_ci and woods_test != "Mann-Whitney U":
                            ci_df = plot_res.dropna(subset=['ci'])
                            fig_w.add_trace(go.Scatter(x=ci_df['Start_Pos'] + ci_df['Peptide_Length'] / 2.0 - 0.5,
                                                       y=ci_df['log2FC'], mode="markers", meta="tl",
                                                       marker=dict(size=1, opacity=0),
                                                       error_y=dict(type="data", array=ci_df['ci'], thickness=1.2, width=3),
                                                       hoverinfo="skip", showlegend=False, name="95% CI"), **rc1)
                        fig_w.add_hline(y=0, line=dict(width=1.5), name="tl", **rc1)
                        if fc_cut > 0:
                            for yv in (fc_cut, -fc_cut):
                                fig_w.add_hline(y=yv, line=dict(width=1, dash="dash"), name="tl", **rc1)
                        for xv in (0.5, poi_length + 0.5):
                            fig_w.add_vline(x=xv, line=dict(width=3), opacity=0.45, name="tl", **rc1)
                        if plot_domains:
                            add_domain_track(fig_w, domains)
                        ext = plot_res['log2FC'].abs() + plot_res['ci'].fillna(0) * (1 if show_ci else 0)
                        lim = max(float(ext.max()) + bar_h * 2, fc_cut * 1.3, 0.5)
                        sub_t = (f"{woods_test}, {'BH' if sig_col == 'p_adj' else 'raw'} p < {p_cut}"
                                 + (f", |log2FC| ≥ {fc_cut}" if fc_cut > 0 else "") + f", min n = {int(min_n)}")
                        fig_w.update_layout(**base_layout(f"Woods plot: {clean_poi_name}<br><sup>{sub_t}</sup>",
                                                          h + (130 if plot_domains else 0), fit, w, legend_title=""))
                        finish_axes(fig_w, plot_domains,
                                    "Δ mean (input log scale)" if already_log else "log2 Fold Change",
                                    x_range=(0, poi_length + 1), y_range=(-lim, lim))
                        show_fig(fig_w, "woods_plot", f"{clean_poi_name}_woods_plot", fit, w)

                        # Volcano for this protein's peptidoforms
                        st.subheader("Peptide volcano plot")
                        vol = wres.dropna(subset=['log2FC', sig_col]).copy()
                        if not vol.empty:
                            vol['mlog'] = -np.log10(vol[sig_col].clip(lower=1e-300))
                            fig_v = go.Figure()
                            if single:
                                cmap = {"Up": col_up, "Down": col_dn, "n.s.": col_ns}
                                groups_v = [("n.s.", "Not significant"), ("Down", "Down (significant)"), ("Up", "Up (significant)")]
                                for d, nm in groups_v:
                                    sub = vol[vol['Direction'] == d]
                                    if not sub.empty:
                                        fig_v.add_trace(go.Scatter(x=sub['log2FC'], y=sub['mlog'], mode="markers", name=nm,
                                                                   marker=dict(color=cmap[d], size=10, opacity=0.85,
                                                                               line=dict(width=0.8, color="black")), meta="tl",
                                                                   text=sub['Modified.Sequence'] + "<br>" + sub['Position'].astype(str),
                                                                   hovertemplate="<b>%{text}</b><br>log2FC %{x:.3f}<br>-log10 p %{y:.2f}<extra></extra>"))
                            else:
                                for i, lab in enumerate(woods_cmps):
                                    sub = vol[vol['Comparison'] == lab]
                                    c = st.session_state.get(f"wd_cc_{lab}", DEFAULT_HEXES[i % len(DEFAULT_HEXES)])
                                    fig_v.add_trace(go.Scatter(x=sub['log2FC'], y=sub['mlog'], mode="markers", name=lab,
                                                               marker=dict(color=[c if s else hex_to_rgba(c, 0.3) for s in sub['Significant']],
                                                                           size=10, line=dict(width=0.8, color="black")), meta="tl",
                                                               text=sub['Modified.Sequence'],
                                                               hovertemplate="<b>%{text}</b><br>log2FC %{x:.3f}<br>-log10 p %{y:.2f}<extra></extra>"))
                            fig_v.add_hline(y=-np.log10(p_cut), line=dict(dash="dash", width=1), name="tl")
                            if fc_cut > 0:
                                for xv in (fc_cut, -fc_cut):
                                    fig_v.add_vline(x=xv, line=dict(dash="dash", width=1), name="tl")
                            vlim = max(float(vol['log2FC'].abs().max()) * 1.1, 0.5)
                            fig_v.update_layout(title=f"Peptidoform volcano: {clean_poi_name}", height=520,
                                                margin=dict(b=60, t=80, l=70, r=40),
                                                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
                            fig_v.update_xaxes(title="Δ mean (input log scale)" if already_log else "log2 Fold Change",
                                               range=[-vlim, vlim], showline=True, mirror=True, ticks="outside", zeroline=False)
                            fig_v.update_yaxes(title=f"-log10 ({'BH-adjusted p' if sig_col == 'p_adj' else 'p'})",
                                               showline=True, mirror=True, ticks="outside", rangemode="tozero")
                            show_fig(fig_v, "woods_volcano", f"{clean_poi_name}_peptide_volcano")

                    out_cols = ['Comparison', 'Modified.Sequence', 'Position', 'log2FC', 'ci', 'p', 'p_adj',
                                'nA', 'nB', 'Significant', 'Direction']
                    tbl = wres[out_cols].rename(columns={'ci': 'CI95_half_width', 'p': 'p_value',
                                                         'p_adj': 'p_BH', 'nA': 'n_numerator', 'nB': 'n_denominator'})
                    st.dataframe(tbl, hide_index=True)
                    st.download_button("📥 Download Woods statistics CSV", tbl.to_csv(index=False).encode(),
                                       file_name=f"{clean_poi_name}_woods_statistics.csv", mime="text/csv")
                    st.session_state["_woods_table"] = tbl

        # =======================================================================
        # TAB 7: SKYLINE
        # =======================================================================
        with tabs[6]:
            if not poi_seq:
                st.info("Upload a FASTA containing this protein to see the residue density plot.")
            else:
                st.caption("Each residue gets the summed (or averaged) raw intensity of every peptidoform covering it. "
                           "Log10 display is recommended, especially with SUM.")
                r1, r2, r3 = st.columns(3)
                res_inc_mc = r1.checkbox("Include missed cleavages", True, key="res_inc_mc")
                res_inc_mod = r1.checkbox("Include modified peptides", True, key="res_inc_mod")
                res_agg = r2.radio("Aggregation (raw data):", ["SUM", "Average"], key="res_agg")
                res_log = r2.checkbox("Log10 display", True, key="res_log")
                res_groups = r3.multiselect("Groups:", groups, default=groups[:2], key="res_groups")
                res_mirror = r3.checkbox("Mirror (exactly 2 groups)", value=len(res_groups) == 2,
                                         disabled=len(res_groups) != 2, key="res_mirror")
                fit, w, h = dims_controls("res", 500)
                res_df = mapped_df.copy()
                if not res_inc_mc:
                    res_df = res_df[res_df['Missed_Cleavage'] == "No"]
                if not res_inc_mod:
                    res_df = res_df[res_df['Number_of_UniMods'] == 0]
                if not res_groups:
                    st.warning("Select at least one group.")
                else:
                    inten = {g: np.zeros(poi_length + 1) for g in res_groups}
                    cnt = {g: np.zeros(poi_length + 1) for g in res_groups}
                    for _, row in res_df.iterrows():
                        s = int(row['Start_Pos'])
                        e = min(s + int(row['Peptide_Length']), poi_length + 1)
                        for g in res_groups:
                            v = row[f'{g}_Raw_Sum'] if res_agg == "SUM" else row[f'{g}_Raw_Mean']
                            if pd.notna(v) and v > 0:
                                inten[g][s:e] += v
                                cnt[g][s:e] += 1
                    fig_res, rc1 = new_fig(plot_domains)
                    xa = np.arange(1, poi_length + 1)
                    use_mirror = res_mirror and len(res_groups) == 2
                    max_abs = 0
                    for idx, g in enumerate(res_groups):
                        if res_agg == "Average":
                            safe = np.where(cnt[g][1:] == 0, 1, cnt[g][1:])
                            y = inten[g][1:] / safe
                            y[cnt[g][1:] == 0] = 0
                        else:
                            y = inten[g][1:].copy()
                        if res_log:
                            y = np.where(y > 0, np.log10(np.where(y > 0, y, 1)), 0)
                        max_abs = max(max_abs, float(np.max(np.abs(y))) if len(y) else 0)
                        y = y * (-1 if (use_mirror and idx == 1) else 1)
                        fig_res.add_trace(go.Scatter(x=xa, y=y, customdata=list(poi_seq), mode='lines', name=g,
                                                     line=dict(color=group_colors[g], width=2, shape="hv"),
                                                     fill='tozeroy', fillcolor=hex_to_rgba(group_colors[g], 0.45),
                                                     hovertemplate=f"{g}<br>Residue <b>%{{customdata}}</b> (pos %{{x}})"
                                                                   f"<br>{res_agg}: %{{y:.2f}}<extra></extra>"), **rc1)
                    if plot_domains:
                        add_domain_track(fig_res, domains)
                    fig_res.update_layout(**base_layout(f"Residue density ({res_agg}): {clean_poi_name}",
                                                        h + (130 if plot_domains else 0), fit, w))
                    fig_res.update_layout(hovermode="x unified")
                    yt = f"{res_agg} intensity" + (" (log10)" if res_log else " (raw)")
                    if use_mirror:
                        yr, tv, tt = mirror_ticks(max_abs)
                        finish_axes(fig_res, plot_domains, f"{yt}<br>▲ {res_groups[0]} | ▼ {res_groups[1]}",
                                    x_range=(0, poi_length + 10), y_range=yr, zeroline=True, y_tickvals=tv, y_ticktext=tt)
                    else:
                        finish_axes(fig_res, plot_domains, yt, x_range=(0, poi_length + 10), zeroline=True)
                    show_fig(fig_res, "residue_skyline_plot", f"{clean_poi_name}_residue_skyline", fit, w)

        # =======================================================================
        # TAB 8: PEPTIDE OF INTEREST
        # =======================================================================
        with tabs[7]:
            pep_mapping = {f"{r['Modified.Sequence']} [Pos: {r['Position']}, MC: {r['Missed_Cleavage']}]": r
                           for _, r in df_out.iterrows()}
            sel = st.selectbox("🔍 Search and select a peptidoform:", [""] + list(pep_mapping.keys()), key="poi_pep")
            if sel:
                pep_row = pep_mapping[sel]
                pl_col, pr_col = st.columns([2, 1])
                with pr_col:
                    st.write("**Plot parameters**")
                    poi_y_metric = st.radio("Y-axis metric:", ["Intensity", "Frequency", "Fold Change"], key="poi_metric")
                    poi_fcs_ratio = [fc_label(n, d) for n, d in fc_configs]
                    poi_fcs_log = [log2fc_label(n, d) for n, d in fc_configs]
                    poi_plot_type, poi_swarm = "Bar", False
                    if poi_y_metric in ("Intensity", "Frequency"):
                        poi_selected_x = st.multiselect("Groups:", groups, default=groups, key="poi_groups")
                        if poi_y_metric == "Intensity":
                            poi_plot_type = st.selectbox("Plot type:", ["Box", "Violin", "Bar"], key="poi_ptype")
                            poi_swarm = st.checkbox("Show individual samples", value=True, key="poi_swarm")
                    else:
                        poi_fc_scale = st.radio("Scale:", ["log2 Fold Change", "Fold Change (ratio)"], key="poi_fc_scale")
                        opts = poi_fcs_log if poi_fc_scale.startswith("log2") else poi_fcs_ratio
                        poi_selected_x = st.multiselect("Comparisons:", opts, default=opts, key="poi_fcs")
                        if not opts:
                            st.warning("No comparisons configured.")
                    poi_fit = st.checkbox("Fit plot to column width", value=True, key="poi_fit")
                    poi_w = st.slider("Custom width (px)", 300, 1400, 650, disabled=poi_fit, key="poi_w")
                    poi_h = st.slider("Height (px)", 300, 1000, 520, key="poi_h")
                    poi_colors = {}
                    if poi_selected_x:
                        if poi_y_metric in ("Intensity", "Frequency"):
                            poi_colors = {x: group_colors[x] for x in poi_selected_x}
                        else:
                            cc = st.columns(len(poi_selected_x))
                            for i, x in enumerate(poi_selected_x):
                                poi_colors[x] = cc[i].color_picker(x, DEFAULT_HEXES[i % len(DEFAULT_HEXES)], key=f"poi_color_{x}")
                with pl_col:
                    if not poi_selected_x:
                        st.info("Select at least one group or comparison.")
                    else:
                        fig_poi = go.Figure()
                        for x_item in poi_selected_x:
                            c = poi_colors[x_item]
                            if poi_y_metric == "Intensity":
                                sv = pd.to_numeric(pep_row[group_samples[x_item]], errors='coerce').dropna()
                                names = [s for s in group_samples[x_item] if pd.notna(pd.to_numeric(pep_row[s], errors='coerce'))]
                                if poi_plot_type == "Box":
                                    fig_poi.add_trace(go.Box(y=sv, name=x_item, boxpoints='all' if poi_swarm else False,
                                                             jitter=0.35, pointpos=0, text=names,
                                                             fillcolor=hex_to_rgba(c, 0.35), line=dict(color=c, width=2),
                                                             marker=dict(color=c, size=8, line=dict(width=1, color="black")),
                                                             boxmean=True))
                                elif poi_plot_type == "Violin":
                                    fig_poi.add_trace(go.Violin(y=sv, name=x_item, points='all' if poi_swarm else False,
                                                                jitter=0.35, pointpos=0, text=names,
                                                                fillcolor=hex_to_rgba(c, 0.35), line=dict(color=c, width=2),
                                                                marker=dict(color=c, size=8), box_visible=True,
                                                                meanline_visible=True))
                                else:
                                    fig_poi.add_trace(go.Bar(x=[x_item], y=[sv.mean() if len(sv) else 0], name=x_item,
                                                             error_y=dict(type="data", array=[sv.std(ddof=1) if len(sv) > 1 else 0],
                                                                          color=c, thickness=1.5, width=8),
                                                             marker=dict(color=hex_to_rgba(c, 0.75), line=dict(color=c, width=2))))
                                    if poi_swarm and len(sv):
                                        fig_poi.add_trace(go.Box(y=sv, name=x_item, boxpoints='all', jitter=0.35, pointpos=0,
                                                                 fillcolor='rgba(0,0,0,0)', line=dict(width=0),
                                                                 marker=dict(color=T["fg"], size=7, opacity=0.8),
                                                                 hoveron="points", text=names, showlegend=False))
                            elif poi_y_metric == "Frequency":
                                fig_poi.add_trace(go.Bar(x=[x_item], y=[pep_row[f"{x_item}_Frequency"]], name=x_item,
                                                         text=[f"{pep_row[f'{x_item}_Frequency']}/{len(group_files[x_item])}"],
                                                         textposition="outside",
                                                         marker=dict(color=hex_to_rgba(c, 0.75), line=dict(color=c, width=2))))
                            else:
                                fig_poi.add_trace(go.Bar(x=[x_item], y=[pep_row[x_item]], name=x_item,
                                                         marker=dict(color=hex_to_rgba(c, 0.75), line=dict(color=c, width=2))))
                        if poi_y_metric == "Fold Change":
                            fig_poi.add_hline(y=0 if st.session_state.get("poi_fc_scale", "log2").startswith("log2") else 1,
                                              line=dict(dash="dash", width=1), name="tl")
                        ytitle = {"Intensity": f"Intensity ({log_action})", "Frequency": "Detected in samples",
                                  "Fold Change": poi_selected_x and ("log2 Fold Change" if poi_selected_x[0].startswith("log2") else "Fold change")}[poi_y_metric]
                        lay = dict(title=f"Profile: {pep_row['Modified.Sequence']}<br><sup>{clean_poi_name}, position {pep_row['Position']}</sup>",
                                   xaxis_title="Group" if poi_y_metric != "Fold Change" else "Comparison",
                                   yaxis_title=ytitle, showlegend=False, height=poi_h,
                                   margin=dict(b=60, t=90, l=70, r=40))
                        if not poi_fit:
                            lay['width'] = poi_w
                        fig_poi.update_layout(**lay)
                        fig_poi.update_xaxes(showline=True, mirror=True, ticks="outside")
                        fig_poi.update_yaxes(showline=True, mirror=True, ticks="outside")
                        safe = re.sub(r'[^A-Za-z0-9_.-]', '_', str(pep_row['Modified.Sequence']))
                        show_fig(fig_poi, "peptide_of_interest_plot", f"{clean_poi_name}_{safe}_{poi_y_metric.replace(' ', '')}", poi_fit, poi_w)

        # =======================================================================
        # TAB 9: EXPORT ALL
        # =======================================================================
        with tabs[8]:
            st.markdown("Download every figure currently drawn in the app, plus the data tables, as one ZIP. "
                        "Figures use the theme, global font size and export settings from the sidebar.")
            if not FIGS:
                st.info("No figures yet. Open the plot tabs first.")
            else:
                st.write(f"**{len(FIGS)} figure(s) ready:** " + ", ".join(FIGS.keys()))
                fmts = st.multiselect("Formats", ["PNG", "SVG", "PDF", "HTML"], default=["PNG", "SVG"], key="zip_fmts")
                if st.button("Build ZIP", type="primary", icon=":material/folder_zip:", disabled=not fmts):
                    buf = io.BytesIO()
                    prog = st.progress(0.0, text="Rendering figures...")
                    total = len(FIGS) * len(fmts)
                    done = 0
                    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
                        for name, f in FIGS.items():
                            for fmt in fmts:
                                try:
                                    zf.writestr(f"figures/{fmt.lower()}/{name}.{fmt.lower()}", export_fig_bytes(f, fmt.lower()))
                                except Exception as e:
                                    zf.writestr(f"figures/{name}_{fmt.lower()}_ERROR.txt", str(e))
                                done += 1
                                prog.progress(done / total, text=f"Rendering {name} ({fmt})")
                        zf.writestr(f"data/{clean_poi_name}_peptides.csv", df_out.drop(columns=['Start_Pos']).to_csv(index=False))
                        if "_woods_table" in st.session_state:
                            zf.writestr(f"data/{clean_poi_name}_woods_statistics.csv",
                                        st.session_state["_woods_table"].to_csv(index=False))
                    prog.empty()
                    st.session_state["_zip"] = buf.getvalue()
                if st.session_state.get("_zip"):
                    st.download_button("💾 Download ZIP", st.session_state["_zip"],
                                       file_name=f"PepMosaic_{clean_poi_name}.zip", mime="application/zip")

# ---------------------------------------------------------------------------
# CREDITS
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown("""
<div style='text-align: center; opacity: 0.75; font-size: 0.9em;'>
<b>PepMosaic</b> has been developed and maintained by <a href='https://www.linkedin.com/in/deeptarup-biswas-039825178/' target='_blank'>Deeptarup Biswas</a>, Steen lab, Boston Children's Hospital, Boston, USA.<br>
The Woods plot module is adapted from <a href='https://github.com/SaturnoJ/PlotaPep' target='_blank'>PlotaPep</a> (J. Saturno).<br>
Please contact Judith Steen: <a href='mailto:Judith.Steen@childrens.harvard.edu'>Judith.Steen@childrens.harvard.edu</a> or Hanno Steen: <a href='mailto:Hanno.Steen@childrens.harvard.edu'>Hanno.Steen@childrens.harvard.edu</a> for usage and information.<br><br>
<i>Disclaimer: All code, algorithms, and associated computational workflows are the intellectual property of Boston Children's Hospital and are protected under institutional ownership and applicable copyright and data protection regulations.</i>
</div>
""", unsafe_allow_html=True)

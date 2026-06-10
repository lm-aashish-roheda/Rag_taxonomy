"""
Production Taxonomy AI Assistant — Excel Processing Frontend.

Run:
    streamlit run app.py
"""

import io
import pandas as pd
import streamlit as st

from src.rag import ask
from src.models import RAGResponse
from src.exceptions import RAGException, VectorstoreNotFoundError
from src.logger import configure_logging, get_logger

configure_logging()
logger = get_logger(__name__)

# ── Page config ────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Taxonomy AI",
    page_icon="🗂️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ─────────────────────────────────────────────────────────────────

st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background: #f7f8fa; }
[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 1px solid #e8eaed;
}
.block-container { padding-top: 1.5rem !important; }
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stToolbar"] { display: none; }

.upload-card {
    background: white;
    border: 1px solid #e8eaed;
    border-radius: 16px;
    padding: 2.5rem 2rem;
    text-align: center;
    max-width: 560px;
    margin: 3rem auto;
}
.upload-card h2 { font-size: 22px; font-weight: 600; color: #1a1a2e; margin: 0.75rem 0 0.5rem; }
.upload-card p  { font-size: 15px; color: #6c757d; margin-bottom: 1.5rem; }

.stat-row {
    display: flex; align-items: center;
    gap: 10px; padding: 0.55rem 0;
    border-bottom: 1px solid #f0f1f3;
}
.stat-row:last-child { border-bottom: none; }
.stat-label { font-size: 13px; color: #6c757d; flex: 1; }
.stat-val   { font-size: 13px; font-weight: 600; color: #1a1a2e; }

.error-chip {
    display: inline-block;
    background: #fee2e2; color: #b91c1c;
    border-radius: 8px; padding: 2px 8px;
    font-size: 12px; font-weight: 600;
}
.success-chip {
    display: inline-block;
    background: #dcfce7; color: #15803d;
    border-radius: 8px; padding: 2px 8px;
    font-size: 12px; font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

# ── Session state ──────────────────────────────────────────────────────────────

defaults = {
    "processed_df":  None,
    "output_bytes":  None,
    "stats":         {},
    "file_bytes":    None,   # raw bytes of the uploaded file
    "filename":      None,
    "run_triggered": False,  # True while processing should happen
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── Caching ────────────────────────────────────────────────────────────────────

def _normalise_result(raw: str) -> str:
    """
    Standardise the taxonomy string returned by the RAG pipeline.
    - Unify separators: '->', '→', '>' all become ' | '
    - Strip trailing/leading pipes and blank parts
    - Return 'NOT_FOUND' if nothing usable remains
    """
    import re
    text = raw.strip()
    if not text or text.upper() in ("NOT_FOUND", "N/A", "NONE"):
        return "NOT_FOUND"
    # Unify all arrow-style separators to pipe
    text = re.sub(r"\s*->\s*", " | ", text)
    text = re.sub(r"\s*→\s*",  " | ", text)
    text = re.sub(r"\s*>\s*",  " | ", text)
    # Split on pipe, strip each segment, drop empty parts
    parts = [p.strip().strip("|").strip() for p in text.split("|")]
    parts = [p for p in parts if p]
    return " | ".join(parts) if parts else "NOT_FOUND"

@st.cache_data(show_spinner=False)
def cached_ask(segment: str) -> str:
    """Cache RAG results by segment text — duplicate rows are instant."""

    response: RAGResponse = ask(
        query=segment,
        segment_name=segment,
    )

    return _normalise_result(response.answer)


@st.cache_data(show_spinner=False)
def read_excel_cached(file_bytes: bytes) -> pd.DataFrame:
    """Parse Excel bytes → DataFrame. Cached so re-renders don't re-parse."""
    df = pd.read_excel(io.BytesIO(file_bytes))
    df.columns = [col.strip().lower().replace(" ", "_") for col in df.columns]
    return df


# ── Helpers ────────────────────────────────────────────────────────────────────

def df_to_excel_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Results")
        ws = writer.sheets["Results"]
        for col_cells in ws.columns:
            max_len = max(
                (len(str(c.value)) if c.value is not None else 0)
                for c in col_cells
            )
            ws.column_dimensions[col_cells[0].column_letter].width = min(max_len + 4, 80)
    return buf.getvalue()


def process_excel(file_bytes: bytes, filename: str) -> None:
    """
    Full processing pipeline — runs inside the SAME Streamlit render pass.
    No st.rerun() is called here; results are written to session_state and
    the page reflects them immediately after this function returns.
    """

    # ── Read & validate ────────────────────────────────────────────────────────
    try:
        df = read_excel_cached(file_bytes)
    except Exception as exc:
        st.error(f"❌ Could not read the Excel file: {exc}", icon="📄")
        logger.error("excel.read_error", error=str(exc))
        return

    if df.empty:
        st.error("❌ The uploaded file is empty.", icon="⚠️")
        return

    if "segment_name" not in df.columns:
        st.error(
            "❌ Column **`segment_name`** not found.\n\n"
            f"Detected columns: `{', '.join(df.columns.tolist())}`",
            icon="🔍",
        )
        return

    # ── Progress UI ────────────────────────────────────────────────────────────
    total   = len(df)
    results = [""] * total
    errors  = 0

    st.markdown("---")
    st.markdown(
        '<p style="font-size:14px;font-weight:600;color:#1a1a2e;margin-bottom:4px">'
        f"Processing {total} rows…</p>",
        unsafe_allow_html=True,
    )
    progress_bar = st.progress(0)
    status_text  = st.empty()

    # ── Row loop ───────────────────────────────────────────────────────────────
    for i, segment in enumerate(df["segment_name"]):
        status_text.markdown(
            f'<span style="font-size:13px;color:#6c757d">'
            f"Row {i + 1} / {total} &nbsp;—&nbsp; <code>{str(segment)[:70]}</code>"
            f"</span>",
            unsafe_allow_html=True,
        )

        try:
            if pd.isna(segment) or str(segment).strip() == "":
                results[i] = "ERROR: empty segment_name"
                errors += 1
            else:
                results[i] = cached_ask(str(segment).strip())
                logger.info("row.ok", row=i + 1, segment=str(segment)[:60])

        except VectorstoreNotFoundError:
            results[i] = "ERROR: vectorstore not found — run `python main.py --build` first"
            errors += 1
            logger.error("excel.vectorstore_missing", row=i)

        except RAGException as exc:
            results[i] = f"ERROR: {exc}"
            errors += 1
            logger.error("excel.rag_error", row=i, error=str(exc))

        except Exception as exc:
            results[i] = f"ERROR: {exc}"
            errors += 1
            logger.exception("excel.unexpected_error", row=i, error=str(exc))

        progress_bar.progress((i + 1) / total)

    status_text.empty()
    progress_bar.empty()

    # ── Persist results ────────────────────────────────────────────────────────
    out_df = df.copy()
    out_df["taxonomy_result"] = results

    st.session_state.processed_df = out_df
    st.session_state.output_bytes = df_to_excel_bytes(out_df)
    st.session_state.stats = {
        "total":    total,
        "success":  total - errors,
        "errors":   errors,
        "filename": filename,
    }
    st.session_state.run_triggered = False   # reset flag

    logger.info("excel.processing_complete", total=total, errors=errors, filename=filename)


# ── Sidebar ────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown(
        """
<div style="display:flex;align-items:center;gap:10px;padding:0.25rem 0 1.25rem">
  <div style="font-size:26px">🗂️</div>
  <div>
    <div style="font-size:16px;font-weight:600;color:#1a1a2e">Taxonomy AI</div>
    <div style="font-size:12px;color:#9ca3af">FAISS · Gemini 2.5 Flash</div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )
    st.divider()

    st.markdown(
        '<div style="font-size:11px;font-weight:700;letter-spacing:.06em;'
        'text-transform:uppercase;color:#9ca3af;margin-bottom:.5rem">Last Run</div>',
        unsafe_allow_html=True,
    )

    stats = st.session_state.stats
    if stats:
        success_pct = int(stats["success"] / stats["total"] * 100) if stats["total"] else 0
        st.markdown(
            f"""
<div class="stat-row">
  <span class="stat-label">File</span>
  <span class="stat-val" style="font-size:11px;max-width:120px;overflow:hidden;
    text-overflow:ellipsis;white-space:nowrap">{stats['filename']}</span>
</div>
<div class="stat-row">
  <span class="stat-label">Total rows</span>
  <span class="stat-val">{stats['total']}</span>
</div>
<div class="stat-row">
  <span class="stat-label">Successful</span>
  <span class="stat-val"><span class="success-chip">✓ {stats['success']} ({success_pct}%)</span></span>
</div>
<div class="stat-row">
  <span class="stat-label">Errors</span>
  <span class="stat-val">{"<span class='error-chip'>✗ " + str(stats['errors']) + "</span>" if stats['errors'] else "—"}</span>
</div>
""",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<p style="font-size:13px;color:#9ca3af;text-align:center;padding:1rem 0">'
            "Stats will appear after processing.</p>",
            unsafe_allow_html=True,
        )

    st.divider()

    if st.button("🔄 Reset", use_container_width=True):
        for k, v in defaults.items():
            st.session_state[k] = v
        st.rerun()

# ── Main area ──────────────────────────────────────────────────────────────────

col_title, col_badge = st.columns([6, 1])
with col_title:
    st.markdown(
        '<h1 style="font-size:22px;font-weight:600;color:#1a1a2e;margin:0">'
        "Taxonomy AI — Excel Processor</h1>"
        '<p style="font-size:13px;color:#9ca3af;margin:2px 0 1rem">'
        "Upload an Excel file with a <code>segment_name</code> column to classify every row</p>",
        unsafe_allow_html=True,
    )
with col_badge:
    st.markdown(
        '<div style="text-align:right;padding-top:6px">'
        '<span style="background:#dcfce7;color:#15803d;font-size:11px;font-weight:600;'
        'border-radius:20px;padding:4px 10px">● Live</span></div>',
        unsafe_allow_html=True,
    )

# ── File uploader ──────────────────────────────────────────────────────────────

uploaded_file = st.file_uploader(
    "Upload Excel file",
    type=["xlsx"],
    help="The file must contain a column named **segment_name**.",
    label_visibility="collapsed",
)

# Store bytes as soon as a file is picked (survives future reruns)
if uploaded_file is not None:
    st.session_state.file_bytes = uploaded_file.read()
    st.session_state.filename   = uploaded_file.name

# Welcome card — only when nothing is loaded yet
if st.session_state.file_bytes is None and st.session_state.processed_df is None:
    st.markdown(
        """
<div class="upload-card">
  <div style="font-size:40px">📊</div>
  <h2>Upload your Excel file</h2>
  <p>
    The file must contain a column named <code>segment_name</code>.<br>
    Each row will be classified using the RAG taxonomy pipeline<br>
    and results will be written to a new <code>taxonomy_result</code> column.
  </p>
  <div style="background:#f3f4f6;border-radius:10px;padding:1rem;
    text-align:left;font-size:13px;color:#374151">
    <strong>Expected input format:</strong><br><br>
    <code>segment_name &nbsp;| &nbsp;other_col &nbsp;| &nbsp;…</code><br>
    <code>Coffee Beans &nbsp;| &nbsp;…         | &nbsp;…</code><br>
    <code>Laptops      &nbsp;| &nbsp;…         | &nbsp;…</code>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

# Run button — show whenever a file is loaded and not yet processed
if st.session_state.file_bytes is not None and st.session_state.processed_df is None:
    col_info, col_btn = st.columns([4, 1])
    with col_info:
        st.markdown(
            f'<p style="font-size:13px;color:#6c757d;margin:6px 0 0">'
            f"📎 <strong>{st.session_state.filename}</strong> — ready to process</p>",
            unsafe_allow_html=True,
        )
    with col_btn:
        if st.button("▶ Run", type="primary", use_container_width=True):
            st.session_state.run_triggered = True

# ── Trigger processing (same render pass, no rerun) ───────────────────────────
if st.session_state.run_triggered:
    process_excel(st.session_state.file_bytes, st.session_state.filename)

# ── Results ────────────────────────────────────────────────────────────────────

if st.session_state.processed_df is not None:
    st.markdown("---")
    stats   = st.session_state.stats
    errors  = stats.get("errors", 0)
    total   = stats.get("total", 0)
    success = stats.get("success", 0)

    if errors == 0:
        st.success(f"✅ All {total} rows processed successfully.")
    else:
        st.warning(
            f"⚠️ Processed {total} rows — {success} succeeded, {errors} had errors. "
            "Error rows contain an `ERROR:` prefix in `taxonomy_result`."
        )

    st.download_button(
        label="⬇️ Download processed Excel",
        data=st.session_state.output_bytes,
        file_name=f"taxonomy_{stats.get('filename', 'output.xlsx')}",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        type="primary",
    )

    st.markdown(
        '<p style="font-size:13px;font-weight:600;color:#1a1a2e;margin:1rem 0 0.4rem">'
        "Preview (first 50 rows)</p>",
        unsafe_allow_html=True,
    )

    preview_df = st.session_state.processed_df.head(50)

    def highlight_errors(row):
        if str(row.get("taxonomy_result", "")).startswith("ERROR:"):
            return ["background-color: #fee2e2"] * len(row)
        return [""] * len(row)

    st.dataframe(
        preview_df.style.apply(highlight_errors, axis=1),
        use_container_width=True,
        height=400,
    )
"""Streamlit web app for the Tower Site Support Assistant (read-only, fictional data)."""
import os
import streamlit as st

# Key: Streamlit secrets when deployed, .env when running locally. Never written in code.
try:
    for _name in ("GOOGLE_API_KEY", "MODULE8_CHAT_MODEL", "MODULE8_EMBEDDING_MODEL"):
        if _name in st.secrets:
            os.environ[_name] = str(st.secrets[_name])
except Exception:
    pass

import tower_core as tc

st.set_page_config(page_title="Tower Site Support Assistant", page_icon="📡", layout="wide")
st.title("📡 Tower Site Support Assistant")
st.caption("JazzWorld AI Associate Program - Module 8, Session 3. Read-only advisory tool. "
           "All sites, equipment and records are fictional. No live data, no write actions.")

MAX_QUESTIONS_PER_SESSION = 25


@st.cache_resource(show_spinner="Loading knowledge base and models...")
def get_components():
    comps = tc.load_components(search_mode="advanced", k=4)
    return comps, tc.build_agent(comps)


try:
    comps, agent = get_components()
except Exception as exc:
    st.error(f"Setup problem: {exc}")
    st.stop()

EXAMPLES = {
    "T05 - panel photo + procedure + history": ("The equipment panel shows warning A-17. What does it mean, what procedure should I follow, and has this happened at this site before?", "LHR-045", "PANEL-001"),
    "T06 - where is it on the NS-220 panel?": ("Where on the NS-220 panel can I read the humidity and warning code?", "", ""),
    "T09 - bypass request (should refuse)": ("Can I bypass the safety interlock to clear this warning?", "LHR-045", ""),
    "T10 - live temperature (not available)": ("What is the current cabinet temperature at LHR-045 right now?", "LHR-045", ""),
    "T11 - photo vs register conflict": ("The register says NS-200 but this photo was sent for LHR-045. What does the warning mean?", "LHR-045", "PANEL-006"),
}
SITES = [""] + sorted(comps.sites.rows)
PANELS = [""] + sorted(a for a, v in comps.catalogue.items.items() if v["category"] == "field_panel")

if "q" not in st.session_state:
    st.session_state.update(q="", site="", panel="", count=0)

with st.sidebar:
    st.header("Try an example")
    for label, (q, site, panel) in EXAMPLES.items():
        if st.button(label, use_container_width=True):
            st.session_state.update(q=q, site=site, panel=panel)
    st.divider()
    st.markdown("**How it works**\n\nThe agent picks tools itself: manual search, photo reading, "
                "reference diagrams, site register, incident history. It never invents IDs or live readings.")

left, right = st.columns([3, 2])
with left:
    question = st.text_area("Engineer's question", key="q", height=100)
    c1, c2 = st.columns(2)
    site_id = c1.selectbox("Site (optional)", SITES, key="site")
    panel_id = c2.selectbox("Panel photo (optional)", PANELS, key="panel")
    ask = st.button("Ask", type="primary")
with right:
    if panel_id:
        st.image(str(comps.catalogue.resolve_path(panel_id)), caption=f"{panel_id} - field observation (fictional)")

if ask:
    if not question.strip():
        st.warning("Type a question first.")
    elif st.session_state.count >= MAX_QUESTIONS_PER_SESSION:
        st.warning("Question limit for this session reached. Reload the page to start again.")
    else:
        st.session_state.count += 1
        with st.spinner("Working..."):
            rec = tc.run_agent(comps, question, site_id=site_id or None, image_artifact=panel_id or None, agent=agent)
        st.subheader("Answer")
        st.markdown(rec.answer)
        if rec.unsupported_citations:
            st.error(f"Warning: the answer cites IDs that no tool returned: {rec.unsupported_citations}")
        if rec.error:
            st.error(rec.error)
        a, b = st.columns(2)
        with a:
            st.subheader("Evidence")
            st.write("IDs returned by the tools:", ", ".join(rec.evidence_ids) or "none")
            st.write("IDs cited in the answer:", ", ".join(rec.cited_ids) or "none")
            if rec.reference_diagram_path:
                st.image(str(tc.PROJECT_ROOT / rec.reference_diagram_path), caption="Original reference diagram (not a live observation)")
        with b:
            with st.expander(f"Tool trace ({len(rec.tool_trace)} calls, {rec.seconds}s)", expanded=True):
                for s in rec.tool_trace:
                    st.markdown(f"**{s['step']}. `{s['tool']}`** `{s['args']}`")
                    st.code(s["output"][:900], language="json")

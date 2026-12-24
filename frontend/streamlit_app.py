import concurrent.futures
import os
import re
from html import escape
import streamlit as st
import requests
import threading
import time
from datetime import datetime

import trace_view   # next to this file; `streamlit run` puts its folder on the path
import visitor

# Page configuration
st.set_page_config(
    page_title="ATTS-RAG — Adaptive Threat-Intelligence RAG",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

API_URL = os.getenv("ATTS_API_URL", "http://127.0.0.1:8000")
# How long to wait for an answer. It must outlast the backend: an answer takes 1-2 minutes on a CPU, longer when
# other questions are queued ahead of it (model calls take turns, see app/rag/llm_gate.py).
QUERY_TIMEOUT_S = int(os.getenv("ATTS_QUERY_TIMEOUT", "900"))
SOURCE_TIER_OPTIONS = {
    "🥇 Official Policy / Verified Standard": {
        "tier": "official",
        "weight": 1.00,
        "badge": "🟢 Highest Security Tier",
        "desc": "Signed enterprise policies, compliance standards, and verified core specs."
    },
    "🥈 Verified Internal Knowledge / Wiki": {
        "tier": "verified_internal",
        "weight": 0.85,
        "badge": "🔵 Internal Trusted Tier",
        "desc": "Team wikis, internal engineering docs, and verified internal notes."
    },
    "🥉 Approved Third-Party & Vendor Docs": {
        "tier": "approved_external",
        "weight": 0.70,
        "badge": "🟡 Partner Approved Tier",
        "desc": "Vetted vendor documentation and trusted external reference guides."
    },
    "⚪ General / Unvetted Document": {
        "tier": "unknown",
        "weight": 0.40,
        "badge": "⚪ Standard Upload Tier",
        "desc": "Default tier for standard user uploads and unverified imports."
    },
    "🚫 Untrusted / Raw External Import": {
        "tier": "untrusted",
        "weight": 0.00,
        "badge": "🔴 Zero Trust Tier",
        "desc": "Raw web content or files flagged for potential prompt injection risk."
    }
}

# Why an answer was rated down: the codes the backend accepts (tracing.FEEDBACK_REASONS) and their labels
FEEDBACK_REASONS = {"wrong": "Wrong", "incomplete": "Incomplete", "not_relevant": "Not relevant",
                    "should_have_answered": "Should have answered", "too_slow": "Too slow", "other": "Other"}

# Session State Setup
if "messages" not in st.session_state:
    st.session_state.messages = []
if "open_citation" not in st.session_state:
    st.session_state.open_citation = None
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0
if "auth_token" not in st.session_state:
    st.session_state.auth_token = None   # bearer token from /auth/login or /auth/signup
    st.session_state.refresh_token = None  # renews auth_token when it expires (POST /auth/refresh)
    st.session_state.two_factor = {}       # {"enabled", "required"} for the logged-in account
    st.session_state.auth_user = None    # {"username", "tenant_id", "role", ...}
if "view" not in st.session_state:
    st.session_state.view = "chat"         # chat, account or admin
if "queued_questions" not in st.session_state:
    st.session_state.queued_questions = []  # asked while another answer was still pending
    st.session_state.inflight = None        # the question being answered: {"future", "started", "item"}
    st.session_state.pending_uploads = {}   # document ID -> file name, until its scan and indexing finish

# The workspace widens to make room for the evidence panel
main_max_width = "1500px" if st.session_state.open_citation is not None else "840px"

# ChatGPT Dark Color Tokens
bg_app = "#0d0d0d"
bg_sidebar = "#171717"
bg_card = "#212121"
bg_subtle = "#2f2f2f"
border_card = "#2f2f2f"
text_primary = "#ececf1"
text_secondary = "#c5c5d2"
text_muted = "#8e8ea0"
accent_orange = "#f97316"
accent_orange_bg = "rgba(249, 115, 22, 0.15)"

st.markdown(f"""
<style>
    /* Global App Container (Pure ChatGPT Dark) */
    .stApp {{
        background-color: {bg_app} !important;
        color: {text_primary} !important;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }}

    /* Streamlit Native Top Header & Footer Transparent Override */
    header[data-testid="stHeader"], 
    div[data-testid="stHeader"], 
    footer,
    div[data-testid="stBottom"], 
    div[data-testid="stBottom"] > div {{
        background-color: transparent !important;
        background: transparent !important;
    }}

    /* Sidebar Styling (ChatGPT Desktop Style) */
    section[data-testid="stSidebar"] {{
        background-color: {bg_sidebar} !important;
        border-right: 1px solid #1f1f1f !important;
    }}
    
    section[data-testid="stSidebar"] * {{
        color: {text_primary} !important;
    }}

    /* Expander Header */
    div[data-testid="stExpander"] summary,
    details summary {{
        background-color: {bg_card} !important;
        color: {text_primary} !important;
        border: 1px solid {border_card} !important;
        border-radius: 10px !important;
        padding: 10px 14px !important;
    }}

    div[data-testid="stExpander"] summary *,
    details summary * {{
        color: {text_primary} !important;
        font-weight: 600 !important;
    }}

    div[data-testid="stExpander"] {{
        background-color: {bg_card} !important;
        border: 1px solid {border_card} !important;
        border-radius: 10px !important;
    }}

    /* Main Conversation Centered Workspace */
    .main .block-container {{
        max-width: {main_max_width} !important;
        padding-top: 1rem !important;
        padding-bottom: 6rem !important;
    }}

    /* Typography */
    h1, h2, h3, h4, h5, h6, p, span, label, div {{
        color: {text_primary};
    }}

    /* ChatGPT Mode Switcher Pill at Top Center */
    .top-mode-container {{
        display: flex;
        justify-content: center;
        margin-top: 10px;
        margin-bottom: 40px;
    }}

    .top-mode-pill {{
        background: #171717;
        border: 1px solid #2f2f2f;
        border-radius: 20px;
        padding: 4px;
        display: inline-flex;
        gap: 4px;
    }}

    .mode-tab {{
        padding: 6px 16px;
        border-radius: 16px;
        font-size: 13px;
        font-weight: 600;
        cursor: pointer;
        transition: all 0.2s ease;
    }}

    .mode-tab.active {{
        background: #212121;
        color: #ffffff;
        box-shadow: 0 2px 8px rgba(0,0,0,0.3);
    }}

    .mode-tab.inactive {{
        color: #8e8ea0;
    }}

    /* Hero Section: "Hey, <username>. Ready to dive in?" */
    .hero-container {{
        text-align: center;
        padding: 40px 20px 20px 20px;
    }}

    .hero-greeting {{
        font-size: 30px;
        font-weight: 600;
        color: #ececf1;
        margin-bottom: 24px;
        letter-spacing: -0.4px;
    }}

    /* ChatGPT Pill Input Bar */
    div[data-testid="stChatInput"],
    div[data-testid="stChatInput"] > div,
    div[data-testid="stChatInput"] [data-baseweb="base-input"],
    div[data-testid="stChatInput"] [data-baseweb="textarea"] {{
        background-color: {bg_card} !important;
        border: 1px solid {border_card} !important;
        border-radius: 28px !important;
        box-shadow: 0 4px 20px rgba(0,0,0,0.3) !important;
    }}

    div[data-testid="stChatInput"] textarea {{
        color: {text_primary} !important;
        -webkit-text-fill-color: {text_primary} !important;
        background-color: transparent !important;
        font-weight: 400 !important;
        font-size: 15px !important;
        padding-left: 12px !important;
    }}

    div[data-testid="stChatInput"] textarea::placeholder {{
        color: {text_muted} !important;
        -webkit-text-fill-color: {text_muted} !important;
        opacity: 0.8 !important;
    }}

    /* ChatGPT Signature Orange Submit Button */
    div[data-testid="stChatInput"] button {{
        background: {accent_orange} !important;
        background-image: linear-gradient(135deg, #f97316 0%, #ea580c 100%) !important;
        border-radius: 50% !important;
        width: 36px !important;
        height: 36px !important;
        box-shadow: 0 2px 10px rgba(249, 115, 22, 0.4) !important;
        transition: all 0.2s ease !important;
    }}

    div[data-testid="stChatInput"] button:hover {{
        transform: scale(1.05) !important;
        box-shadow: 0 4px 16px rgba(249, 115, 22, 0.6) !important;
    }}

    div[data-testid="stChatInput"] button * {{
        color: #ffffff !important;
    }}

    /* Chat Messages */
    div[data-testid="stChatMessage"] {{
        background-color: {bg_card} !important;
        border: 1px solid {border_card} !important;
        border-radius: 14px !important;
        padding: 16px 18px !important;
        margin-bottom: 14px !important;
    }}

    /* User Message Style */
    .user-msg-bubble {{
        background-color: #2f2f2f !important;
        color: #ececf1 !important;
        padding: 12px 18px !important;
        border-radius: 18px !important;
        display: inline-block !important;
        font-size: 14.5px !important;
    }}

    /* Security Gate Badges */
    .gate-pills-wrapper {{
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
        margin-top: 14px;
        padding-top: 12px;
        border-top: 1px solid #2f2f2f;
    }}

    .gate-pill {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 11.5px;
        font-weight: 600;
    }}

    .gate-pill.pass {{
        background: rgba(16, 185, 129, 0.12) !important;
        color: #34d399 !important;
        border: 1px solid rgba(16, 185, 129, 0.3) !important;
    }}

    .gate-pill.fail {{
        background: rgba(239, 68, 68, 0.12) !important;
        color: #f87171 !important;
        border: 1px solid rgba(239, 68, 68, 0.3) !important;
    }}

    /* Sidebar Buttons */
    button, div[data-testid="stButton"] > button, .stButton button {{
        background-color: {bg_card} !important;
        color: {text_primary} !important;
        border: 1px solid {border_card} !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        transition: all 0.2s ease !important;
    }}
    
    button *, div[data-testid="stButton"] > button *, .stButton button * {{
        color: {text_primary} !important;
    }}

    button:hover, div[data-testid="stButton"] > button:hover {{
        border-color: #424242 !important;
        background-color: #2a2a2a !important;
    }}

    button[kind="primary"], button[data-testid="baseButton-primary"] {{
        background: {accent_orange} !important;
        color: #ffffff !important;
        border: none !important;
    }}
    
    button[kind="primary"] *, button[data-testid="baseButton-primary"] * {{
        color: #ffffff !important;
    }}

    /* Inputs */
    input, select, div[data-baseweb="select"] {{
        background-color: {bg_subtle} !important;
        color: {text_primary} !important;
        border-color: {border_card} !important;
        border-radius: 8px !important;
    }}

    /* Sidebar User Profile Footer */
    .sidebar-user-profile {{
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 10px 12px;
        border-radius: 10px;
        background: #212121;
        margin-top: 20px;
    }}
    .user-avatar-icon {{
        width: 32px;
        height: 32px;
        border-radius: 50%;
        background: #f97316;
        color: white;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 700;
        font-size: 14px;
    }}
</style>
""", unsafe_allow_html=True)


def render_chart(chart):
    """Draws a chart Layer 3 has already checked against the source text (every label/value is traceable)."""
    if not chart or not chart.get("data"):
        return
    import altair as alt
    import pandas as pd
    df = pd.DataFrame(chart["data"])
    unit = chart.get("unit") or ""
    y_title = chart.get("y_label") or "Value"
    if unit and unit not in y_title:
        y_title = f"{y_title} ({unit})"
    st.markdown(f"**{chart.get('title', 'Chart')}**")
    base = alt.Chart(df)
    if chart.get("type") == "pie":
        spec = base.mark_arc().encode(theta="value:Q", color=alt.Color("label:N", title=None), tooltip=["label", "value"])
    elif chart.get("type") == "line":
        spec = base.mark_line(point=True).encode(
            x=alt.X("label:N", sort=None, title=chart.get("x_label") or ""), y=alt.Y("value:Q", title=y_title), tooltip=["label", "value"])
    else:
        spec = base.mark_bar().encode(
            x=alt.X("label:N", sort="-y", title=chart.get("x_label") or "", axis=alt.Axis(labelAngle=-30)),
            y=alt.Y("value:Q", title=y_title), tooltip=["label", "value"])
    st.altair_chart(spec, use_container_width=True)
    st.caption("Chart values were checked against the cited source text before display.")


def open_citation(msg_idx, label):
    st.session_state.open_citation = {"msg": msg_idx, "label": label}


def close_citation():
    st.session_state.open_citation = None


def render_citation_buttons(msg_idx, msg):
    """One button per source passage the answer used; clicking opens the evidence panel on the right."""
    details = msg.get("citation_details") or []
    if not details:
        return
    st.caption("Sources")
    with st.container(horizontal=True):
        for cdet in details:
            label = str(cdet.get("id", "?"))
            name = re.sub(r"[^\w .#-]", "", os.path.splitext(str(cdet.get("filename", "Document")))[0])[:22]
            page = cdet.get("page")
            text = f"{label} · {name}" + (f" p.{page}" if page not in (None, "") else "")
            active = st.session_state.open_citation == {"msg": msg_idx, "label": label}
            st.button(
                text, key=f"cite_{msg_idx}_{label}", icon=":material/description:",
                type="primary" if active else "secondary", on_click=open_citation, args=(msg_idx, label),
            )


STATUS_ICON = {"ENTAILMENT": ":material/check_circle:", "CONTRADICTION": ":material/cancel:",
               "INSUFFICIENT": ":material/help:", "UNKNOWN": ":material/error:"}


def render_evidence_panel():
    """Right-hand panel: the cited source passage and how each answer sentence was verified.

    Passage and sentence text come from documents and the LLM, so it is shown with st.text (never as
    markdown or HTML) to keep injected links, images or markup inert.
    """
    sel = st.session_state.open_citation
    messages = st.session_state.messages
    if not sel or sel["msg"] >= len(messages):
        return
    msg = messages[sel["msg"]]
    l3 = msg.get("layer3_gate") or {}
    cdet = next((c for c in msg.get("citation_details", []) if str(c.get("id")) == sel["label"]), None)

    title, close = st.columns([6, 1], vertical_alignment="center")
    title.subheader("Evidence", anchor=False)
    close.button("", icon=":material/close:", key="close_evidence", on_click=close_citation, help="Close panel")

    tab_source, tab_verify = st.tabs(["Source passage", "Verification"])

    with tab_source:
        if not cdet:
            st.info("This passage is no longer available.")
        else:
            page = cdet.get("page")
            where = f" · page {page}" if page not in (None, "") else ""
            st.markdown(f"**{sel['label']}**")
            st.caption(f"{cdet.get('filename', 'Document')}{where} · trust tier: {cdet.get('source_tier', 'unknown')}"
                       f" · relevance {cdet.get('relevance_score', 0)}")
            supported = [c for c in l3.get("verified_claims", []) if sel["label"] in (c.get("evidence_ids") or [])]
            if supported:
                st.markdown("**Answer sentences this passage supports**")
                for claim in supported:
                    st.text("• " + str(claim.get("text", "")))
            st.markdown("**Passage text**")
            with st.container(border=True):
                st.text(str(cdet.get("text") or cdet.get("snippet") or ""))

    with tab_verify:
        results = (l3.get("telemetry") or {}).get("claim_results", [])
        ratio = l3.get("grounding_ratio")
        cols = st.columns(2)
        if ratio is not None:
            cols[0].metric("Sentences verified", f"{ratio:.0%}", help="Share of the draft answer that was supported by the evidence")
        cols[1].metric("Removed as unsupported", l3.get("failed_claims_count", 0))
        if not results:
            st.caption("No per-sentence results for this answer.")
        for res in results:
            status = str(res.get("status", "UNKNOWN"))
            with st.container(border=True):
                st.markdown(f"{STATUS_ICON.get(status, ':material/help:')} **{status.title()}** · {float(res.get('confidence', 0)) * 100:.0f}%"
                            + (f" · {res['supporting_evidence_id']}" if res.get("supporting_evidence_id") else ""))
                st.text(str(res.get("text", "")))
                if status != "ENTAILMENT" and res.get("reason"):
                    st.caption(str(res["reason"]))


# Helper function to check system health
@st.cache_data(ttl=10, show_spinner=False)
def check_system_health():
    status = {"api": False, "ollama": False, "vector_db": False, "chunk_count": 0}
    try:
        r = requests.get(f"{API_URL}/health", timeout=10)
        if r.status_code == 200:
            data = r.json()
            details = data.get("details", {})
            status["api"] = True
            ollama = details.get("ollama", {})
            vdb = details.get("vector_db", {})
            status["ollama"] = ollama.get("ok", False) if isinstance(ollama, dict) else bool(ollama)
            status["vector_db"] = vdb.get("ok", False) if isinstance(vdb, dict) else bool(vdb)
            
            vdetail = vdb.get("detail", "") if isinstance(vdb, dict) else ""
            if "chunks indexed" in vdetail:
                try:
                    status["chunk_count"] = int(vdetail.split()[0])
                except Exception:
                    pass
    except Exception:
        if "last_health" in st.session_state:
            return st.session_state["last_health"]
        pass

    if status["api"]:
        st.session_state["last_health"] = status
    elif "last_health" in st.session_state:
        return st.session_state["last_health"]

    return status


# ---------------------------------------------------------------------------
# Authentication helpers
# ---------------------------------------------------------------------------
def visitor_headers():
    """Tells the API which network this visitor is on, for its log-in and sign-up limits (visitor.py)."""
    return visitor.forwarded_for(st.context.headers.get_all("X-Forwarded-For"))


def auth_headers():
    token = st.session_state.get("auth_token")
    return {**visitor_headers(), **({"Authorization": f"Bearer {token}"} if token else {})}


ROLE_LABELS = {"viewer": "Viewer", "user": "User", "tenant_admin": "Tenant admin", "super_admin": "Super admin"}


def current_role():
    return (st.session_state.get("auth_user") or {}).get("role", "user")


def is_admin():
    """A tenant_admin or super_admin (the backend still checks every action)."""
    return current_role() in ("tenant_admin", "super_admin")


def is_super_admin():
    return current_role() == "super_admin"


def start_session(body):
    """Keeps the tokens and user from a log-in, sign-up, refresh or password change response."""
    st.session_state.auth_token = body["access_token"]
    st.session_state.refresh_token = body.get("refresh_token")
    st.session_state.auth_user = body["user"]
    st.session_state.two_factor = body.get("two_factor") or {}
    st.session_state.pop("pending_login", None)


def end_session(message=None):
    """Forgets the login (after logout, or when the server says the session is no longer valid)."""
    st.session_state.auth_token = None
    st.session_state.refresh_token = None
    st.session_state.auth_user = None
    st.session_state.two_factor = {}
    st.session_state.view = "chat"
    st.session_state.totp_setup = None
    st.session_state.messages = []
    st.session_state.open_citation = None
    st.session_state.queued_questions = []
    st.session_state.inflight = None
    st.session_state.pending_uploads = {}
    if message:
        st.session_state.auth_notice = message


def _refresh_session():
    """Swaps the refresh token for new tokens; False when the session cannot be renewed."""
    token = st.session_state.get("refresh_token")
    if not token:
        return False
    try:
        r = requests.post(f"{API_URL}/auth/refresh", json={"refresh_token": token}, headers=visitor_headers(), timeout=10)
    except Exception:
        return False
    if r.status_code != 200:
        return False
    start_session(r.json())
    return True


def api(method, path, **kwargs):
    """Calls the backend with the login token. On a 401 the access token is renewed once with the refresh token
    and the call repeated; if that fails too, the session has ended and the login screen is shown."""
    extra_headers = kwargs.pop("headers", {})
    resp = requests.request(method, f"{API_URL}{path}", headers={**extra_headers, **auth_headers()}, **kwargs)
    if resp.status_code == 401 and st.session_state.get("auth_token"):
        if _refresh_session():
            resp = requests.request(method, f"{API_URL}{path}", headers={**extra_headers, **auth_headers()}, **kwargs)
        if resp.status_code == 401:
            end_session("Your session has expired. Please log in again.")
            st.rerun()
    if resp.status_code == 403 and resp.headers.get("X-2FA-Enrolment-Required") and st.session_state.view != "account":
        st.session_state.view = "account"
        st.rerun()
    return resp


def _error_text(resp):
    try:
        return resp.json().get("detail", resp.text)
    except Exception:
        return resp.text


def render_login_page():
    """Log-in and sign-up screen; shown until the user has a valid token."""
    _, centre, _ = st.columns([1, 1.2, 1])
    with centre:
        st.markdown("<div style='text-align:center; font-size:30px; font-weight:700; margin-top:40px;'>🛡️ ATTS-RAG</div>"
                    "<div style='text-align:center; font-size:13px; color:#8e8ea0; margin-bottom:24px;'>"
                    "Log in to ask questions about your organisation's documents.</div>", unsafe_allow_html=True)
        notice = st.session_state.pop("auth_notice", None)
        if notice:
            st.info(notice)
        login_tab, signup_tab, reset_tab = st.tabs(["Log in", "Sign up", "Reset password"])
        with login_tab:
            pending = st.session_state.get("pending_login")
            if pending is None:
                with st.form("login_form"):
                    username = st.text_input("Username")
                    password = st.text_input("Password", type="password")
                    submitted = st.form_submit_button("Log in", type="primary", use_container_width=True)
                otp = None
            else:
                # Second step for accounts with two-factor log-in (the password was already right)
                st.caption(f"Two-factor log-in for **{escape(pending['username'])}**")
                with st.form("otp_form"):
                    otp = st.text_input("Code from your authenticator app", help="Or one of your recovery codes.")
                    submitted = st.form_submit_button("Verify", type="primary", use_container_width=True)
                if st.button("Back", use_container_width=True):
                    st.session_state.pop("pending_login", None)
                    st.rerun()
                username, password = pending["username"], pending["password"]
            if submitted:
                payload = {"username": username, "password": password}
                if otp:
                    payload["otp"] = otp.strip()
                try:
                    r = requests.post(f"{API_URL}/auth/login", json=payload, headers=visitor_headers(), timeout=10)
                except Exception as exc:
                    st.error(f"Cannot reach the server: {exc}")
                else:
                    if r.status_code == 200:
                        body = r.json()
                        start_session(body)
                        if body.get("two_factor", {}).get("required") and not body["two_factor"].get("enabled"):
                            st.session_state.view = "account"
                        st.rerun()
                    if r.status_code == 401 and r.headers.get("X-2FA-Required") and pending is None:
                        st.session_state.pending_login = {"username": username, "password": password}
                        st.rerun()
                    st.error(_error_text(r))
        with reset_tab:
            st.caption("Forgot your password? Ask an administrator for a reset code, then set a new password here.")
            with st.form("reset_form"):
                r_user = st.text_input("Username", key="reset_user")
                r_code = st.text_input("Reset code", placeholder="XXXX-XXXX-XXXX")
                r_new = st.text_input("New password", type="password", help="At least 10 characters.")
                r_again = st.text_input("Repeat the new password", type="password")
                do_reset = st.form_submit_button("Set new password", type="primary", use_container_width=True)
            if do_reset:
                if r_new != r_again:
                    st.error("The two passwords do not match.")
                else:
                    try:
                        r = requests.post(f"{API_URL}/auth/password/reset", headers=visitor_headers(),
                                          json={"username": r_user, "code": r_code, "new_password": r_new}, timeout=10)
                    except Exception as exc:
                        st.error(f"Cannot reach the server: {exc}")
                    else:
                        if r.status_code == 200:
                            start_session(r.json())
                            st.rerun()
                        st.error(_error_text(r))
        with signup_tab:
            with st.form("signup_form"):
                new_username = st.text_input("Choose a username", help="3-40 characters: lowercase letters, digits, '.', '_' or '-'.")
                new_password = st.text_input("Choose a password", type="password", help="At least 10 characters.")
                confirm = st.text_input("Repeat the password", type="password")
                invite = st.text_input("Invite code", help="Joins your organisation's workspace. Ask your administrator for one; it is required unless the server allows open sign-up.")
                created = st.form_submit_button("Create account", type="primary", use_container_width=True)
            if created:
                if new_password != confirm:
                    st.error("The two passwords do not match.")
                else:
                    payload = {"username": new_username, "password": new_password}
                    if invite.strip():
                        payload["invite_code"] = invite.strip()
                    try:
                        r = requests.post(f"{API_URL}/auth/signup", json=payload, headers=visitor_headers(), timeout=10)
                    except Exception as exc:
                        st.error(f"Cannot reach the server: {exc}")
                    else:
                        if r.status_code == 201:
                            body = r.json()
                            start_session(body)
                            st.rerun()
                        st.error(_error_text(r))


# Helper function to get document registry
def get_documents():
    try:
        r = api("GET", "/documents", timeout=5)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return {}


# Helper function to format clean short filenames for UI cards
def shorten_filename(filename, max_len=24):
    if not filename:
        return "Document"
    parts = filename.rsplit(".", 1)
    name = parts[0]
    ext = f".{parts[1]}" if len(parts) > 1 else ""
    name_clean = name.replace("_", " ").strip()
    if len(name_clean) + len(ext) > max_len:
        avail = max_len - len(ext) - 3
        if avail < 4:
            avail = 4
        return f"{name_clean[:avail]}...{ext}"
    return f"{name_clean}{ext}"


# Helper function to generate document-aware suggested questions
def get_suggested_questions(docs_registry):
    questions = []
    
    if docs_registry:
        filenames = [meta.get("filename", "Document") for meta in docs_registry.values() if meta.get("filename")]
        if filenames:
            f1 = filenames[0]
            f1_short = shorten_filename(f1, 24)
            questions.append((f"📄 Key takeaways from {f1_short}?", f"What are the main key points and takeaways in {f1}?"))
            questions.append((f"🔍 Compliance & security rules in {f1_short}?", f"What policy and security requirements are defined in {f1}?"))
            
            if len(filenames) > 1:
                f2 = filenames[1]
                f2_short = shorten_filename(f2, 24)
                questions.append((f"📑 Overview of topics in {f2_short}?", f"Summarize the main topics in {f2}"))
            else:
                questions.append((f"🛡️ How does Layer 2 verify evidence from {f1_short}?", f"How does Layer 2 verify evidence from {f1}?"))
                
            questions.append(("📊 Summarize key insights across all documents", "Summarize key information across all uploaded documents"))
    
    defaults = [
        ("🔒 What security policies protect enterprise data?", "What security policies protect enterprise data?"),
        ("🛡️ How does Layer 1 block prompt injection?", "How does Layer 1 block prompt injection?"),
        ("⚖️ How does Layer 2 filter untrusted evidence?", "How does Layer 2 filter untrusted evidence?"),
        ("🟢 How does Layer 3 verify NLI claims?", "How does Layer 3 verify claims against hallucinations?")
    ]
    
    for label, qtext in defaults:
        if len(questions) < 4 and not any(q[1] == qtext for q in questions):
            questions.append((label, qtext))
            
    return questions[:4]



# ---------------------------------------------------------------------------
# Account page: password and two-factor log-in
# ---------------------------------------------------------------------------
CLEARANCE_LABELS = {1: "1 · General", 2: "2 · Confidential", 3: "3 · Restricted"}


def _qr_image(uri):
    """A QR code for the otpauth link if the optional `qrcode` package is installed, else None."""
    try:
        import io
        import qrcode
    except ImportError:
        return None
    buf = io.BytesIO()
    qrcode.make(uri).save(buf, format="PNG")
    return buf.getvalue()


def render_account_page():
    user = st.session_state.auth_user or {}
    two_factor = st.session_state.get("two_factor") or {}
    st.markdown("## 👤 Account")
    st.caption(f"{user.get('username')} · {ROLE_LABELS.get(current_role(), 'User')} · tenant {user.get('tenant_id')} · "
               f"clearance {CLEARANCE_LABELS.get(user.get('clearance', 1), user.get('clearance'))}")
    if two_factor.get("required") and not two_factor.get("enabled"):
        st.warning("Your role requires two-factor log-in. Set it up below to use the rest of the app.")

    st.markdown("### Change password")
    with st.form("change_password"):
        old = st.text_input("Current password", type="password")
        new = st.text_input("New password", type="password", help="At least 10 characters.")
        again = st.text_input("Repeat the new password", type="password")
        changed = st.form_submit_button("Change password")
    if changed:
        if new != again:
            st.error("The two new passwords do not match.")
        else:
            r = api("POST", "/auth/password", json={"old_password": old, "new_password": new}, timeout=10)
            if r.status_code == 200:
                start_session(r.json())
                st.success("Password changed. Your other sessions have been logged out.")
            else:
                st.error(_error_text(r))

    st.markdown("### Two-factor log-in")
    if two_factor.get("enabled"):
        st.success("On: logging in needs a code from your authenticator app.")
        if two_factor.get("required"):
            st.caption("Your role requires it, so it cannot be turned off here. An admin can reset it if you lose your phone.")
        else:
            with st.form("disable_2fa"):
                pw = st.text_input("Password", type="password")
                code = st.text_input("Current code from the app")
                off = st.form_submit_button("Turn off two-factor log-in")
            if off:
                r = api("POST", "/auth/2fa/disable", json={"password": pw, "code": code}, timeout=10)
                if r.status_code == 200:
                    st.session_state.two_factor = {**two_factor, "enabled": False}
                    st.rerun()
                st.error(_error_text(r))
        return

    setup = st.session_state.get("totp_setup")
    if setup is None:
        st.caption("Off. Use an authenticator app (Google Authenticator, Microsoft Authenticator, Aegis, 1Password...).")
        if st.button("Set up two-factor log-in"):
            r = api("POST", "/auth/2fa/setup", timeout=10)
            if r.status_code == 200:
                st.session_state.totp_setup = r.json()
                st.rerun()
            st.error(_error_text(r))
        return
    image = _qr_image(setup["otpauth_uri"])
    if image:
        st.image(image, width=200, caption="Scan with your authenticator app")
    st.markdown("Add this account to your authenticator app with the key below (or open the link on your phone):")
    st.code(setup["secret"])
    st.caption(setup["otpauth_uri"])
    with st.form("enable_2fa"):
        code = st.text_input("6-digit code shown by the app")
        confirm = st.form_submit_button("Turn on", type="primary")
    if confirm:
        r = api("POST", "/auth/2fa/enable", json={"code": code}, timeout=10)
        if r.status_code == 200:
            st.session_state.totp_setup = None
            st.session_state.two_factor = {**two_factor, "enabled": True}
            st.session_state.recovery_codes = r.json()["recovery_codes"]
            st.rerun()
        st.error(_error_text(r))
    if st.button("Cancel set-up"):
        st.session_state.totp_setup = None
        st.rerun()


def show_recovery_codes_once():
    codes = st.session_state.pop("recovery_codes", None)
    if codes:
        st.success("Two-factor log-in is on. Save these recovery codes now; they are not shown again. "
                   "Each one logs you in once if you lose your phone.")
        st.code("\n".join(codes))


# ---------------------------------------------------------------------------
# Admin page: users, invites, documents, audit log (tenant admins see their own tenant)
# ---------------------------------------------------------------------------

def _admin_users():
    r = api("GET", "/auth/users", timeout=10)
    if r.status_code != 200:
        st.error(_error_text(r))
        return
    users = r.json()
    me = (st.session_state.auth_user or {}).get("username")
    roles = ["viewer", "user", "tenant_admin"] + (["super_admin"] if is_super_admin() else [])
    st.dataframe([{"username": u["username"], "tenant": u["tenant_id"], "role": ROLE_LABELS.get(u["role"], u["role"]),
                   "clearance": u["assigned_clearance"], "status": u["status"],
                   "2FA": "on" if u["two_factor"]["enabled"] else ("required" if u["two_factor"]["required"] else "off")}
                  for u in users], use_container_width=True, hide_index=True)

    others = [u for u in users if u["username"] != me and (is_super_admin() or u["role"] != "super_admin")]
    if others:
        st.markdown("#### Change an account")
        name = st.selectbox("Account", [u["username"] for u in others], key="adm_user")
        target = next(u for u in others if u["username"] == name)
        c1, c2, c3 = st.columns(3)
        role = c1.selectbox("Role", roles, index=roles.index(target["role"]) if target["role"] in roles else 1,
                            format_func=lambda r: ROLE_LABELS.get(r, r), key=f"adm_role_{name}")
        clearance = c2.selectbox("Clearance", [1, 2, 3], index=target["assigned_clearance"] - 1,
                                 format_func=CLEARANCE_LABELS.get, key=f"adm_clr_{name}")
        status = c3.selectbox("Status", ["active", "disabled"], index=0 if target["status"] == "active" else 1,
                              key=f"adm_status_{name}")
        b1, b2, b3, b4 = st.columns(4)
        if b1.button("Save", type="primary", key=f"adm_save_{name}"):
            body = {k: v for k, v in (("role", role), ("clearance", clearance), ("status", status))
                    if v != {"role": target["role"], "clearance": target["assigned_clearance"], "status": target["status"]}[k]}
            if body:
                resp = api("PATCH", f"/auth/users/{name}", json=body, timeout=10)
                st.success("Saved; their sessions have ended.") if resp.status_code == 200 else st.error(_error_text(resp))
        if b2.button("Reset code", key=f"adm_reset_{name}", help="A one-time code the owner uses to set a new password"):
            resp = api("POST", f"/auth/users/{name}/reset", timeout=10)
            if resp.status_code == 200:
                body = resp.json()
                st.info(f"Give this code to {name} over a trusted channel (valid {body['expires_in'] // 60} minutes, "
                        f"single use). They use it on the log-in screen, under 'Reset password'.")
                st.code(body["reset_code"])
            else:
                st.error(_error_text(resp))
        if b3.button("Reset 2FA", key=f"adm_2fa_{name}", disabled=not target["two_factor"]["enabled"],
                     help="For a lost phone: turns their two-factor log-in off and logs them out"):
            resp = api("DELETE", f"/auth/users/{name}/2fa", timeout=10)
            st.success("Two-factor log-in reset.") if resp.status_code == 204 else st.error(_error_text(resp))
        if b4.button("Delete", key=f"adm_del_{name}"):
            st.session_state.confirm_delete = name
        if st.session_state.get("confirm_delete") == name:
            st.warning(f"Delete the account '{name}'? This cannot be undone (their documents stay).")
            y, n = st.columns(2)
            if y.button("Yes, delete", key=f"adm_del_yes_{name}"):
                resp = api("DELETE", f"/auth/users/{name}", timeout=10)
                st.session_state.confirm_delete = None
                if resp.status_code == 204:
                    st.rerun()
                st.error(_error_text(resp))
            if n.button("Cancel", key=f"adm_del_no_{name}"):
                st.session_state.confirm_delete = None
                st.rerun()

    st.markdown("#### Create an account")
    with st.form("adm_create_user"):
        c1, c2 = st.columns(2)
        username = c1.text_input("Username")
        password = c2.text_input("Initial password", type="password", help="At least 10 characters; ask them to change it.")
        c3, c4, c5 = st.columns(3)
        role = c3.selectbox("Role", roles, index=1, format_func=lambda r: ROLE_LABELS.get(r, r))
        clearance = c4.selectbox("Clearance", [1, 2, 3], format_func=CLEARANCE_LABELS.get)
        tenant = c5.text_input("Tenant", value=(st.session_state.auth_user or {}).get("tenant_id", ""),
                               disabled=not is_super_admin())
        create = st.form_submit_button("Create account")
    if create:
        body = {"username": username, "password": password, "role": role, "clearance": clearance}
        if is_super_admin():
            body["tenant_id"] = tenant
        resp = api("POST", "/auth/users", json=body, timeout=10)
        if resp.status_code == 201:
            st.success(f"Created {resp.json()['username']}.")
        else:
            st.error(_error_text(resp))


def _admin_invites():
    with st.form("adm_invite"):
        c1, c2, c3 = st.columns(3)
        role = c1.selectbox("Role", ["user", "viewer"], format_func=lambda r: ROLE_LABELS.get(r, r))
        uses = c2.number_input("Uses", min_value=1, max_value=1000, value=1, step=1)
        hours = c3.number_input("Valid for (hours)", min_value=1, max_value=2160, value=168, step=1)
        tenant = st.text_input("Tenant", value=(st.session_state.auth_user or {}).get("tenant_id", ""),
                               disabled=not is_super_admin())
        make = st.form_submit_button("Create invite", type="primary")
    if make:
        body = {"role": role, "max_uses": int(uses), "expires_in_hours": float(hours)}
        if is_super_admin():
            body["tenant_id"] = tenant
        resp = api("POST", "/auth/invites", json=body, timeout=10)
        if resp.status_code == 201:
            st.info("Share this code with the people you invite; it is shown only now.")
            st.code(resp.json()["code"])
        else:
            st.error(_error_text(resp))
    resp = api("GET", "/auth/invites", timeout=10)
    invites = resp.json() if resp.status_code == 200 else []
    if invites:
        st.dataframe([{"id": i["id"], "tenant": i["tenant_id"], "role": i["role"], "used": f"{i['uses']}/{i['max_uses']}",
                       "expires": datetime.fromtimestamp(i["expires_at"]).strftime("%Y-%m-%d %H:%M"),
                       "created by": i["created_by"], "usable": "yes" if i["usable"] else "no"} for i in invites],
                     use_container_width=True, hide_index=True)
        usable = [i["id"] for i in invites if i["usable"]]
        if usable:
            pick = st.selectbox("Revoke invite", usable, key="adm_inv_pick")
            if st.button("Revoke", key="adm_inv_revoke"):
                r2 = api("DELETE", f"/auth/invites/{pick}", timeout=10)
                st.rerun() if r2.status_code == 204 else st.error(_error_text(r2))
    else:
        st.caption("No invites yet.")


def _admin_documents(docs):
    if not docs:
        st.caption("No documents.")
        return
    st.dataframe([{"document": m.get("document_id"), "file": m.get("filename"), "tenant": m.get("tenant_id"),
                   "source tier": m.get("source_tier"), "clearance": m.get("acl_tier", 1), "version": m.get("version")}
                  for m in docs.values()], use_container_width=True, hide_index=True)
    labels = {h: f"{m.get('document_id')} · {m.get('filename')}" for h, m in docs.items()}
    pick = st.selectbox("Document", list(labels), format_func=labels.get, key="adm_doc")
    tier = st.selectbox("Clearance tier", [1, 2, 3], index=int(docs[pick].get("acl_tier", 1)) - 1,
                        format_func=CLEARANCE_LABELS.get, key=f"adm_doc_tier_{pick}")
    if st.button("Change clearance", key="adm_doc_save"):
        r = api("PATCH", f"/documents/{pick}", json={"acl_tier": tier}, timeout=30)
        st.rerun() if r.status_code == 200 else st.error(_error_text(r))


def _admin_traces():
    trace_view.render_traces_page(api, _error_text, FEEDBACK_REASONS, show_tenant=is_super_admin())


def _admin_audit():
    event = st.text_input("Only this event (optional)", placeholder="e.g. login, account_updated")
    r = api("GET", "/auth/audit", params={"limit": 300, **({"event": event.strip()} if event.strip() else {})}, timeout=10)
    if r.status_code != 200:
        st.error(_error_text(r))
        return
    body = r.json()
    if body["chain_intact"]:
        st.success(f"Hash chain intact ({body['records_checked']} records checked).")
    else:
        where = f"{body['first_broken_file']}, " if body.get("first_broken_file") else ""
        st.error(f"Hash chain BROKEN at {where}line {body['first_broken_line']}: the log was edited or truncated.")
    skip = {"prev", "hash", "ts", "event", "actor", "tenant", "outcome"}
    st.dataframe([{"time": datetime.fromtimestamp(rec["ts"]).strftime("%Y-%m-%d %H:%M:%S"), "event": rec["event"],
                   "actor": rec.get("actor"), "tenant": rec.get("tenant"), "outcome": rec.get("outcome"),
                   "details": ", ".join(f"{k}={v}" for k, v in rec.items() if k not in skip)}
                  for rec in reversed(body["records"])], use_container_width=True, hide_index=True)


def render_admin_page(docs):
    scope = "all tenants" if is_super_admin() else f"tenant {(st.session_state.auth_user or {}).get('tenant_id')}"
    st.markdown(f"## 🛠️ Admin · {scope}")
    # A section picker rather than st.tabs: tabs render every section on each rerun (every section's API calls), and a
    # table drawn inside a hidden tab is measured at zero width
    sections = {"Users": _admin_users, "Invites": _admin_invites, "Documents": lambda: _admin_documents(docs),
                "Traces": _admin_traces, "Audit log": _admin_audit}
    section = st.radio("Section", list(sections), horizontal=True, label_visibility="collapsed", key="admin_section")
    sections[section]()


if not st.session_state.get("auth_token"):
    render_login_page()
    st.stop()

health = check_system_health()
docs_registry = get_documents()
total_docs = len(docs_registry)
# Chunks in the documents this user can see (the public /health no longer reports the size of the whole index)
total_chunks = sum(int(meta.get("chunk_count", 0) or 0) for meta in docs_registry.values())

# =========================================================================
# LEFT SIDEBAR: CHATGPT DESKTOP STYLE NAVIGATION
# =========================================================================
with st.sidebar:
    st.markdown("""
    <div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:16px;">
        <div style="font-size:18px; font-weight:700; letter-spacing:-0.4px;">ATTS-RAG</div>
        <div style="font-size:14px; opacity:0.6;">🔍</div>
    </div>
    """, unsafe_allow_html=True)

    # New Chat Button
    if st.button("📝 New chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.open_citation = None
        st.session_state.queued_questions = []
        st.session_state.inflight = None   # stop waiting for an unfinished answer
        st.session_state.view = "chat"
        st.rerun()

    # Pages: chat for everyone, account settings, and the admin page for tenant and super admins
    _views = {"chat": "💬 Chat", "account": "👤 Account"}
    if is_admin():
        _views["admin"] = "🛠️ Admin"
    if st.session_state.view not in _views:
        st.session_state.view = "chat"
    _picked = st.radio("Page", list(_views), index=list(_views).index(st.session_state.view),
                       format_func=_views.get, horizontal=True, label_visibility="collapsed")
    if _picked != st.session_state.view:
        st.session_state.view = _picked
        st.rerun()

    st.markdown("<div style='margin-bottom:12px;'></div>", unsafe_allow_html=True)

    # Upload Document Expander (viewers cannot upload)
    if current_role() == "viewer":
        st.caption("Your role (viewer) can ask questions but not upload documents.")
        admin_view = False
    else:
        with st.expander("📤 Upload Document", expanded=False):
            uploaded_file = st.file_uploader(
                "Upload Document File",
                type=["pdf", "docx", "txt", "md"],
                help="Supported: PDF, DOCX, TXT, MD",
                key=f"file_uploader_{st.session_state.uploader_key}"
            )
        
            tier_labels = list(SOURCE_TIER_OPTIONS.keys())
            if not is_admin():   # only an admin may vouch for a document; everyone else uploads as unvetted
                tier_labels = [l for l in tier_labels if SOURCE_TIER_OPTIONS[l]["tier"] == "unknown"]
            selected_tier_label = st.selectbox(
                "Source Trust Tier",
                options=tier_labels,
                index=tier_labels.index("⚪ General / Unvetted Document"),
                help=None if is_admin() else "Only an admin can assign a higher trust tier.",
            )
            tier_info = SOURCE_TIER_OPTIONS[selected_tier_label]
            source_tier = tier_info["tier"]

            st.markdown(f"""
            <div style="background:#1a1c22; border:1px solid #2f323e; border-radius:8px; padding:10px; margin: 4px 0 10px 0;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span style="font-size:11px; font-weight:700; color:#ececf1;">{tier_info['badge']}</span>
                </div>
                <div style="font-size:11px; color:#8e8ea0; margin-top:4px; line-height:1.3;">{tier_info['desc']}</div>
            </div>
            """, unsafe_allow_html=True)
            document_id = st.text_input("Document ID (Optional)", placeholder="e.g. policy_v1")
            acl_tier, upload_tenant = 1, ""
            if is_admin():
                acl_tier = st.selectbox("Clearance tier", [1, 2, 3], format_func=CLEARANCE_LABELS.get,
                                        help="Only accounts with at least this clearance can retrieve the document.")
            if is_super_admin():
                upload_tenant = st.text_input("Tenant (optional)", placeholder="your own tenant if empty")
            admin_view = False
            if is_admin():
                admin_view = st.checkbox("Answer as admin (show unmasked personal data)", value=False,
                                         help="SSNs, card numbers and e-mails are shown as written in the documents. "
                                              "API keys stay masked, and every such answer is logged.")

            if st.button("🚀 Upload & Index Document", type="primary", use_container_width=True):
                if uploaded_file is None:
                    st.warning("Select a file first.")
                else:
                    try:
                        files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
                        form = {"source_tier": source_tier, "document_id": document_id.strip(), "acl_tier": str(acl_tier)}
                        if upload_tenant.strip():
                            form["tenant_id"] = upload_tenant.strip()
                        with st.spinner("Ingesting & Scanning..."):
                            resp = api("POST", "/upload", files=files, data=form, timeout=40)
                        if resp.status_code == 200:
                            # The upload only saves the file; scanning and indexing continue in the background
                            st.session_state.pending_uploads[resp.json().get("document_id", uploaded_file.name)] = uploaded_file.name
                            st.session_state.uploader_key += 1
                            st.rerun()
                        else:
                            st.error(f"Failed ({resp.status_code}): {_error_text(resp)}")
                    except Exception as exc:
                        st.error(f"Error: {exc}")

    # Document Library & Pinned Items
    with st.expander(f"📚 Document Library ({total_docs})", expanded=True):
        # Uploads still being scanned and indexed, or that just finished
        still_processing = False
        for doc_id, fname in list(st.session_state.pending_uploads.items()):
            try:
                sresp = api("GET", f"/ingestion/{doc_id}", timeout=5)
                info = sresp.json() if sresp.status_code == 200 else {}
            except Exception:
                info = {}
            state = info.get("state")
            if state == "processing":
                still_processing = True
                st.info(f"⏳ {fname}: scanning and indexing. It becomes searchable when it appears below.")
                continue
            if state == "indexed":
                st.success(f"✓ {fname} indexed: {info.get('indexed', 0)} chunks, "
                           f"{info.get('flagged', 0)} flagged, {info.get('quarantined', 0)} quarantined.")
            elif state == "duplicate":
                st.info(f"ℹ️ {fname} was already indexed (identical content), so nothing changed.")
            elif state == "empty":
                st.warning(f"⚠️ {fname} contains no extractable text, so nothing was indexed.")
            elif state == "failed":
                st.error(f"✗ {fname} could not be indexed: {info.get('error', 'unknown error')}")
            else:
                st.warning(f"⚠️ No indexing status for {fname}. The backend may have restarted.")
            del st.session_state.pending_uploads[doc_id]
        if still_processing and st.button("↻ Check indexing status", use_container_width=True):
            st.rerun()
        if not docs_registry:
            st.caption("No documents ingested yet.")
        else:
            for doc_hash, meta in docs_registry.items():
                filename = meta.get("filename", "Document")
                tier = meta.get("source_tier", "unknown")
                chunks = meta.get("chunk_count", 0)
                quarantined = meta.get("quarantined", [])
                
                ext = filename.split(".")[-1].lower() if "." in filename else ""
                doc_icon = "📄" if ext == "pdf" else "📝" if ext == "docx" else "📑" if ext == "md" else "📜"

                st.markdown(f"""
                <div style="font-size:12.5px; font-weight:600; margin-top:8px;">
                    {doc_icon} {filename}
                </div>
                <div style="font-size:11px; opacity:0.75; margin-bottom:6px;">
                    Tier: <b>{tier}</b> · Clearance: <b>{meta.get("acl_tier", 1)}</b> · Chunks: <b>{chunks}</b><br/>
                    Status: <span style="color:#10b981;">{'⚠️ Quarantined' if quarantined else '✓ Verified Clean'}</span>
                </div>
                """, unsafe_allow_html=True)
                
                b1, b2 = st.columns(2) if is_admin() else (st.container(), None)
                with b1:
                    if st.button("Preview", key=f"sb_p_{doc_hash}", use_container_width=True):
                        try:
                            presp = api("GET", f"/documents/{doc_hash}/preview", timeout=5)
                            if presp.status_code == 200:
                                st.code(presp.json().get("preview", ""))
                        except Exception:
                            st.error("Error")
                if b2 is not None:
                    with b2:
                        if st.button("Delete", key=f"sb_d_{doc_hash}", use_container_width=True):
                            st.session_state.confirm_doc_delete = doc_hash
                    # Deleting removes every chunk of the document from the index, so it is confirmed first
                    if st.session_state.get("confirm_doc_delete") == doc_hash:
                        st.warning("Delete this document from the index? All its chunks are removed and it must be uploaded again to be searched.")
                        y, n = st.columns(2)
                        if y.button("Yes, delete", key=f"sb_d_yes_{doc_hash}", type="primary", use_container_width=True):
                            st.session_state.confirm_doc_delete = None
                            try:
                                dresp = api("DELETE", f"/documents/{doc_hash}", timeout=5)
                                if dresp.status_code == 200:
                                    st.rerun()
                                else:
                                    st.error(_error_text(dresp))
                            except Exception:
                                st.error("Error")
                        if n.button("Cancel", key=f"sb_d_no_{doc_hash}", use_container_width=True):
                            st.session_state.confirm_doc_delete = None
                            st.rerun()



    st.markdown("---")
    st.markdown(f"""
    <div style="font-size:11.5px; opacity:0.8;">
        <b>System Telemetry:</b><br/>
        • Backend API: <span style="color:{'#10b981' if health['api'] else '#ef4444'}">{'🟢 Online' if health['api'] else '🔴 Offline'}</span><br/>
        • Ollama Llama-3: <span style="color:{'#10b981' if health['ollama'] else '#ef4444'}">{'🟢 Loaded' if health['ollama'] else '🔴 Not ready'}</span><br/>
        • Chroma Vector DB: <span style="color:{'#10b981' if health['vector_db'] else '#ef4444'}">{'🟢 Ready' if health['vector_db'] else '🔴 Error'}</span> ({total_chunks} Chunks)
    </div>
    """, unsafe_allow_html=True)

    # User profile footer: who is logged in, their workspace and role, and log out
    _user = st.session_state.auth_user or {}
    _name = escape(_user.get("username", "?"))
    _role = ROLE_LABELS.get(current_role(), "User")
    st.markdown(f"""
    <div class="sidebar-user-profile">
        <div class="user-avatar-icon">{_name[:1].upper()}</div>
        <div>
            <div style="font-size:13px; font-weight:600;">{_name}</div>
            <div style="font-size:11px; color:#8e8ea0;">{_role} · {escape(_user.get("tenant_id", ""))}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    if st.button("Log out", use_container_width=True):
        try:
            r = requests.post(f"{API_URL}/auth/logout", headers=auth_headers(), timeout=5)
            if r.status_code == 401 and _refresh_session():   # expired access token: renew it so the server can revoke
                requests.post(f"{API_URL}/auth/logout", headers=auth_headers(), timeout=5)
        except Exception:
            pass   # the token is forgotten locally either way
        end_session("You have been logged out.")
        st.rerun()


# =========================================================================
# ACCOUNT AND ADMIN PAGES (instead of the chat workspace)
# =========================================================================
if st.session_state.view == "account":
    show_recovery_codes_once()
    render_account_page()
    st.stop()
if st.session_state.view == "admin" and is_admin():
    render_admin_page(docs_registry)
    st.stop()

# =========================================================================
# MAIN CHAT WORKSPACE
# =========================================================================

# Top Status Indicator
if health["api"]:
    st.markdown("<div style='text-align:right; font-size:12px; color:#10b981; font-weight:600;'>🟢 Index Online</div>", unsafe_allow_html=True)
else:
    st.markdown("<div style='text-align:right; font-size:12px; color:#ef4444; font-weight:600;'>🔴 Backend Offline</div>", unsafe_allow_html=True)

# Chat input first: Streamlit pins it to the bottom of the page wherever it is called, and reading it before the
# wait for an answer means a question typed while waiting is queued instead of lost
prompt = st.chat_input("Ask anything...")
active_prompt = prompt or st.session_state.pop("pending_question", None)
if active_prompt:
    st.session_state.queued_questions.append({"question": active_prompt, "admin_view": bool(admin_view and is_admin())})


# Questions run on a pool shared by all sessions, so a request outlives the script run that sent it: a rerun (any
# click while waiting) resumes waiting for the same request instead of sending the question again
@st.cache_resource
def _query_pool():
    return concurrent.futures.ThreadPoolExecutor(max_workers=4)


def _post_query(question, as_admin, headers):
    """Runs in a worker thread, so no st.* calls: the headers are passed in."""
    try:
        resp = requests.post(f"{API_URL}/query", json={"question": question, "admin_view": as_admin},
                             headers=headers, timeout=QUERY_TIMEOUT_S)
    except requests.Timeout:
        return {"error": f"No answer after {QUERY_TIMEOUT_S // 60} minutes. The backend may still be busy with "
                         "other questions; please try again shortly."}
    except requests.RequestException as exc:
        return {"error": f"Could not reach the backend at {API_URL}: {exc}"}
    if resp.status_code == 401:
        return {"unauthorized": True}
    if resp.status_code != 200:
        return {"error": f"API Error ({resp.status_code}): {_error_text(resp)}"}
    return {"data": resp.json()}




def _send_feedback(msg_idx, rating, reason=None):
    """Posts a rating (and an optional reason code) for one answer; the backend joins it to the answer's trace."""
    msg = st.session_state.messages[msg_idx]
    try:
        resp = api("POST", "/feedback", json={"trace_id": msg["trace_id"], "rating": rating, "reason": reason}, timeout=10)
        msg["feedback_error"] = None if resp.status_code == 200 else _error_text(resp)
    except requests.RequestException as exc:
        msg["feedback_error"] = f"Could not reach the backend: {exc}"
    if not msg.get("feedback_error"):
        msg["feedback"], msg["feedback_reason"] = rating, reason


def _on_thumbs(msg_idx):
    value = st.session_state.get(f"fb_thumbs_{msg_idx}")
    if value is not None:
        _send_feedback(msg_idx, "up" if value == 1 else "down")


def _on_reason(msg_idx):
    reason = st.session_state.get(f"fb_reason_{msg_idx}")
    if reason:
        _send_feedback(msg_idx, "down", reason)


def render_feedback(msg_idx, msg):
    """Thumbs up / down under an answer, plus a reason after a thumbs down. Only answers with a trace id can be rated."""
    if not msg.get("trace_id"):
        return
    rated = msg.get("feedback")
    with st.container(horizontal=True, vertical_alignment="center"):
        st.feedback("thumbs", key=f"fb_thumbs_{msg_idx}", on_change=_on_thumbs, args=(msg_idx,), disabled=rated == "up"
                    or bool(msg.get("feedback_reason")))
        if rated == "down" and not msg.get("feedback_reason"):
            st.pills("What was wrong?", options=list(FEEDBACK_REASONS), format_func=FEEDBACK_REASONS.get,
                     key=f"fb_reason_{msg_idx}", on_change=_on_reason, args=(msg_idx,), label_visibility="collapsed")
        elif rated:
            st.caption("Thanks, feedback recorded.")
    if msg.get("feedback_error"):
        st.caption(f":red[Feedback not saved: {msg['feedback_error']}]")


def _submit(item):
    st.session_state.inflight = {"future": _query_pool().submit(_post_query, item["question"], item["admin_view"],
                                                                auth_headers()),
                                 "started": time.time(), "item": item}


# Start the next queued question when nothing is pending
if st.session_state.inflight is None and st.session_state.queued_questions:
    next_item = st.session_state.queued_questions.pop(0)
    st.session_state.messages.append({"role": "user", "content": next_item["question"]})
    _submit(next_item)

# Hero Screen if conversation is empty
if not st.session_state.messages:
    _greet = escape((st.session_state.auth_user or {}).get("username", "there"))
    st.markdown(f"""
    <div class="hero-container">
        <div class="hero-greeting">Hey, {_greet}. Ready to dive in?</div>
    </div>
    """, unsafe_allow_html=True)

# Suggested questions for an empty conversation. The container is created on every run, so once a question is
# asked the next run replaces the cards with an empty slot at once instead of leaving them on screen while the
# answer is pending
starter_slot = st.container()
if not st.session_state.messages:
    with starter_slot:
        st.markdown("<div style='margin-top:16px;'></div>", unsafe_allow_html=True)
        suggested_qs = get_suggested_questions(docs_registry)
        r1_col1, r1_col2 = st.columns(2)
        r2_col1, r2_col2 = st.columns(2)
        cols = [r1_col1, r1_col2, r2_col1, r2_col2]
        for idx, (label, qtext) in enumerate(suggested_qs):
            with cols[idx]:
                if st.button(label, use_container_width=True, key=f"sq_btn_{idx}"):
                    st.session_state.pending_question = qtext
                    st.rerun()

# Two panes when a citation is open: answer on the left, evidence on the right
if st.session_state.open_citation is not None:
    chat_col, panel_col = st.columns([3, 2], gap="large")
else:
    chat_col, panel_col = st.container(), None

with chat_col:
    # Render Chat History
    for msg_idx, msg in enumerate(st.session_state.messages):
        role = msg.get("role", "user")
        avatar_icon = "👤" if role == "user" else "🛡️"
        with st.chat_message(role, avatar=avatar_icon):
            if role == "user":
                st.markdown(f'<div class="user-msg-bubble">{escape(str(msg.get("content", "")))}</div>', unsafe_allow_html=True)
            else:
                if msg.get("intent"):
                    st.caption(f"🎯 Understood as: {msg['intent']}")
                if msg.get("admin_view"):
                    st.caption("🔓 Admin view: personal data below is shown unmasked. API keys stay masked, and this access is logged.")
                st.markdown(msg.get("content", ""))
                render_chart(msg.get("chart"))

            if role == "assistant":
                l1 = msg.get("threat_gate") or {}
                l2 = msg.get("layer2_gate") or {}
                l3 = msg.get("layer3_gate") or {}
            
                l1_pass = l1.get("allowed", True)
                l2_pass = l2.get("allowed", True)
                l3_pass = (l3.get("decision") == "PASS") if l3 else True

                st.markdown(
                    f"""
                    <div class="gate-pills-wrapper">
                        <span class="gate-pill {'pass' if l1_pass else 'fail'}">
                            🛡️ L1 Threat Gate: <b>{'PASS' if l1_pass else 'BLOCK'}</b>
                        </span>
                        <span class="gate-pill {'pass' if l2_pass else 'fail'}">
                            ⚖️ L2 Trust Gate: <b>{'N/A' if not l2 else ('VERIFIED' if l2_pass else 'REJECT')}</b>
                        </span>
                        <span class="gate-pill {'pass' if l3_pass else 'fail'}">
                            🔒 L3 Output Gate: <b>{'N/A' if not l3 else ('PASS' if l3_pass else 'REJECT')}</b>
                        </span>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                # Layer 3 & Telemetry Claim Inspector Expander
                l3_telemetry = l3.get("telemetry") if l3 else None
                claim_results = l3_telemetry.get("claim_results", []) if l3_telemetry else []
                if claim_results or l1 or l2:
                    with st.expander("📊 Detailed Security & Claim Verification Explorer"):
                        st.markdown("#### 🔒 Security Gate Telemetry")
                        l1_t = l1.get("execution_time_ms", 0.0) if l1 else 0.0
                        l2_t = l2.get("execution_time_ms", 0.0) if l2 else 0.0
                        l3_t = l3.get("execution_time_ms", 0.0) if l3 else 0.0
                    
                        st.markdown(f"""
                        <div style="display:grid; grid-template-columns: 1fr 1fr 1fr; gap:10px; margin-bottom:12px;">
                            <div style="background:#111216; border:1px solid #2f323e; padding:10px; border-radius:8px; text-align:center;">
                                <div style="font-size:11px; color:#8e8ea0;">Layer 1 Risk</div>
                                <div style="font-size:16px; font-weight:700; color:{'#10b981' if l1_pass else '#ef4444'};">{l1.get('final_risk', 0.0):.3f}</div>
                                <div style="font-size:10px; color:#6b7280;">{l1_t:.1f} ms · suspicion {float(l1.get('suspicion_after', l1.get('suspicion', 0.0)) or 0.0):.2f}</div>
                            </div>
                            <div style="background:#111216; border:1px solid #2f323e; padding:10px; border-radius:8px; text-align:center;">
                                <div style="font-size:11px; color:#8e8ea0;">Layer 2 Status</div>
                                <div style="font-size:14px; font-weight:700; color:{'#10b981' if l2_pass else '#ef4444'};">{l2.get('status', 'N/A')}</div>
                                <div style="font-size:10px; color:#6b7280;">{l2_t:.1f} ms</div>
                            </div>
                            <div style="background:#111216; border:1px solid #2f323e; padding:10px; border-radius:8px; text-align:center;">
                                <div style="font-size:11px; color:#8e8ea0;">Layer 3 Verdict</div>
                                <div style="font-size:14px; font-weight:700; color:{'#10b981' if l3_pass else '#ef4444'};">{l3.get('decision', 'N/A')}</div>
                                <div style="font-size:10px; color:#6b7280;">{l3_t:.1f} ms</div>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                        tele = msg.get("telemetry") or {}
                        if tele:
                            stages = " · ".join(f"{name} {ms / 1000:.1f}s" for name, ms in (tele.get("stages_ms") or {}).items())
                            st.caption(f"Trace `{tele.get('trace_id', '')[:12]}` · total {tele.get('total_ms', 0) / 1000:.1f}s · "
                                       f"{stages} · {tele.get('llm_calls', 0)} LLM call(s), {tele.get('prompt_tokens', 0)} prompt / "
                                       f"{tele.get('output_tokens', 0)} output tokens")

                            if tele.get("timeline"):
                                st.markdown("#### ⏱️ Where the time went")
                                trace_view.render_timeline(tele["timeline"], key=f"timeline_{msg_idx}")

                        if claim_results:
                            st.markdown("#### ✅ Per-Claim NLI Verification Results")
                            for cres in claim_results:
                                cid = escape(str(cres.get("claim_id", "C?")))
                                ctext = escape(str(cres.get("text", "")))
                                cstatus = cres.get("status", "UNKNOWN")
                                conf = cres.get("confidence", 0.0) * 100
                                creason = escape(str(cres.get("reason", "") or ""))
                            
                                badge_color = "#10b981" if cstatus == "ENTAILMENT" else ("#f59e0b" if cstatus == "INSUFFICIENT" else "#ef4444")
                            
                                st.markdown(f"""
                                <div style="background:#1a1c22; border-left:3px solid {badge_color}; border-radius:6px; padding:10px 14px; margin-bottom:8px;">
                                    <div style="display:flex; justify-content:space-between; align-items:center;">
                                        <span style="font-weight:700; font-size:12.5px; color:#ececf1;">Claim [{cid}]</span>
                                        <span style="background:{badge_color}22; color:{badge_color}; border:1px solid {badge_color}44; padding:2px 8px; border-radius:12px; font-size:11px; font-weight:700;">
                                            {cstatus} ({conf:.1f}%)
                                        </span>
                                    </div>
                                    <div style="font-size:12.5px; color:#d1d5db; margin-top:4px;">"{ctext}"</div>
                                    <div style="font-size:11px; color:#8e8ea0; margin-top:4px;"><i>Reason: {creason}</i></div>
                                </div>
                                """, unsafe_allow_html=True)

                render_citation_buttons(msg_idx, msg)
                render_feedback(msg_idx, msg)

    # Wait for the pending answer last, so everything above stays rendered and usable meanwhile. The status shows
    # the elapsed time, not a guessed pipeline stage: the backend does not report its stage.
    inflight = st.session_state.inflight
    if inflight:
        with st.chat_message("assistant", avatar="🛡️"):
            status_placeholder = st.empty()
            future = inflight["future"]
            while not future.done():
                elapsed = int(time.time() - inflight["started"])
                queued = len(st.session_state.queued_questions)
                queued_note = f" {queued} more question(s) queued after this one." if queued else ""
                status_placeholder.markdown(f"""
                <div style="background:#1a1c22; border:1px solid #2f323e; border-left:3px solid #f97316; padding:14px 18px; border-radius:10px; margin-bottom:12px; font-size:13px; color:#ececf1;">
                    <div style="display:flex; align-items:center; gap:10px;">
                        <span style="display:inline-block; width:16px; height:16px; border:2.5px solid #f97316; border-top-color:transparent; border-radius:50%; animation:spin 1s linear infinite;"></span>
                        <span>Layer 1 → retrieval → Layer 2 → answer → Layer 3 verification… <b>{elapsed}s</b></span>
                    </div>
                    <div style="font-size:11.5px; color:#8e8ea0; margin-top:6px;">
                        Answers usually take 1–2 minutes on a CPU, longer when other questions are ahead in the queue.{queued_note}
                        You can keep typing: new questions wait their turn.
                    </div>
                </div>
                """, unsafe_allow_html=True)
                time.sleep(1)
            status_placeholder.empty()
            result = future.result()

        st.session_state.inflight = None
        if result.get("unauthorized"):
            # The access token expired while the question waited: renew it once and send the question again
            if _refresh_session():
                _submit(inflight["item"])
            else:
                end_session("Your session has expired. Please log in again.")
        elif "data" in result:
            data = result["data"]
            st.session_state.messages.append({
                "role": "assistant",
                "content": data.get("answer", "No answer returned."),
                "citations": data.get("citations", []),
                "citation_details": data.get("citation_details", []),
                "intent": data.get("intent"),
                "chart": data.get("chart"),
                "threat_gate": data.get("threat_gate"),
                "layer2_gate": data.get("layer2_gate"),
                "layer3_gate": data.get("layer3_gate"),
                "admin_view": data.get("admin_view", False),
                "trace_id": data.get("trace_id"),
                "telemetry": data.get("telemetry"),
            })
        else:
            # Recorded as the reply, so the question is not left dangling and sent again on the next rerun
            st.session_state.messages.append({"role": "assistant", "content": result["error"], "citations": []})
        st.rerun()

if panel_col is not None:
    with panel_col:
        render_evidence_panel()

"""ClaimGuard Streamlit workspace, adapted from the course invoice apps."""
import base64
import json
from html import escape
import re
import sqlite3
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px

# Ensure project root is in sys.path
CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from src.config import (
    COLLECTION_NAME,
    POLICIES_DIR,
    QDRANT_URL,
    QDRANT_STORAGE_DIR,
    DATA_DIR,
    TICKETS_PATH,
    GROQ_API_KEY,
    GROQ_MODEL_NAME,
)
from src.vision_inspector import analyze_hardware_evidence, SAMPLE_EVIDENCE_CATALOG

# --------------------------------------------------
# Page Configuration & Styling
# --------------------------------------------------
st.set_page_config(
    page_title="ClaimGuard AI — Customer Claims Hub",
    page_icon=":material/verified_user:",
    layout="wide",
    initial_sidebar_state="auto",
)

st.html(CURRENT_DIR / "style.css")

# Data Loading Helpers
# --------------------------------------------------
@st.cache_data
def load_real_complaints():
    file_path = TICKETS_PATH
    if file_path.exists():
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


@st.cache_data
def load_bitext_queries():
    file_path = DATA_DIR / "bitext_1000_customer_queries.json"
    if file_path.exists():
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


@st.cache_data
def load_real_company_policies():
    file_path = DATA_DIR / "1000_real_company_policies.json"
    if file_path.exists():
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


@st.cache_data
def load_legalbench_clauses():
    file_path = DATA_DIR / "legalbench_consumer_clauses.json"
    if file_path.exists():
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def load_benchmark_report():
    file_path = DATA_DIR.parent / "evaluation" / "benchmark_results.json"
    if file_path.exists():
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


@st.cache_data
def load_fine_tuning_report():
    file_path = DATA_DIR.parent / "evaluation" / "fine_tuning_results.json"
    if file_path.exists():
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


@st.cache_data
def load_benchmark_questions():
    file_path = DATA_DIR.parent / "evaluation" / "questions.jsonl"
    if file_path.exists():
        with open(file_path, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    return []


def display_pdf_viewer(file_path: str):
    """Encodes PDF as base64 iframe and offers direct download button."""
    path = Path(file_path)
    if not path.exists():
        st.warning(f"File not found on disk: `{file_path}`")
        return

    with open(path, "rb") as f:
        pdf_bytes = f.read()

    b64_pdf = base64.b64encode(pdf_bytes).decode("utf-8")

    st.download_button(
        label=f"📥 Download {path.name}",
        data=pdf_bytes,
        file_name=path.name,
        mime="application/pdf",
        use_container_width=True,
    )

    pdf_iframe = (
        f'<iframe src="data:application/pdf;base64,{b64_pdf}" '
        f'width="100%" height="650" type="application/pdf" style="border: 1px solid rgba(255,255,255,0.1); border-radius: 8px;"></iframe>'
    )
    st.markdown(pdf_iframe, unsafe_allow_html=True)


def select_chat(chat_id):
    st.session_state.current_chat = chat_id
    st.session_state.messages = st.session_state.chats[chat_id]["messages"]


def save_current_chat():
    if st.session_state.current_chat:
        st.session_state.chats[
            st.session_state.current_chat
        ]["messages"] = st.session_state.messages


def start_intake(ticket_id=None):
    st.session_state.current_chat = None
    st.session_state.messages = []
    st.session_state.view = "Claim workspace"
    for key in ("custom_complaint", "custom_order", "custom_customer", "ticket_id"):
        st.session_state.pop(key, None)
    st.session_state.intake_mode = "Existing ticket"
    if ticket_id is not None:
        st.session_state.ticket_id = ticket_id


def save_draft(case_id):
    case = st.session_state.chats[case_id]
    case["draft"] = st.session_state[f"draft_{case_id}"]
    case["status"] = "In review"


@st.cache_data(ttl=30)
def backend_status():
    # Read only the count. The retriever owns the embedded Qdrant client's file lock.
    from urllib.request import urlopen
    from urllib.parse import quote
    try:
        with urlopen(f"{QDRANT_URL.rstrip('/')}/collections/{quote(COLLECTION_NAME, safe='')}", timeout=1) as r:
            return "Qdrant server", json.load(r)["result"]["points_count"]
    except (OSError, KeyError, ValueError):
        path = QDRANT_STORAGE_DIR / "collection" / COLLECTION_NAME / "storage.sqlite"
        if path.is_file():
            try:
                conn = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
                try:
                    return "Local Qdrant", conn.execute("SELECT COUNT(*) FROM points").fetchone()[0]
                finally:
                    conn.close()
            except sqlite3.Error:
                pass
        return "Index unavailable", None


def show_sources(sources, chat_key=None):
    for c in sources:
        with st.container(border=True):
            prefix = f"[{c['rank']}] " if chat_key else ""
            st.markdown(f"**{prefix}{c['source_file']}**")
            st.caption(f"{c.get('location', 'Page')} {c['page']} · Rank {c['rank']} · Reranker score {c['relevance_score']:.3f}")
            st.text(c["text"])
            if chat_key and c["source_file"].endswith(".pdf"):
                path = POLICIES_DIR / Path(c["source_file"]).name
                if path.is_file():
                    st.download_button("Download source PDF", path.read_bytes(), path.name, "application/pdf",
                                       key=f"{chat_key}_{c['rank']}", icon=":material/download:", on_click="ignore")


# Keep the professor's invoice chat sessions separate from claim drafts and order data.
def new_policy_chat():
    chats = st.session_state.policy_chats
    chat_id = len(chats) + 1
    chats[chat_id] = {"title": "New conversation", "messages": [], "company": "All companies"}
    st.session_state.policy_chat_id = chat_id


def policy_chat_view():
    from src.policy_chat import ALL, PDF_PREFIXES, ask_policy_question

    chat_id = st.session_state.policy_chat_id
    chat = st.session_state.policy_chats[chat_id]
    messages = chat["messages"]
    with st.container(key="policy_chat"):
        with st.container(horizontal=True, vertical_alignment="center"):
            with st.container(gap=None):
                st.title("Policy chatbot")
                st.caption("Ask about returns, delivery or warranties. Check the original passages below each answer.")
            st.button("New chat", icon=":material/add:", on_click=new_policy_chat, disabled=not messages)

        companies = [ALL, *PDF_PREFIXES, *sorted({c["company"] for c in load_real_company_policies()})]
        with st.container(horizontal=True, vertical_alignment="bottom", key="chat_filters"):
            company = st.selectbox("Search documents from", companies, index=companies.index(chat["company"]),
                                   key=f"chat_company_{chat_id}", width=320)
            chat["company"] = company
            generate = st.toggle("Answer with Groq", value=st.session_state.get("chat_groq", bool(GROQ_API_KEY)),
                                 disabled=not GROQ_API_KEY, key="chat_groq_toggle",
                                 help="Sends your question and retrieved excerpts to Groq. A follow-up can include the previous question. Turn off for local search.")
            st.session_state.chat_groq = generate

        preset_query = None
        if not messages:
            st.subheader("Try a question")
            examples = {
                "Best Buy": "What is the standard return window for consumer electronics at Best Buy?",
                "NovaRetail": "What photos does NovaRetail require for a damaged delivery?",
                "Lenovo": "What does the Lenovo limited warranty exclude?",
                "Booking": "What types of accommodation does Booking offer?",
                "Dropbox": "What services do the Dropbox terms cover?",
                "Electronic Arts": "What does the Electronic Arts agreement say about arbitration?",
                "Evernote": "What do I agree to when I use Evernote?",
                "Facebook": "How does Facebook fund its services?",
                "Garmin": "Which websites are covered by the Garmin terms of use?",
                "Google": "When do additional terms apply to Google services?",
            }
            if company == ALL:
                questions = [examples[name] for name in PDF_PREFIXES]
            else:
                questions = [examples.get(company, f"What do the {company} terms cover?")]
            with st.container(key="chat_examples"):
                for question in questions:
                    if st.button(question, icon=":material/arrow_outward:", width="stretch"):
                        preset_query = question
            st.caption("For policy questions only. Keep customer details out of this chat.")

        for i, message in enumerate(messages):
            with st.chat_message(message["role"]):
                if message["role"] == "user":
                    st.caption(message["company"])
                    st.write(message["content"])
                else:
                    st.markdown(message["content"])
                if message.get("sources"):
                    with st.expander(f"Retrieved passages ({len(message['sources'])})", expanded=message["show_passages"]):
                        show_sources(message["sources"], chat_key=f"policy_{chat_id}_{i}")

    question = st.chat_input("Ask a question about the policy documents", key=f"ask_policy_{chat_id}") or preset_query
    if question and question.strip():
        question = question.strip()
        with st.chat_message("user"):
            st.write(question)
        with st.spinner("Searching and reranking policy passages…"):
            try:
                reply = ask_policy_question(question, messages, company, generate)
            except Exception as exc:
                st.error(f"Policy search unavailable ({type(exc).__name__}). Check the Qdrant collection and try again.")
                return
        if not messages:
            chat["title"] = question[:36] + ("…" if len(question) > 36 else "")
        messages.append({"role": "user", "content": question, "company": company, "generate": generate})
        messages.append({"role": "assistant", **reply, "show_passages": not generate})
        st.rerun()


def open_case(case_id):
    st.session_state.view = "Claim workspace"
    select_chat(case_id)


def icon(name):
    return f'<span class="symbol" aria-hidden="true">{name}</span>'


def complaint_body(text):
    return "".join(f"<p>{escape(part)}</p>" for part in text.split("\n\n"))


def show_ticket(item):
    """Use the same ticket preview in the workspace and explorer."""
    from src.tools import find_order

    order = find_order(item["order_id"])
    name = item["customer_name"]
    initials = "".join(word[0] for word in name.split()[:2]).upper()
    priority = item["ticket_priority"]
    price = order.get("item_price")
    fields = [
        ("tag", "Order ID", item["order_id"]),
        ("package_2", "Product", item["product_purchased"]),
        ("calendar_today", "Purchased", item["date_of_purchase"]),
    ]
    if price is not None:
        fields.append(("payments", "Item price", f"${price:,.2f}"))
    if order:
        fields.extend([
            ("local_shipping", "Carrier", order.get("carrier")),
            ("event_available", "Delivery date", order.get("delivery_date")),
        ])
    rows = "".join(
        f"<div><dt>{icon(symbol)}{label}</dt><dd>{escape(str(value or 'Unknown'))}</dd></div>"
        for symbol, label, value in fields
    )
    status = order.get("order_status", "Order not found")
    status_class = "delivered" if status == "Delivered" else ""
    st.html(f"""
        <div class="ticket-grid">
          <article>
            <div class="customer">
              <span class="avatar">{escape(initials)}</span>
              <div><strong>{escape(name)}</strong><br>{escape(item.get("customer_email", ""))}</div>
              <span class="priority {escape(priority.lower())}">{escape(priority)}</span>
            </div>
            <h2>{escape(item["ticket_subject"])}</h2>
            <div class="category">{icon("confirmation_number")}{escape(item["ticket_id"])}
              <span>·</span>{escape(item["ticket_type"])}</div>
            <div class="message">{complaint_body(item["complaint_text"])}</div>
          </article>
          <section>
            <div class="order-header"><h2>Order details</h2>
              <span class="delivery {status_class}">{escape(status)}</span>
            </div>
            <dl>{rows}</dl>
          </section>
        </div>
    """)


def choose_ticket(tickets):
    ids = list(tickets)
    with st.container(horizontal=True, vertical_alignment="center", key="ticket_picker", wrap=False):
        ticket_id = st.selectbox("Support ticket", ids, key="ticket_id", label_visibility="collapsed",
            format_func=lambda k: f"{k}  ·  {tickets[k]['customer_name']}  ·  {tickets[k]['product_purchased']}")
        i = ids.index(ticket_id)
        st.html(f'<span class="position">{i + 1:,} of {len(ids):,}</span>', width="content")
        for step, label, arrow in [(-1, "Previous ticket", "left"), (1, "Next ticket", "right")]:
            st.button(label, key=arrow, icon=f":material/chevron_{arrow}:",
                      disabled=not 0 <= i + step < len(ids),
                      on_click=st.session_state.update, kwargs={"ticket_id": ids[(i + step) % len(ids)]})
    return ticket_id


# Session controls follow the invoice TP. Each analysis owns its draft and its PDF snapshot.
if "chats" not in st.session_state:
    st.session_state.chats = {}
    st.session_state.current_chat = None
    st.session_state.messages = []

if "policy_chats" not in st.session_state:
    st.session_state.policy_chats = {}
    new_policy_chat()

views = {
    "Claim workspace": "space_dashboard",
    "Policy chatbot": "forum",
    "Complaint explorer": "manage_search",
    "Policy library": "library_books",
    "RAG evaluation": "query_stats",
    "Dispute analytics": "bar_chart",
}
with st.sidebar:
    st.html(f'<div class="brand">{icon("verified_user")}ClaimGuard<span>AI</span></div>')
    st.button("New claim", icon=":material/add:", on_click=start_intake, key="new_claim", width="stretch")
    active_view = st.radio("Workspace navigation", list(views), key="view", width="stretch", label_visibility="collapsed",
                           format_func=lambda v: f":material/{views[v]}: {v}")
    with st.container(key="history"):
        chatting = active_view == "Policy chatbot"
        history = st.session_state.policy_chats if chatting else st.session_state.chats
        st.html(f'<div class="history-title">{icon("history")}Recent {"chats" if chatting else "cases"}</div>')
        if not history:
            st.caption("Cases you analyze in this session will appear here.")
        for case_id, case in reversed(history.items()):
            if chatting:
                st.button(case["title"], key=f"chat_{case_id}", on_click=st.session_state.update,
                          kwargs={"policy_chat_id": case_id}, width="stretch",
                          type="primary" if case_id == st.session_state.policy_chat_id else "secondary")
            else:
                st.button(case["title"], key=f"open_{case_id}", on_click=open_case, args=(case_id,),
                          type="primary" if case_id == st.session_state.current_chat else "secondary",
                          width="stretch")
    backend, count = backend_status()
    with st.container(key="index_status"):
        st.html(f'<div class="index-line">{icon("database")}{escape(backend)}</div>')
        st.caption("Fine-tuned MiniLM + BM25")
        if count is not None:
            st.caption(f"{count:,} indexed chunks · {len(list(POLICIES_DIR.glob('*.pdf'))):,} PDFs")
        with st.expander("Knowledge base"):
            st.caption(f"Collection · {COLLECTION_NAME}")
            st.caption(f"Policy agent · {GROQ_MODEL_NAME}")
            if st.button("Index policy documents", help="Index new and changed policies. Refresh benchmark references after an index change."):
                from src.ingestion import ingest_policies
                from src.retriever import active_store
                progress = st.progress(0)
                try:
                    with st.spinner("Indexing policies…"):
                        n = ingest_policies(vector_store=active_store(), progress_callback=lambda i, total, name: progress.progress(i / total, text=name))
                    backend_status.clear()
                    st.success(f"Indexed {n:,} chunks.")
                except Exception as exc:
                    st.error(f"Indexing failed: {exc}")


if active_view == "Policy chatbot":
    policy_chat_view()

elif active_view == "Claim workspace":
    case_id = st.session_state.current_chat
    if case_id is None:
        with st.container(horizontal=True, vertical_alignment="center", key="intro"):
            with st.container(gap=None):
                st.title("Claim workspace")
                st.caption("Review a complaint against order records and company policies.")
            mode = st.radio("Claim source", ["Existing ticket", "Custom claim"], horizontal=True,
                            key="intake_mode", label_visibility="collapsed", width="content",
                            format_func=lambda m: f":material/{'confirmation_number' if m == 'Existing ticket' else 'edit_note'}: {m}")
        if TICKETS_PATH.name == "demo_tickets.json":
            st.info(f"Using {len(load_real_complaints())} fictional demo tickets.")
        ticket_id = None
        complaint = order_id = customer = ""
        if mode == "Existing ticket":
            tickets = {row["ticket_id"]: row for row in load_real_complaints()}
            if tickets:
                ticket_id = choose_ticket(tickets)
                item = tickets[ticket_id]
                complaint, order_id, customer = item["complaint_text"], item["order_id"], item["customer_name"]
                show_ticket(item)
            else:
                st.info("No tickets available. Select Custom claim to enter one.")
        else:
            with st.container(border=True, key="custom_form"):
                left, right = st.columns([1.65, 1], gap="medium")
                with left:
                    complaint = st.text_area("Customer complaint", height=161, key="custom_complaint",
                                             placeholder="Paste the customer's message here…")
                with right:
                    order_id = st.text_input("Order ID", placeholder="BBY-100001", key="custom_order").strip().upper()
                    customer = st.text_input("Customer name (optional)", key="custom_customer").strip()
        with st.container(horizontal=True, vertical_alignment="center", key="run_claim"):
            use_agent = st.toggle("Include Groq policy review", disabled=not GROQ_API_KEY,
                help="Sends the complaint and retrieved policy passages to Groq for review." if GROQ_API_KEY
                else "Set GROQ_API_KEY to enable the optional policy review.")
            analyze = st.button("Analyze claim", type="primary", icon=":material/arrow_forward:",
                                icon_position="right", disabled=mode == "Existing ticket" and not ticket_id)
        if analyze:
            if not order_id:
                match = re.search(r"\b(?:BBY|NR)-[0-9]+\b", complaint, re.IGNORECASE)
                order_id = match.group().upper() if match else ""
            if not complaint.strip():
                st.warning("Enter a customer complaint to analyze.")
            elif not re.fullmatch(r"(?:BBY|NR)-[0-9]+", order_id):
                st.warning("Enter an order ID such as BBY-100001 or NR-88410.")
            else:
                try:
                    with st.spinner("Checking order, warranty and policy evidence…"):
                        from src.claim_agent import run_claim_agent
                        result = run_claim_agent(complaint, order_id=order_id, customer_name=customer or None,
                                                 ticket_id=ticket_id, use_policy_agent=use_agent)
                        pdf = Path(result["dossier_pdf_path"]).read_bytes()
                except Exception as exc:
                    st.error(f"Analysis could not finish: {exc}")
                else:
                    case_id = f"case_{len(st.session_state.chats) + 1}"
                    st.session_state.chats[case_id] = {
                        "title": f"{ticket_id or order_id} · {customer or 'Custom claim'}",
                        "order": order_id, "complaint": complaint, "result": result, "pdf": pdf,
                        "draft": result["draft_email"], "status": "In review", "messages": [],
                    }
                    select_chat(case_id)
                    st.rerun()
    else:
        case = st.session_state.chats[case_id]
        res = case["result"]
        risk = res["risk_report"]
        with st.container(gap=None):
            st.title(case["title"])
            st.caption(f"Order {case['order']} · {case['status']}")
        st.html(f"""
            <div class="resolution">{icon("fact_check")}
              <div><h2>Proposed resolution</h2><p>{escape(res["verdict"])}</p></div>
            </div>
        """)
        cols = st.columns(4)
        cols[0].metric("Risk score", "Pending" if risk["risk_score"] is None else f"{risk['risk_score']}/100")
        cols[1].metric("Risk tier", risk["risk_level"].title())
        cols[2].metric("Financial exposure", "Unknown" if risk["financial_exposure"] is None else f"${risk['financial_exposure']:,.2f}")
        cols[3].metric("Tool calls", res["tool_calls_made"])
        st.caption("Recommended action · " + risk["recommended_action"].replace("_", " ").capitalize())
        review, response, policies, evidence = st.tabs(["Case review", "Customer response", "Policy search", "Physical evidence"])
        with review:
            st.markdown("**Customer complaint**")
            st.html(f'<div class="message">{complaint_body(case["complaint"])}</div>')
            with st.expander("Analysis and cited policies"):
                st.markdown(res["analysis"])
            with st.expander("Tool results"):
                for t in res["tool_logs"]:
                    st.markdown(f"**{t['tool']}**")
                    st.caption(str(t["args"]))
                    st.text(t["result"])
            st.download_button("Download analysis dossier", case["pdf"], res["dossier_pdf_filename"], "application/pdf", icon=":material/download:")
        with response:
            st.text_area("Response draft", value=case["draft"], key=f"draft_{case_id}", height=260,
                         on_change=save_draft, args=(case_id,))
            st.caption("Review decisions apply to this session. Download the draft to share it.")
            actions = st.columns(3)
            for col, label, status in zip(actions, ["Approve draft", "Mark for escalation", "Reject proposal"],
                                           ["Approved", "Marked for escalation", "Rejected"]):
                if col.button(label, type="primary" if status == "Approved" else "secondary", width="stretch", disabled=not case["draft"].strip()):
                    case["status"] = status
                    st.rerun()
            st.download_button("Download current draft", case["draft"], f"{case['order']}-response.txt", "text/plain")
        with policies:
            generate_answer = st.checkbox("Generate an answer with Groq", disabled=not GROQ_API_KEY,
                help="Send the question and five retrieved passages to the same model used in the benchmark.")
            for message in st.session_state.messages:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])
                    if message.get("sources"):
                        with st.expander("Retrieved policy passages", expanded=True):
                            show_sources(message["sources"])
            prompt = st.chat_input("Search the policy collection", key=f"policy_{case_id}")
            if prompt:
                from src.retriever import get_retriever
                try:
                    with st.spinner("Retrieving and reranking policy passages…"):
                        sources = get_retriever().search_with_citations(prompt)["citations"]
                except Exception as exc:
                    st.error(f"Policy search failed: {exc}")
                else:
                    answer = f"{len(sources)} policy passages found."
                    if generate_answer and sources:
                        try:
                            from src.generation import generate
                            answer = generate(prompt, [c["text"] for c in sources])
                        except Exception as exc:
                            answer = f"Generation unavailable ({type(exc).__name__}). See retrieved passages below."
                    st.session_state.messages.append({"role": "user", "content": prompt})
                    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
                    save_current_chat()
                    st.rerun()
        with evidence:
            upload = "Upload a photo"
            sample = st.selectbox("Evidence specimen", [*SAMPLE_EVIDENCE_CATALOG, upload], key=f"specimen_{case_id}")
            if sample == upload:
                photo = st.file_uploader("Hardware photo", type=["jpg", "png", "jpeg"], key=f"photo_{case_id}")
                if photo:
                    st.image(photo, caption="Submitted evidence", width=320)
                    st.info(analyze_hardware_evidence("Custom", photo.getvalue())["policy_admissibility"])
            else:
                ev = analyze_hardware_evidence(sample)
                st.subheader(ev["damage_type"])
                st.caption(ev["severity"])
                for indicator in ev["visual_indicators"]:
                    st.write("• " + indicator)
                st.write(ev["policy_admissibility"])
                st.info(ev["recommended_remedy"])


# VIEW 2: 1,000 REAL COMPLAINTS EXPLORER
# ==================================================
elif active_view == "Complaint explorer":
    st.title("Complaint explorer")
    tab_t1, tab_t2, tab_t3 = st.tabs(["Support tickets", "Bitext queries", "LegalBench clauses"])

    with tab_t1:
        complaints = load_real_complaints()
        if not complaints:
            st.warning("No complaints dataset loaded.")
        else:
            df = pd.DataFrame(complaints)

            # Filters
            col_f1, col_f2, col_f3 = st.columns(3)
            types = ["All"] + sorted(list(df["ticket_type"].dropna().unique()))
            sel_type = col_f1.selectbox("Ticket type", types, key="sb_type")

            priorities = ["All"] + sorted(list(df["ticket_priority"].dropna().unique()))
            sel_prio = col_f2.selectbox("Priority", priorities, key="sb_prio")

            search_q = col_f3.text_input("Search customer, product or message", "", key="ti_search")

            # Apply filtering
            filtered_df = df.copy()
            if sel_type != "All":
                filtered_df = filtered_df[filtered_df["ticket_type"] == sel_type]
            if sel_prio != "All":
                filtered_df = filtered_df[filtered_df["ticket_priority"] == sel_prio]
            if search_q.strip():
                sq = search_q.lower()
                filtered_df = filtered_df[
                    filtered_df["customer_name"].str.lower().str.contains(sq, regex=False, na=False)
                    | filtered_df["product_purchased"].str.lower().str.contains(sq, regex=False, na=False)
                    | filtered_df["complaint_text"].str.lower().str.contains(sq, regex=False, na=False)
                ]

            # Metrics
            col_m1, col_m2, col_m3, col_m4 = st.columns(4)
            col_m1.metric("Total tickets", f"{len(df):,}")
            col_m2.metric("Matching tickets", f"{len(filtered_df):,}")
            col_m3.metric("Critical tickets", len(df[df["ticket_priority"] == "Critical"]))
            col_m4.metric("Refund requests", len(df[df["ticket_type"] == "Refund request"]))

            st.dataframe(
                filtered_df[["ticket_id", "order_id", "customer_name", "product_purchased", "ticket_type", "ticket_priority", "date_of_purchase"]],
                column_config={"ticket_id": "Ticket", "order_id": "Order", "customer_name": "Customer",
                               "product_purchased": "Product", "ticket_type": "Type",
                               "ticket_priority": "Priority", "date_of_purchase": "Purchased"},
                width="stretch",
                height=300,
                hide_index=True,
            )

            st.divider()
            st.subheader("Ticket details")
            if not filtered_df.empty:
                inspect_idx = st.selectbox(
                    "Support ticket",
                    range(len(filtered_df)),
                    format_func=lambda i: f"{filtered_df.iloc[i]['ticket_id']} - {filtered_df.iloc[i]['customer_name']} ({filtered_df.iloc[i]['product_purchased']})",
                    key="sb_inspect"
                )
                item = filtered_df.iloc[inspect_idx]
                show_ticket(item)
                with st.expander("Full order record"):
                    from src.tools import lookup_order
                    st.text(lookup_order.invoke({"order_id": item["order_id"]}))
                st.button("Open ticket in claim workspace", type="primary", on_click=start_intake, args=(item["ticket_id"],))
            else:
                st.info("No tickets match these filters.")

    with tab_t2:
        bitext_data = load_bitext_queries()
        if bitext_data:
            df_btx = pd.DataFrame(bitext_data)
            st.metric("Bitext queries", len(df_btx))
            st.dataframe(df_btx, width="stretch", height=350, hide_index=True)
        else:
            st.info("No Bitext queries file found.")

    with tab_t3:
        lb_clauses = load_legalbench_clauses()
        if lb_clauses:
            df_lb = pd.DataFrame(lb_clauses)
            st.metric("Legal clauses", len(df_lb))
            st.dataframe(df_lb, width="stretch", height=350, hide_index=True)
        else:
            st.info("No LegalBench clauses file found.")


# ==================================================
# VIEW 3: CORPORATE POLICIES & PDF EXPLORER
# ==================================================
elif active_view == "Policy library":
    st.title("Policy library")
    documents, clauses = st.tabs(["Policy PDFs", "Company clauses"])
    catalog = pd.DataFrame(load_real_company_policies())
    with documents:
        catalog_companies = dict(zip(catalog["filename"], catalog["company"])) if "filename" in catalog else {}
        files = []
        for path in sorted(POLICIES_DIR.glob("*.pdf")):
            company = catalog_companies.get(path.name)
            if not company:
                company = {"real": "Lenovo", "bestbuy": "Best Buy", "novaretail": "NovaRetail"}.get(
                    path.stem.split("_")[0], "Other")
            files.append({"File": path.name, "Company": company})
        with st.expander("Filter documents", expanded=True):
            company_col, search_col = st.columns(2)
            company = company_col.selectbox("Company", ["All companies"] + sorted({row["Company"] for row in files}))
            term = search_col.text_input("Search filename").strip().casefold()
        matches = [r for r in files if (company == "All companies" or r["Company"] == company)
                   and term in r["File"].casefold()]
        if matches:
            col_list, col_preview = st.columns([1.1, 1.2])
            with col_list:
                st.subheader(f"Matching documents ({len(matches):,})")
                st.dataframe(pd.DataFrame(matches), width="stretch", height=280, hide_index=True)
                names = [r["File"] for r in matches]
                chosen = st.selectbox("Document to preview", names)
                path = POLICIES_DIR / chosen
                if path.with_suffix(".md").exists():
                    with st.expander("Policy text"):
                        st.markdown(path.with_suffix(".md").read_text(encoding="utf-8"))
            with col_preview:
                st.subheader("PDF preview")
                display_pdf_viewer(path)
        else:
            st.info("No policy PDFs match these filters.")
    with clauses:
        if catalog.empty:
            st.info("No company clauses available.")
        else:
            companies = sorted(catalog["company"].dropna().unique())
            company = st.selectbox("Filter clauses by company", ["All companies", *companies])
            subset = catalog if company == "All companies" else catalog[catalog["company"] == company]
            st.caption(f"{len(subset):,} clauses")
            columns = [name for name in ["doc_id", "company", "topic", "topic_summary", "unfairness_evaluation", "clause_text"]
                       if name in subset]
            st.dataframe(subset[columns], width="stretch", height=420, hide_index=True)


# VIEW 4: RAG BENCHMARK & FINE-TUNING HUB
# ==================================================
elif active_view == "RAG evaluation":
    st.title("RAG evaluation")
    tab_eval1, tab_generation, tab_eval2 = st.tabs(["Retrieval", "Generation", "Embedding fine-tuning"])

    with tab_generation:
        st.caption("Saved generation and Ragas results use the original retrieval snapshot. Run a live search to see the fine-tuned model in action.")
        folder = DATA_DIR.parent / "evaluation"
        if (folder / "generation_results.json").exists():
            rows = pd.read_json(folder / "generation_results.json")
            a, b, c = st.columns(3)
            a.metric("Evaluated outputs", len(rows))
            b.metric("Mean word-set F1", f"{rows.word_f1.mean():.3f}")
            c.metric("Mean cosine similarity", f"{rows.cosine.mean():.3f}")
            st.caption("F1 measures shared words. Cosine similarity compares answer embeddings with the reference. Neither measures factual accuracy.")
            baseline = folder / "baseline" / "generation_results.json"
            if baseline.exists():
                original = pd.read_json(baseline)
                frozen = ["query_id", "question", "answer", "model", "contexts", "sources"]
                if rows[frozen].equals(original[frozen]):
                    st.caption(f"Same outputs, earlier references · F1 {original.word_f1.mean():.4f} · Cosine {original.cosine.mean():.4f}")
            selected = st.selectbox("Question", rows.index, format_func=lambda i: rows.loc[i, "question"])
            row = rows.loc[selected]
            st.markdown("**Generated answer**")
            st.write(row.answer)
            st.markdown("**Reference answer**")
            st.write(row.reference)
            with st.expander("Retrieved passages"):
                for source, passage in zip(row.sources, row.contexts):
                    st.caption(source)
                    st.text(passage)
        else:
            st.info("Run python evaluation/05_evaluate_generation.py to generate answers.")
        if (folder / "ragas_results.csv").exists():
            scores = pd.read_csv(folder / "ragas_results.csv")
            metrics = ["context_precision", "context_recall", "faithfulness", "answer_relevancy", "factual_correctness"]
            completed = scores[metrics].notna().all(axis=1).sum()
            st.subheader(f"Ragas · {completed} of {len(scores)} questions complete")
            st.caption("Each mean uses the available scores for that metric. Missing scores are excluded. Refresh to see new results.")
            summary = scores[metrics].agg(["mean", "count"]).T
            summary["failed"] = [scores[m + "_error"].count() if m + "_error" in scores else 0 for m in metrics]
            summary["pending"] = len(scores) - summary["count"] - summary["failed"]
            summary["count"] = summary["count"].astype(int)
            summary["pending"] = summary["pending"].astype(int)
            summary.index = summary.index.str.replace("_", " ").str.capitalize()
            st.dataframe(summary.round(4), width="stretch")
            review = scores[(scores.faithfulness == 1) & (scores.factual_correctness < 1)]
            if not review.empty:
                with st.expander(f"Fully supported answers with a lower reference score ({len(review)})"):
                    st.caption("The judge found support in the passages but only partial or no agreement with the reference. Check both texts before deciding whether the answer is wrong.")
                    for item in review.itertuples():
                        st.markdown(f"**{item.query_id} · {item.question}**")
                        st.caption(f"Factual correctness {item.factual_correctness:.2f}")
                        st.write(item.answer)
                        st.caption(f"Reference · {item.reference}")
            with st.expander("Scores and errors by question"):
                errors = [c for c in scores if c.endswith("_error")]
                st.dataframe(scores[["query_id", *metrics, *errors]], hide_index=True, width="stretch")


    with tab_eval1:
        report = load_benchmark_report()
        questions = load_benchmark_questions()

        col_k1, col_k2, col_k3, col_k4 = st.columns(4)
        col_k1.metric("Questions", len(questions))
        reranked = report.get("Hybrid + Cross-Encoder Reranker", {})
        if reranked:
            col_k2.metric("MRR", f"{reranked['MRR']:.4f}")
            col_k3.metric("Recall@3", f"{reranked['Metrics']['Recall@3']:.1%}")
            col_k4.metric("Precision@1", f"{reranked['Metrics']['Precision@1']:.1%}")
            if "Judged Questions" in reranked:
                st.caption(f"Fine-tuned MiniLM + BM25 with reranking · {reranked['Judged Questions']} questions with reference passages. "
                           "MRR measures how early the first match appears. Recall and precision measure which passages were retrieved.")

        st.divider()

        st.subheader("Pipeline comparison")
        if report:
            comp_rows = []
            for name, data in report.items():
                comp_rows.append({
                    "Retrieval Pipeline": name,
                    "MRR": f"{data['MRR']:.4f}",
                    "Recall@1": f"{data['Metrics'].get('Recall@1', 0)*100:.1f}%",
                    "Precision@1": f"{data['Metrics'].get('Precision@1', 0)*100:.1f}%",
                    "Recall@3": f"{data['Metrics'].get('Recall@3', 0)*100:.1f}%",
                    "Precision@3": f"{data['Metrics'].get('Precision@3', 0)*100:.1f}%",
                    "Recall@5": f"{data['Metrics'].get('Recall@5', 0)*100:.1f}%",
                    "Precision@5": f"{data['Metrics'].get('Precision@5', 0)*100:.1f}%",
                })
            st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

        st.divider()
        st.subheader("Reference questions")
        if questions:
            q_options = [f"{q['query_id']}: {q['question']}" for q in questions]
            selected_q_idx = st.selectbox("Benchmark question", range(len(q_options)), format_func=lambda i: q_options[i])
            target_q = questions[selected_q_idx]

            col_q1, col_q2 = st.columns(2)
            with col_q1:
                st.markdown(f"**Question ID:** `{target_q['query_id']}`")
                st.markdown(f"**Target Policy Document:** `{target_q.get('source', '')}`")
                st.markdown(f"**Ground Truth Answer:**\n\n> {target_q['answer']}")
                st.markdown(f"**Ground Truth Passage:**\n\n```text\n{target_q['passage']}\n```")

            with col_q2:
                st.markdown("### Live retrieval")
                if st.button("Run retrieval test"):
                    with st.spinner("Retrieving via Hybrid + Cross-Encoder..."):
                        from src.retriever import get_retriever
                        try:
                            found = get_retriever().search_with_citations(target_q["question"], top_n=2)
                            show_sources(found["citations"])
                        except Exception as exc:
                            st.error(f"Retrieval failed: {exc}")

    with tab_eval2:
        ft_report = load_fine_tuning_report()
        if ft_report:
            st.subheader("Domain-adapted embeddings")


            base_m = ft_report.get("baseline_metrics", {})
            fine_m = ft_report.get("finetuned_metrics", {})
            lift = ft_report.get("improvement_lift", {})

            col_ft1, col_ft2, col_ft3, col_ft4 = st.columns(4)
            col_ft1.metric("Baseline MRR", f"{base_m.get('mrr', 0):.4f}")
            col_ft2.metric("Fine-Tuned MRR", f"{fine_m.get('mrr', 0):.4f}", delta=f"+{lift.get('mrr_delta', 0):.4f}")
            col_ft3.metric("Recall@1 Lift", f"{fine_m.get('recall_at_1', 0)*100:.1f}%", delta=f"+{lift.get('recall_at_1_delta', 0)*100:.1f}%")
            col_ft4.metric("MRR Gain %", f"+{lift.get('percentage_mrr_gain', 0):.2f}%")

            st.divider()

            col_d1, col_d2 = st.columns([1.2, 1])
            with col_d1:
                st.markdown("### Metric comparison")
                df_ft = pd.DataFrame([
                    {"Metric": "MRR (Mean Reciprocal Rank)", "Pre-Trained Baseline": f"{base_m.get('mrr', 0):.4f}", "Domain Fine-Tuned": f"{fine_m.get('mrr', 0):.4f}", "Delta (Lift)": f"+{lift.get('mrr_delta', 0):.4f}"},
                    {"Metric": "Recall@1 (Top-1 Match)", "Pre-Trained Baseline": f"{base_m.get('recall_at_1', 0)*100:.1f}%", "Domain Fine-Tuned": f"{fine_m.get('recall_at_1', 0)*100:.1f}%", "Delta (Lift)": f"+{lift.get('recall_at_1_delta', 0)*100:.1f}%"},
                    {"Metric": "Recall@3 (Top-3 Coverage)", "Pre-Trained Baseline": f"{base_m.get('recall_at_3', 0)*100:.1f}%", "Domain Fine-Tuned": f"{fine_m.get('recall_at_3', 0)*100:.1f}%", "Delta (Lift)": f"+{lift.get('recall_at_3_delta', 0)*100:.1f}%"},
                    {"Metric": "Recall@5 (Top-5 Coverage)", "Pre-Trained Baseline": f"{base_m.get('recall_at_5', 0)*100:.1f}%", "Domain Fine-Tuned": f"{fine_m.get('recall_at_5', 0)*100:.1f}%", "Delta (Lift)": "+0.0%"},
                ])
                st.dataframe(df_ft, width="stretch", hide_index=True)

            with col_d2:
                st.markdown("### Training parameters")
                st.markdown(f"- **Base Model:** `{ft_report.get('base_model')}`")
                st.markdown(f"- **Loss Function:** `{ft_report.get('loss_function')}`")
                st.markdown(f"- **Epochs:** `{ft_report.get('training_epochs')}`")
                st.markdown(f"- **Domain Pairs:** `{ft_report.get('training_pairs')}`")
                st.markdown(f"- **Saved Model Weights:** `fine_tuning/claimguard_domain_embeddings/`")

            st.info("ClaimGuard uses the fine-tuned MiniLM for indexing and live searches. This experiment used 50 reference passages. The Retrieval tab evaluates the full collection.")
        else:
            st.info("Run `python evaluation/04_fine_tune_embedding.py` to generate fine-tuning report.")


# ==================================================
# VIEW 5: EXECUTIVE DISPUTE ANALYTICS & TELEMETRY
# ==================================================
elif active_view == "Dispute analytics":
    st.title("Dispute analytics")
    complaints = load_real_complaints()
    if complaints:
        df_c = pd.DataFrame(complaints)

        total, products, critical, refunds = st.columns(4)
        total.metric("Tickets", f"{len(df_c):,}")
        products.metric("Products", df_c["product_purchased"].nunique())
        critical.metric("Critical priority", f"{(df_c['ticket_priority'] == 'Critical').mean():.1%}")
        refunds.metric("Refund requests", f"{(df_c['ticket_type'] == 'Refund request').sum():,}")

        # Row 1 Charts: Category Donut & Priority Stack
        col_ch1, col_ch2 = st.columns(2)
        with col_ch1:
            st.subheader("Ticket categories")
            fig_cat = px.pie(
                df_c,
                names="ticket_type",
                hole=0.60,
                color_discrete_sequence=["#116a57", "#76bda5", "#c88b4a", "#587896", "#b5a3cb"],
            )
            fig_cat.update_layout(margin=dict(t=20, b=20, l=10, r=10), height=320, legend=dict(y=0.5))
            st.plotly_chart(fig_cat, width="stretch")

        with col_ch2:
            st.subheader("Tickets by priority")
            fig_prio = px.histogram(
                df_c,
                x="ticket_priority",
                color="ticket_priority",
                category_orders={"ticket_priority": ["Critical", "High", "Medium", "Low"]},
                color_discrete_map={
                    "Critical": "#bb4b43",
                    "High": "#c97943",
                    "Medium": "#dab155",
                    "Low": "#38896e"
                }
            )
            fig_prio.update_layout(
                margin=dict(t=20, b=20, l=10, r=10),
                height=320,
                showlegend=False,
                xaxis_title="",
                yaxis_title="Total tickets"
            )
            st.plotly_chart(fig_prio, width="stretch")

        st.divider()

        # Row 2 Charts: Top Claimed Products & Carrier Reliability Simulation
        col_ch3, col_ch4 = st.columns(2)
        with col_ch3:
            st.subheader("Products with the most claims")
            top_prods = df_c["product_purchased"].value_counts().head(8).reset_index()
            top_prods.columns = ["Product", "Claims Count"]
            fig_prod = px.bar(
                top_prods,
                x="Claims Count",
                y="Product",
                orientation="h",
                color_discrete_sequence=["#167560"]
            )
            fig_prod.update_layout(
                margin=dict(t=20, b=20, l=10, r=10),
                height=340,
                yaxis=dict(autorange="reversed")
            )
            st.plotly_chart(fig_prod, width="stretch")

        with col_ch4:
            st.subheader("Dispute rates by carrier")
            st.caption("Illustrative carrier volumes and dispute rates")
            carrier_df = pd.DataFrame([
                {"Carrier": "FedEx Home Delivery", "Delivered Parcels": 420, "Disputed Claims": 18, "Dispute Rate %": 4.28},
                {"Carrier": "UPS Ground", "Delivered Parcels": 380, "Disputed Claims": 12, "Dispute Rate %": 3.15},
                {"Carrier": "USPS Priority", "Delivered Parcels": 120, "Disputed Claims": 9, "Dispute Rate %": 7.50},
                {"Carrier": "Best Buy Freight Direct", "Delivered Parcels": 80, "Disputed Claims": 2, "Dispute Rate %": 2.50},
            ])
            fig_carrier = px.bar(
                carrier_df,
                x="Carrier",
                y="Dispute Rate %",
                color_discrete_sequence=["#587896"],
                text_auto=".1f"
            )
            fig_carrier.update_layout(
                margin=dict(t=20, b=20, l=10, r=10),
                height=340,
                xaxis_title="",
                yaxis_title="Dispute Rate (%)"
            )
            st.plotly_chart(fig_carrier, width="stretch")

        with st.expander("Operational metrics · demo data"):
            st.caption("These example figures illustrate a performance report. They are independent of the tickets above.")
            automation, abuse, revenue, duration = st.columns(4)
            automation.metric("Automation rate", "84.2%", delta="+6.4% MoM")
            abuse.metric("Abuse prevention", "18.5%", delta="+2.1% flagged")
            revenue.metric("Revenue protected", "$142,650", delta="+14.2% vs budget")
            duration.metric("Average resolution time", "1.4s", delta="-98% vs human", delta_color="inverse")
    else:
        st.info("No customer complaints loaded.")

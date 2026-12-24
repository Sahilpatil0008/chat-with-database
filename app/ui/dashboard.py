"""Application shell: navigation, sidebar and settings."""
from __future__ import annotations

import streamlit as st

from app.config import ROOT, get_settings
from app.database.connection import verify_least_privilege
from app.services.model_store import MODELS, download
from app.services.pipeline import ChatWithDatabase
from app.ui import analytics, chat, database_explorer, query_inspector


@st.cache_resource(show_spinner="Connecting to the database and loading the search index")
def load_service() -> ChatWithDatabase:
    service = ChatWithDatabase(get_settings())
    service.snapshot()  # build the search index here, behind the loading message
    return service


def _open(cid: str | None) -> None:
    st.session_state.cid = cid
    if cid:
        st.query_params["c"] = cid
    else:
        st.query_params.clear()


def _sidebar(service: ChatWithDatabase, chat_page) -> None:
    with st.sidebar:
        if st.button("New conversation", icon=":material/add:", width="stretch", type="primary"):
            _open(None)
            st.switch_page(chat_page)
        st.caption("Recent conversations")
        if service.settings.public_demo:
            mine = st.session_state.get("mine", set())
            conversations = [c for c in service.store.list_conversations(1000) if c["id"] in mine][:15]
        else:
            conversations = service.store.list_conversations(15)
        if not conversations:
            st.caption("Your conversations will be saved here.")
        for c in conversations:
            left, right = st.columns([6, 1], gap="small", vertical_alignment="center")
            active = c["id"] == st.session_state.get("cid")
            title = c["title"] if len(c["title"]) <= 26 else c["title"][:25].rstrip() + "…"
            if left.button(title, key=f"open-{c['id']}", type="secondary" if active else "tertiary", help=c["title"]):
                _open(c["id"])
                st.switch_page(chat_page)
            if right.button("", icon=":material/delete:", key=f"delete-{c['id']}", type="tertiary", help="Delete conversation"):
                service.store.delete_conversation(c["id"])
                if active:
                    _open(None)
                st.rerun()
        st.divider()
        engine = f":material/memory: {service.model.label} + rules" if service.model else ":material/memory: Built-in rules only"
        st.caption(f"{engine}  \n:material/lock: Read-only connection  \n:material/computer: {'Runs without an API key' if service.settings.public_demo else 'Runs on this computer, no API key'}")


def _model_settings(service: ChatWithDatabase) -> None:
    s = service.settings
    if service.model:
        st.success(f"{service.model.label} is installed. It answers questions the built-in rules do not understand.", icon=":material/check_circle:")
        return
    if s.sql_engine == "rules":
        st.info("This online copy answers with the built-in rules only. The trained model needs about 5 GB of memory. To use it, run the app on your own computer."
                if s.public_demo else "The trained model is turned off by `SQL_ENGINE=rules`.", icon=":material/info:")
        return
    if s.public_demo:
        st.info("The trained model is not installed on this server, so the built-in rules answer.", icon=":material/info:")
        return
    chosen = MODELS[s.model_name]
    st.warning(f"The trained model is not installed, so only common phrasing is understood. {chosen.label} is a {chosen.size / 1e9:.1f} GB download and needs about "
               f"{chosen.memory} of free memory. It then works offline. No account or API key is needed.", icon=":material/download:")
    if st.button("Download trained model", type="primary", icon=":material/download:"):
        bar = st.progress(0.0, "Starting the download")
        try:
            download(s.model_name, lambda done, total: bar.progress(done / total, f"{done / 1e9:.2f} of {total / 1e9:.1f} GB"))
        except (OSError, RuntimeError) as exc:
            st.error(f"The download did not finish: {exc}")
            return
        service.load_model()
        st.rerun()


def settings_page(service: ChatWithDatabase) -> None:
    s = service.settings
    st.title("Settings", anchor=False)
    st.subheader("Engine", anchor=False)
    st.markdown(f"**SQL generation:** {service.engine_name}  \n**Embeddings:** {service.vectors.embedder.name}  \n**Database:** {'PostgreSQL' if s.dialect == 'postgres' else 'SQLite'}")
    _model_settings(service)
    st.subheader("Limits", anchor=False)
    if s.public_demo:
        st.caption("Read-only here, because this copy is shared. You can change them when you run the app yourself.")
    else:
        st.caption("Changes apply to everyone using this app until it restarts. Set permanent values in `.env`.")
    with st.form("limits", border=False):
        a, b = st.columns(2)
        rows = a.number_input("Maximum rows", 1, 1000, s.max_rows, disabled=s.public_demo)
        timeout = b.number_input("Query timeout (seconds)", 1, 120, int(s.query_timeout_seconds), disabled=s.public_demo)
        retries = a.number_input("Maximum repairs", 0, 3, s.max_retries, disabled=s.public_demo)
        top_schema = b.number_input("Tables to retrieve", 1, 20, s.top_k_schema, disabled=s.public_demo)
        top_examples = a.number_input("Example queries to retrieve", 0, 10, s.top_k_examples, disabled=s.public_demo)
        if st.form_submit_button("Apply", disabled=s.public_demo) and not s.public_demo:
            s.max_rows, s.query_timeout_seconds, s.max_retries, s.top_k_schema, s.top_k_examples = int(rows), float(timeout), int(retries), int(top_schema), int(top_examples)
            st.toast("Limits updated.")
    st.subheader("Connection safety", anchor=False)
    if st.button("Check read-only access", icon=":material/verified_user:"):
        problems = verify_least_privilege(service.engine)
        if problems:
            st.error("; ".join(problems))
        else:
            st.success("The connection cannot modify data.", icon=":material/check_circle:")
    if s.restricted_column_set:
        st.markdown("**Restricted columns:** " + ", ".join(f"`{c}`" for c in sorted(s.restricted_column_set)))


def run() -> None:
    st.set_page_config(page_title="Chat with your database", page_icon=":material/database:", layout="wide")
    st.logo(str(ROOT / "app/ui/logo.svg"), size="large")
    st.html("<style>.block-container{max-width:1080px;padding-top:3.5rem} [data-testid='stMetricValue']{font-size:1.5rem}"
            " section[data-testid='stSidebar'] button[kind='tertiary']{justify-content:flex-start;text-align:left;min-height:1.8rem;padding-block:0}</style>")
    try:
        service = load_service()
    except (FileNotFoundError, PermissionError, RuntimeError) as exc:
        st.title("The app could not start", anchor=False)
        st.error(str(exc))
        st.stop()
    except Exception as exc:  # connection problems: say so instead of showing a traceback
        st.title("The database is not reachable", anchor=False)
        st.error(str(getattr(exc, "orig", exc)).split("\n")[0])
        st.markdown("Check that the database is running and seeded, then reload:")
        st.code("python -m app.database.seed", language="bash")
        st.stop()

    if "cid" not in st.session_state:
        wanted = st.query_params.get("c")
        st.session_state.cid = wanted if wanted and service.store.conversation_exists(wanted) else None
        st.session_state.mine = {st.session_state.cid} - {None}

    def bind(fn, name, icon, path, default=False):
        def view():
            fn(service)
        return st.Page(view, title=name, icon=icon, url_path=path, default=default)

    chat_page = bind(chat.page, "Chat", ":material/chat:", "chat", True)
    current = st.navigation([
        chat_page, bind(database_explorer.page, "Database explorer", ":material/table:", "database"),
        bind(query_inspector.page, "Query history", ":material/history:", "history"),
        bind(analytics.page, "Evaluation dashboard", ":material/monitoring:", "evaluation"),
        bind(settings_page, "Settings", ":material/settings:", "settings")])
    _sidebar(service, chat_page)
    current.run()

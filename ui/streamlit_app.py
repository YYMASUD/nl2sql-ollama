"""Streamlit chat UI that calls the pipeline directly (no API needed)."""

from __future__ import annotations

import sys
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app.config import Settings, get_settings  # noqa: E402
from app.llm import OllamaClient  # noqa: E402
from app.pipeline import NL2SQLPipeline  # noqa: E402

st.set_page_config(page_title="nl2sql-ollama", page_icon="🗄️", layout="wide")


@st.cache_resource(show_spinner=False)
def build_pipeline() -> NL2SQLPipeline:
    """Build the pipeline once per Streamlit process."""
    return NL2SQLPipeline()


@st.cache_data(ttl=30, show_spinner=False)
def fetch_models(host: str, fallback: str) -> list[str]:
    """List locally available Ollama models, falling back to the configured one."""
    try:
        client = OllamaClient(Settings(ollama_host=host))
        models = client.list_models()
        return models or [fallback]
    except Exception:
        return [fallback]


def render_chart(chart: dict[str, Any], columns: list[str], rows: list[list[Any]]) -> None:
    """Render a bar, line or pie chart when the suggestion is usable."""
    chart_type = (chart or {}).get("chart", "table")
    x = (chart or {}).get("x")
    y = (chart or {}).get("y")
    if chart_type == "table" or not x or not y or not rows:
        return
    if x not in columns or y not in columns:
        return

    frame = pd.DataFrame(rows, columns=columns)
    frame[y] = pd.to_numeric(frame[y], errors="coerce")
    frame = frame.dropna(subset=[y])
    if frame.empty:
        return

    if chart_type == "bar":
        st.bar_chart(frame.set_index(x)[y], height=360)
    elif chart_type == "line":
        st.line_chart(frame.set_index(x)[y], height=360)
    elif chart_type == "pie":
        top = frame.head(12)
        pie = (
            alt.Chart(top)
            .mark_arc(innerRadius=40)
            .encode(
                theta=alt.Theta(field=y, type="quantitative"),
                color=alt.Color(field=x, type="nominal"),
                tooltip=[x, y],
            )
            .properties(height=360)
        )
        st.altair_chart(pie, use_container_width=True)


def render_answer(data: dict[str, Any]) -> None:
    """Render one pipeline response: summary, SQL, table and chart."""
    if not data.get("answerable", True):
        st.info(data.get("summary") or "This question cannot be answered from the schema.")
        return

    if data.get("error"):
        st.warning(data.get("summary") or "The query failed.")
        if data.get("sql"):
            with st.expander("Last SQL attempt"):
                st.code(data["sql"], language="sql")
        st.caption(f"Error: {data['error']}")
        return

    st.markdown(data.get("summary") or "Here are the results.")
    if data.get("sql"):
        with st.expander("SQL query", expanded=False):
            st.code(data["sql"], language="sql")

    columns = data.get("columns") or []
    rows = data.get("rows") or []
    if columns:
        st.dataframe(pd.DataFrame(rows, columns=columns), use_container_width=True)
        render_chart(data.get("chart") or {}, columns, rows)
        st.caption(
            f"{data.get('row_count', len(rows))} row(s) · "
            f"{data.get('attempts', 1)} attempt(s) · "
            f"{data.get('timings', {}).get('total_ms', 0):.0f} ms"
        )


def main() -> None:
    """Run the Streamlit application."""
    settings = get_settings()
    try:
        pipeline = build_pipeline()
    except Exception as exc:
        st.error(
            "Could not initialise the pipeline. Check DB_URL, that the database file "
            f"exists, and that Ollama is running.\n\nDetails: {exc}"
        )
        st.stop()

    st.session_state.setdefault("session_id", uuid.uuid4().hex)
    st.session_state.setdefault("messages", [])

    with st.sidebar:
        st.title("nl2sql-ollama")
        models = fetch_models(settings.ollama_host, settings.llm_model)
        default_index = models.index(settings.llm_model) if settings.llm_model in models else 0
        selected_model = st.selectbox("Ollama model", models, index=default_index)

        st.divider()
        st.subheader("Database")
        st.write(f"**Dialect:** {pipeline.dialect}")
        st.write(f"**Tables:** {len(pipeline.schema.tables)}")
        st.caption(settings.db_url)

        with st.expander("Schema viewer"):
            selected_table = st.selectbox("Table", pipeline.schema.table_names, key="schema_table")
            table = pipeline.schema.tables[selected_table]
            for column in table.columns:
                key = "PK" if column.primary_key else ""
                st.write(f"`{column.name}` {column.type} {key}".rstrip())
            for fk in table.foreign_keys:
                st.caption(f"FK {fk.column} → {fk.referred_table}.{fk.referred_column}")

        st.divider()
        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            pipeline.memory.clear(st.session_state.session_id)
            st.rerun()

    st.header("Ask your database")
    st.caption(
        "Runs fully locally: schema retrieval → SQL generation → AST validation → "
        "read-only execution → summary."
    )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.markdown(message["content"])
            elif message.get("data"):
                render_answer(message["data"])
            else:
                st.markdown(message["content"])

    prompt = st.chat_input("e.g. Top 5 customers by total spending in 2013")
    if not prompt:
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving schema, generating SQL and running the query..."):
            try:
                data = pipeline.ask(
                    prompt,
                    session_id=st.session_state.session_id,
                    model=selected_model,
                )
            except Exception as exc:
                message = f"Something went wrong: {exc}"
                st.error(message)
                st.session_state.messages.append(
                    {"role": "assistant", "content": message, "data": None}
                )
                return
        render_answer(data)

    st.session_state.messages.append(
        {"role": "assistant", "content": data.get("summary", ""), "data": data}
    )


if __name__ == "__main__":
    main()

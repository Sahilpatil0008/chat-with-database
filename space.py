"""Chat with your database on a free Hugging Face Space.

Same rules, safety checks and database as the Streamlit app. Only the page and the way the trained model is run differ:
here it borrows a shared GPU for a few seconds per question. No API key is used.
"""
import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")     # no usage reports; must be set before gradio loads
os.environ.setdefault("PUBLIC_DEMO", "true")

import spaces  # must be imported before torch
import gradio as gr
import pandas as pd
import torch
from pydantic import BaseModel, ValidationError
from transformers import AutoModelForImageTextToText, AutoTokenizer

from app.config import get_settings  # noqa: E402
from app.database.seed import seed  # noqa: E402
from app.services.evaluation_engine import load_reports  # noqa: E402
from app.services.pipeline import ChatWithDatabase  # noqa: E402
from app.services.trained_model import MAX_OUTPUT_TOKENS, ModelError  # noqa: E402
from app.utils import figures  # noqa: E402
from app.utils.helpers import humanize, to_frame  # noqa: E402

MODEL_ID = os.getenv("SPACE_MODEL", "Qwen/Qwen3.5-4B")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
network = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to(DEVICE).eval()


@spaces.GPU(duration=30)
def generate(prompt: str) -> tuple[str, int, int]:
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(DEVICE)
    with torch.inference_mode():
        out = network.generate(**inputs, max_new_tokens=MAX_OUTPUT_TOKENS, do_sample=False)
    size = inputs["input_ids"].shape[1]
    return tokenizer.decode(out[0][size:], skip_special_tokens=True), size, out.shape[1] - size


class SpaceModel:
    """Same interface as app.services.trained_model.TrainedModel."""
    label = MODEL_ID.split("/")[-1].lower()

    def structured(self, system: str, user: str, schema: type[BaseModel], purpose: str) -> BaseModel:
        fields = list(schema.model_fields)
        system += f"\n\nReply with one JSON object and nothing else. Its keys, in this order: {', '.join(fields)}. All values are strings."
        start = f'{{"{fields[0]}": "'      # begin the answer for the model, so that it cannot open with prose
        prompt = tokenizer.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                               tokenize=False, add_generation_prompt=True, enable_thinking=False) + start
        try:
            text, read, written = generate(prompt)
        except Exception as exc:
            # The daily GPU allowance and queue problems arrive here as errors with a readable message.
            raise ModelError(f"The shared GPU could not answer: {str(getattr(exc, 'message', exc))[:300]} Common questions still work without it.") from exc
        service.usage.record(self.label, read, written, purpose)
        try:
            return schema.model_validate_json((start + text)[:(start + text).rindex("}") + 1])
        except (ValueError, ValidationError) as exc:
            raise ModelError("The trained model returned an answer in the wrong format. Try rewording the question.") from exc


settings = get_settings()
seed(settings.database_url)
service = ChatWithDatabase(settings, model=SpaceModel())
snapshot = service.snapshot()

EXAMPLES = ["Which 5 products generated the highest revenue?", "Show monthly revenue growth", "Compare revenue across regions",
            "What were our total sales last month?", "What's the cheapest thing we sell?", "Which customers have written more than four reviews?"]
STATUS = {"answered": "Answered", "clarification": "Needs detail", "unanswerable": "Not in the data", "blocked": "Blocked", "failed": "Failed"}


def ask(question: str, messages: list, conversation: str | None):
    """Answer one question. Yields once at the start, so the question appears immediately."""
    question = (question or "").strip()[:1000]
    hidden = gr.update(visible=False)
    if not question:
        yield messages, conversation, "", gr.update(), gr.update(), gr.update(), gr.update()
        return
    messages = messages + [{"role": "user", "content": question}]
    yield messages, conversation, "", hidden, hidden, hidden, hidden
    conversation = service.conversations.ensure(conversation, question)
    r = service.ask(question, conversation)
    facts = [STATUS[r.status]]
    ok = r.result is not None and r.result.status == "success"
    if ok:
        facts.append(f"{r.result.row_count:,} row{'s' if r.result.row_count != 1 else ''}")
    if r.retries:
        facts.append(f"{r.retries} repair{'s' if r.retries != 1 else ''}")
    facts.append(f"{r.engine}, {r.total_time_ms / 1000:,.1f} s")
    text = r.answer
    if r.resolved_question:
        text = f"*Understood as: {r.resolved_question}*\n\n{text}"
    if r.usage.model_calls and r.attempts:
        text += "\n\n*The trained model wrote this SQL. Check that it matches what you meant.*"
    messages = messages + [{"role": "assistant", "content": f"{text}\n\n`{' · '.join(facts)}`"}]
    chart = table = hidden
    if ok:
        df = to_frame(r.result.columns, r.result.rows)
        kinds = figures.suggest(df)
        if kinds:
            figure, _ = figures.result_figure(df, kinds[0])
            figure.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="#808080")
            figure.update_xaxes(gridcolor="rgba(128,128,128,.25)").update_yaxes(gridcolor="rgba(128,128,128,.25)")
            chart = gr.update(value=figure, visible=True)
        table = gr.update(value=df.rename(columns=lambda c: humanize(c).capitalize()), visible=True)
    sql = r.final_sql or (r.attempts[-1].sql if r.attempts else "")
    checks = ""
    if r.attempts:
        v = r.attempts[-1].validation
        names = {"One read-only statement": v.is_read_only, "Authorised tables and columns": v.tables_allowed, "Bounded row count": v.has_limit, "Approved to run": v.is_valid}
        checks = " · ".join(f"{'✓' if good else '✗'} {name}" for name, good in names.items())
        if r.params:
            checks += "\n\nParameters: " + ", ".join(f"`:{k}` = `{x}`" for k, x in r.params.items())
    yield (messages, conversation, "", chart, table, gr.update(value=sql, visible=bool(sql)), gr.update(value=checks, visible=bool(checks)))


def evaluation_table() -> pd.DataFrame:
    names = {"main": "Main", "paraphrase": "Reworded", "holdout": "Holdout", "blind": "Blind, first run"}
    reports = load_reports()
    latest_blind = next(r.run_id for r in reports if r.dataset == "blind")      # newest first
    rows = [{"Questions": "Blind, after fixes" if r.run_id == latest_blind else names[r.dataset], "Run (UTC)": f"{r.created_at:%Y-%m-%d %H:%M}", "Engine": r.engine, "Correct SQL answers (%)": r.metrics["execution_accuracy_pct"],
             "Wrong answers": r.metrics["wrong_answers"], "Declined": r.metrics["declined_answerable"]} for r in reports]
    return pd.DataFrame(rows)


with gr.Blocks(title="Chat with your database") as demo:
    conversation = gr.State()
    gr.Markdown(f"# Chat with your database\nAsk in plain English. Each answer comes from a real, read-only query on **{len(snapshot.tables)} tables** and "
                f"**{sum(t.row_count for t in snapshot.tables):,} rows** of made-up shop data. No API key is used.")
    with gr.Tab("Chat"):
        chat = gr.Chatbot(height=380, show_label=False, placeholder="Ask about sales, orders, customers, products, payments or reviews")
        with gr.Row():
            box = gr.Textbox(show_label=False, placeholder="Ask a question", scale=8, max_length=1000, autofocus=True)
            send = gr.Button("Ask", variant="primary", scale=1, min_width=80)
            clear = gr.Button("New conversation", scale=1, min_width=190)
        plot = gr.Plot(visible=False, show_label=False)
        table = gr.Dataframe(visible=False, label="Result", interactive=False)
        code = gr.Code(visible=False, label="SQL", language="sql", interactive=False)
        checks = gr.Markdown(visible=False)
        gr.Examples(EXAMPLES, box, label="Try one")
        gr.Markdown(f"Relative dates such as \"last month\" are counted from {snapshot.reference_date}. Common questions are answered by built-in rules. "
                    "Others use a trained model on a shared GPU with a daily limit per visitor. Questions are stored on the server until it restarts, so do not type anything private.")
    with gr.Tab("Tables"):
        for t in snapshot.tables:
            with gr.Accordion(f"{t.table} ({t.row_count:,} rows)", open=False):
                gr.Markdown(t.description)
                gr.Dataframe(pd.DataFrame([{"Column": c.name, "Type": c.type, "Meaning": c.description} for c in t.columns]), interactive=False)
    with gr.Tab("Accuracy"):
        gr.Markdown("Saved results from the project's own evaluation, run with the model on a CPU, not on this Space. "
                    "The **first** blind runs are the ones to expect on new questions. The other sets were used during development.")
        gr.Dataframe(evaluation_table(), interactive=False)
    outputs = [chat, conversation, box, plot, table, code, checks]
    gr.on([send.click, box.submit], ask, [box, chat, conversation], outputs, concurrency_limit=4, api_name=False)
    clear.click(lambda: ([], None, "", *[gr.update(visible=False)] * 4), None, outputs, api_name=False)

if __name__ == "__main__":
    demo.queue(max_size=30).launch(theme=gr.themes.Soft(), show_error=True)

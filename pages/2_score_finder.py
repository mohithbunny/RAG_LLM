"""score_finder: generate test questions from random chunks and measure
retrieval quality with Recall@K and MRR."""
import pandas as pd
import streamlit as st

import config
from app_state import get_pipeline
from evaluation import (
    DEFAULT_KS,
    evaluate,
    generate_test_set,
    load_test_set,
    missing_items,
)

st.set_page_config(page_title="score_finder", page_icon="📊", layout="wide")

MODES = {
    "hybrid": "Hybrid",
    "vector": "Vector",
    "keyword": "Keyword",
    "hybrid+rerank": "Hybrid + rerank",
    "vector+rerank": "Vector + rerank",
    "keyword+rerank": "Keyword + rerank",
}
DEFAULT_MODES = ["hybrid", "vector", "keyword", "hybrid+rerank"]

# ---------------- Header ----------------
top_left, top_right = st.columns([4, 1])
top_left.title("📊 score_finder")
if top_right.button("⬅️ Back to chat", width="stretch"):
    st.switch_page("app.py")

st.caption(
    "Random chunks are turned into questions by the LLM. Each question's source chunk is the "
    "right answer. Retrieval is then scored on how often, and how high, it returns that chunk."
)

if not config.GROQ_API_KEY:
    st.error("GROQ_API_KEY is missing. Add it to `.env` and restart the app.")
    st.stop()
if not (config.CHROMA_DIR / "chroma.sqlite3").exists():
    st.info("No index yet. Add PDFs and click **Re-index** in the chat app first.")
    st.stop()

# ---------------- 1. Test questions ----------------
st.header("1. Test questions")

with st.form("generate"):
    c1, c2, c3 = st.columns([1, 1, 2])
    n = c1.number_input("Number of questions", min_value=1, max_value=200, value=20)
    seed = c2.number_input("Random seed", min_value=0, value=42,
                           help="Same seed + same index = same chunks picked.")
    c3.write("")
    c3.write("")
    generate_clicked = c3.form_submit_button(
        "✨ Generate new test set", width="stretch",
        help="Replaces the saved test set. Makes one LLM call per question.",
    )

if generate_clicked:
    bar = st.progress(0.0, text="Generating questions...")
    try:
        generate_test_set(
            int(n), int(seed),
            progress=lambda i, t: bar.progress(i / t, text=f"Generating question {i}/{t}..."),
        )
    except Exception as e:
        bar.empty()
        st.error(f"Generation failed: {e}")
        st.stop()
    bar.empty()
    st.session_state.pop("eval_results", None)  # old scores no longer match
    st.success("New test set saved to `eval/test_set.json`.")

test_set = load_test_set()
if test_set is None:
    st.info("No test set yet. Choose how many questions you want and click **Generate new test set**.")
    st.stop()

items = test_set["items"]
st.caption(
    f"{len(items)} questions · generated {test_set['created']} with `{test_set['model']}` · "
    f"seed {test_set['seed']} · chunk size {test_set['chunk_size']}/{test_set['chunk_overlap']}"
)

missing = missing_items(test_set)
if missing:
    st.warning(
        f"{len(missing)} question(s) point to chunks that are no longer in the index "
        f"(Q{', Q'.join(map(str, missing))}). They will always score as misses. "
        "This happens after changing chunk settings or removing PDFs; generate a new test set."
    )

questions_df = pd.DataFrame(
    [
        {
            "Q#": it["qid"],
            "Question": it["question"],
            "File": it["file"],
            "Page": it["page"],
            "Chunk no": it["chunk_no"],
            "Source chunk text": it["content"],
        }
        for it in items
    ]
)
st.dataframe(
    questions_df,
    hide_index=True,
    width="stretch",
    column_config={
        "Q#": st.column_config.NumberColumn(width="small"),
        "Question": st.column_config.TextColumn(width="large"),
        "Page": st.column_config.NumberColumn(width="small"),
        "Chunk no": st.column_config.NumberColumn(width="small",
                                                  help="Same numbering as the Chunk Explorer"),
        "Source chunk text": st.column_config.TextColumn(width="medium"),
    },
)

with st.expander("🔍 View the full source chunk of a question"):
    qid = st.selectbox(
        "Question", [it["qid"] for it in items],
        format_func=lambda q: f"Q{q}: {items[q - 1]['question']}",
    )
    it = items[qid - 1]
    st.markdown(f"**{it['file']} — page {it['page']} — chunk {it['chunk_no']}**")
    st.text(it["content"])

# ---------------- 2. Scores ----------------
st.header("2. Retrieval scores")

c1, c2 = st.columns(2)
modes = c1.multiselect(
    "Search modes", list(MODES), default=DEFAULT_MODES, format_func=MODES.get,
    help=f"'+ rerank' modes rescore the top {config.RERANK_CANDIDATES} chunks with "
    f"`{config.RERANKER_MODEL}`.",
)
ks = c2.multiselect("K values", [1, 2, 3, 4, 5, 10, 15, 20], default=DEFAULT_KS)

if st.button("🧮 Calculate Recall@K and MRR", type="primary", disabled=not (modes and ks)):
    pipeline = get_pipeline()
    bar = st.progress(0.0, text="Running retrieval...")
    st.session_state.eval_results = evaluate(
        pipeline, test_set, modes, ks,
        progress=lambda i, t: bar.progress(i / t, text=f"Retrieval {i}/{t}..."),
    )
    bar.empty()

res = st.session_state.get("eval_results")
if not res:
    st.stop()

max_k = res["max_k"]
st.subheader("Summary")
st.caption(
    f"{res['n']} questions. **Recall@K**: share of questions whose source chunk is in the top K "
    f"results. **MRR@{max_k}**: average of 1/rank of the source chunk (0 if not in the top {max_k}). "
    f"The chat sends the top {config.TOP_K} chunks to the LLM, so Recall@{config.TOP_K} is the "
    "share of questions where the LLM gets the right chunk."
)

summary_df = pd.DataFrame(
    [
        {
            "Mode": MODES[row["mode"]],
            **{f"Recall@{k}": row[f"recall@{k}"] for k in res["ks"]},
            f"MRR@{max_k}": row["mrr"],
            "Found": f"{row['found']}/{res['n']}",
        }
        for row in res["summary"]
    ]
)
st.dataframe(
    summary_df,
    hide_index=True,
    width="stretch",
    column_config={
        **{
            f"Recall@{k}": st.column_config.ProgressColumn(
                f"Recall@{k}", min_value=0.0, max_value=1.0, format="percent"
            )
            for k in res["ks"]
        },
        f"MRR@{max_k}": st.column_config.ProgressColumn(
            f"MRR@{max_k}", min_value=0.0, max_value=1.0, format="%.3f"
        ),
    },
)

best = max(res["summary"], key=lambda r: r["mrr"])
shown_k = config.TOP_K if config.TOP_K in res["ks"] else max_k
st.success(
    f"Best mode by MRR: **{MODES[best['mode']]}** "
    f"(MRR {best['mrr']:.3f}, Recall@{shown_k} {best[f'recall@{shown_k}']:.0%})."
)
scored_modes = [row["mode"] for row in res["summary"]]

st.subheader("Per question")
st.caption(
    f"Rank at which each mode returned the source chunk. **—** means not in the top {max_k}."
)
detail_df = pd.DataFrame(
    [
        {
            "Q#": r["qid"],
            "Question": r["question"],
            "File": r["file"],
            "Page": r["page"],
            "Chunk no": r["chunk_no"],
            **{
                f"{MODES[m]} rank": (str(r[m]) if r[m] is not None else "—")
                for m in scored_modes
            },
        }
        for r in res["per_question"]
    ]
)
st.dataframe(detail_df, hide_index=True, width="stretch")

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from rag_pipeline import answer_question


def run_cli() -> None:
    question = " ".join(sys.argv[1:]) or "Why are customers unhappy with credit cards?"
    result = answer_question(question)
    print(result["answer"])


def run_streamlit() -> None:
    import streamlit as st

    st.set_page_config(page_title="CrediTrust Complaint Assistant", layout="wide")
    st.title("CrediTrust Complaint Assistant")
    st.caption("Ask questions over indexed complaint narratives and inspect the retrieved evidence.")

    if "question" not in st.session_state:
        st.session_state.question = "Why are customers unhappy with credit cards?"
    if "product" not in st.session_state:
        st.session_state.product = ""

    left, right = st.columns([3, 1])
    with left:
        question = st.text_input("Question", key="question")
    with right:
        top_k = st.slider("Retrieved chunks", min_value=3, max_value=10, value=5)

    product = st.selectbox(
        "Product filter",
        ["", "Credit Card", "Personal Loan", "Savings Account", "Money Transfer"],
        index=["", "Credit Card", "Personal Loan", "Savings Account", "Money Transfer"].index(
            st.session_state.product
        ),
        format_func=lambda value: value or "All products",
    )
    st.session_state.product = product
    use_llm = st.checkbox(
        "Use local LLM if available",
        value=False,
        help="Calls the Hugging Face generator path when transformers/model weights are installed; otherwise uses the grounded fallback.",
    )

    ask, clear = st.columns([1, 1])
    ask_clicked = ask.button("Ask", type="primary")
    if clear.button("Clear"):
        st.session_state.question = ""
        st.session_state.product = ""
        st.rerun()

    if ask_clicked and question:
        result = answer_question(question, top_k=top_k, product_category=product, use_llm=use_llm)
        st.subheader("Answer")
        st.write(result["answer"])
        st.subheader("Retrieved evidence")
        for item in result["retrieved"]:
            with st.expander(
                f"{item['product_category']} | {item['issue']} | score {item['score']:.3f}",
                expanded=True,
            ):
                st.write(item["text"])
                st.caption(
                    " | ".join(
                        [
                            f"Complaint ID: {item['complaint_id']}",
                            f"Company: {item['company']}",
                            f"State: {item['state']}",
                            f"Date: {item['date_received']}",
                        ]
                    )
                )


if __name__ == "__main__":
    try:
        import streamlit  # noqa: F401

        run_streamlit()
    except Exception:
        run_cli()

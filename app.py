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
    st.caption("Ask questions over the CFPB complaint sample vector store.")

    product = st.selectbox(
        "Product filter",
        ["", "Credit Card", "Personal Loan", "Savings Account", "Money Transfer"],
        format_func=lambda value: value or "All products",
    )
    question = st.text_input("Question", "Why are customers unhappy with credit cards?")
    top_k = st.slider("Retrieved chunks", min_value=3, max_value=10, value=5)

    if st.button("Ask") and question:
        result = answer_question(question, top_k=top_k, product_category=product)
        st.subheader("Answer")
        st.write(result["answer"])
        st.subheader("Retrieved evidence")
        for item in result["retrieved"]:
            st.markdown(
                f"**{item['product_category']} | {item['issue']} | score {item['score']:.3f}**"
            )
            st.write(item["text"])


if __name__ == "__main__":
    try:
        import streamlit  # noqa: F401

        run_streamlit()
    except Exception:
        run_cli()

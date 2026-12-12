"""Simple Streamlit interface for document RAG."""
import streamlit as st
from src.ask import answer
st.set_page_config(page_title="Enterprise Document Q&A",page_icon="📚")
st.title("Enterprise Document Intelligence")
st.write("Ask questions about documents indexed locally.")
question=st.text_input("Your question")
if st.button("Ask") and question.strip():
 try:
  result,hits=answer(question)
  st.markdown("### Answer"); st.write(result)
  st.markdown("### Retrieved evidence")
  for i,h in enumerate(hits,1):
   with st.expander(f"[{i}] {h['source']} · page {h.get('page')} · score {h['score']:.3f}"):
    st.write(h["text"])
 except Exception as e: st.error(str(e))
st.caption("Review source passages. Generated answers may be incomplete.")

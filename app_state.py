"""Streamlit resources shared by all pages (one cached pipeline per process)."""
import streamlit as st

from rag_chain import RAGPipeline


@st.cache_resource(show_spinner="Loading embedding model and vector store...")
def get_pipeline() -> RAGPipeline:
    return RAGPipeline()

"""profile-rag: extractive hybrid RAG over Aditya Chunduri's public profile."""
import os

# onnxruntime reports usage to Microsoft on model load unless this is set before it loads.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

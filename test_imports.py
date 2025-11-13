#!/usr/bin/env python3
"""
Test script to check what's wrong with the enhanced app
"""

print("🧪 Testing Enhanced App Imports...")

try:
    print("1. Testing basic imports...")
    import os
    import json
    import re
    import streamlit as st
    print("✅ Basic imports successful")
except Exception as e:
    print(f"❌ Basic imports failed: {e}")
    exit(1)

try:
    print("2. Testing pandas and numpy...")
    import pandas as pd
    import numpy as np
    print("✅ Pandas/Numpy successful")
except Exception as e:
    print(f"❌ Pandas/Numpy failed: {e}")

try:
    print("3. Testing plotly...")
    import plotly.express as px
    import plotly.graph_objects as go
    print("✅ Plotly successful")
except Exception as e:
    print(f"❌ Plotly failed: {e}")

try:
    print("4. Testing langchain...")
    from langchain_community.document_loaders import WebBaseLoader
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    from langchain_groq import ChatGroq
    print("✅ LangChain successful")
except Exception as e:
    print(f"❌ LangChain failed: {e}")

try:
    print("5. Testing sentence transformers...")
    from sentence_transformers import SentenceTransformer
    print("✅ Sentence Transformers successful")
except Exception as e:
    print(f"❌ Sentence Transformers failed: {e}")

try:
    print("6. Testing FAISS...")
    from langchain.vectorstores import FAISS
    print("⚠️ FAISS import successful (but deprecated)")
except Exception as e:
    print(f"❌ FAISS failed: {e}")
    try:
        from langchain_community.vectorstores import FAISS
        print("✅ FAISS community import successful")
    except Exception as e2:
        print(f"❌ FAISS community also failed: {e2}")

try:
    print("7. Testing enhanced_app import...")
    import enhanced_app
    print("✅ Enhanced app import successful")
except Exception as e:
    print(f"❌ Enhanced app import failed: {e}")
    print(f"   Error details: {str(e)}")

print("\n🔍 Checking environment variables...")
from dotenv import load_dotenv
load_dotenv()

google_key = os.getenv("GOOGLE_API_KEY")
groq_key = os.getenv("GROQ_API_KEY")

print(f"   GOOGLE_API_KEY: {'✅ Set' if google_key else '❌ Not set'}")
print(f"   GROQ_API_KEY: {'✅ Set' if groq_key else '❌ Not set'}")

print("\n🎉 Import test completed!")

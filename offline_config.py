"""
Offline Configuration for SOURCE SENSE AI
Use this when API quotas are exceeded or for completely offline operation
"""

import os
from sentence_transformers import SentenceTransformer
import streamlit as st

# Offline mode settings
OFFLINE_MODE = True
USE_LOCAL_EMBEDDINGS_ONLY = True
DISABLE_GOOGLE_APIS = True

# Local model configurations
LOCAL_MODELS = {
    "embeddings": "all-MiniLM-L6-v2",  # Fast and efficient
    "embeddings_large": "all-mpnet-base-v2",  # More accurate but slower
    "sentence_similarity": "paraphrase-MiniLM-L6-v2"
}

# Offline-compatible features
OFFLINE_FEATURES = {
    "sentiment_analysis": True,  # TextBlob works offline
    "topic_relevance": True,     # Mathematical calculation
    "text_processing": True,     # All text processing
    "knowledge_graphs": False,   # Requires LLM for entity extraction
    "chat_basic": True,          # Simple text-based responses
    "chat_advanced": False,      # Requires vector embeddings
    "report_generation": True,   # PDF generation works offline
}

class OfflineEmbeddings:
    """Optimized local embeddings for offline use"""
    
    def __init__(self, model_name=None):
        if model_name is None:
            model_name = LOCAL_MODELS["embeddings"]
        
        try:
            self.model = SentenceTransformer(model_name)
            st.success(f"✅ Loaded offline embeddings: {model_name}")
        except Exception as e:
            st.error(f"❌ Failed to load offline embeddings: {e}")
            self.model = None
    
    def embed_documents(self, texts):
        """Embed multiple documents"""
        if self.model is None:
            return []
        
        # Process in batches to avoid memory issues
        batch_size = 32
        embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_embeddings = self.model.encode(batch)
            embeddings.extend(batch_embeddings.tolist())
        
        return embeddings
    
    def embed_query(self, text):
        """Embed a single query"""
        if self.model is None:
            return []
        
        return self.model.encode([text])[0].tolist()

class OfflineAnalyzer:
    """Simplified analyzer that works without external APIs"""
    
    def __init__(self):
        self.embeddings = OfflineEmbeddings()
    
    def analyze_content_offline(self, documents, topics=""):
        """Perform analysis using only offline methods"""
        
        # Basic text analysis
        total_words = sum(len(doc.page_content.split()) for doc in documents)
        total_chars = sum(len(doc.page_content) for doc in documents)
        
        # Extract key topics using simple frequency analysis
        from collections import Counter
        import re
        
        all_text = " ".join([doc.page_content for doc in documents])
        words = re.findall(r'\b\w+\b', all_text.lower())
        
        # Filter out common stop words
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'can', 'this', 'that', 'these', 'those'}
        
        filtered_words = [word for word in words if len(word) > 3 and word not in stop_words]
        word_freq = Counter(filtered_words)
        
        # Get top topics
        top_words = [word for word, count in word_freq.most_common(10)]
        
        # Create basic analysis
        analysis = {
            "summary": f"Analyzed {len(documents)} documents containing {total_words} words. Key themes relate to {', '.join(top_words[:5])}.",
            "key_topics": top_words[:8],
            "insights": [
                f"Document collection contains {total_words} words across {len(documents)} sources",
                f"Most frequent topics: {', '.join(top_words[:3])}",
                f"Average document length: {total_words // len(documents)} words" if documents else "No documents"
            ],
            "roadmap": [
                {"step": 1, "title": "Foundation", "description": "Review key concepts", "focus_areas": top_words[:3]},
                {"step": 2, "title": "Deep Dive", "description": "Explore specific topics", "focus_areas": top_words[3:6]},
                {"step": 3, "title": "Advanced", "description": "Synthesize knowledge", "focus_areas": top_words[6:8]}
            ],
            "questions": [
                f"What are the main applications of {top_words[0] if top_words else 'the topic'}?",
                f"How does {top_words[1] if len(top_words) > 1 else 'this concept'} relate to current trends?",
                f"What are the future implications of {top_words[2] if len(top_words) > 2 else 'these developments'}?"
            ],
            "offline_mode": True
        }
        
        return analysis

def get_offline_tips():
    """Get tips for using the platform in offline mode"""
    return [
        "🔄 **Offline Mode Active**: Using local processing only",
        "📊 **Available Features**: Text analysis, sentiment scoring, basic insights",
        "❌ **Limited Features**: Advanced chat, knowledge graphs require internet",
        "💡 **Tip**: Focus on text input and PDF analysis for best offline results",
        "🚀 **Performance**: Faster processing with local models",
        "💾 **Privacy**: All processing happens on your device"
    ]

def check_offline_capabilities():
    """Check what features are available offline"""
    available = []
    unavailable = []
    
    for feature, status in OFFLINE_FEATURES.items():
        if status:
            available.append(feature.replace('_', ' ').title())
        else:
            unavailable.append(feature.replace('_', ' ').title())
    
    return available, unavailable

# Configuration for reduced functionality mode
REDUCED_FUNCTIONALITY_CONFIG = {
    "max_documents": 5,
    "max_text_length": 10000,
    "batch_size": 16,
    "enable_caching": True,
    "show_debug_info": True
}

def create_offline_env():
    """Create environment file for offline use"""
    offline_env = """# Offline Configuration
# Set these to enable offline-only mode

OFFLINE_MODE=true
USE_LOCAL_EMBEDDINGS_ONLY=true
DISABLE_GOOGLE_APIS=true

# Optional: Keep these empty for offline mode
GOOGLE_API_KEY=
GROQ_API_KEY=your_groq_key_here

# Note: Groq API still works for text generation
# Only Google embeddings are replaced with local ones
"""
    
    with open(".env.offline", "w") as f:
        f.write(offline_env)
    
    return ".env.offline created successfully"

if __name__ == "__main__":
    print("🔧 Offline Configuration for SOURCE SENSE AI")
    print("=" * 60)
    
    available, unavailable = check_offline_capabilities()
    
    print("✅ Available Offline Features:")
    for feature in available:
        print(f"   • {feature}")
    
    print("\n❌ Requires Internet Connection:")
    for feature in unavailable:
        print(f"   • {feature}")
    
    print(f"\n📝 {create_offline_env()}")
    print("\n💡 To use offline mode:")
    print("   1. Copy .env.offline to .env")
    print("   2. Run the application normally")
    print("   3. Local embeddings will be used automatically")

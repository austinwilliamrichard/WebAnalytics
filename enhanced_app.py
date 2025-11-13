import os
import json
import re
import streamlit as st
from dotenv import load_dotenv
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import networkx as nx
from pyvis.network import Network
import tempfile
from io import BytesIO
from datetime import datetime

# LangChain imports
from langchain_community.document_loaders import WebBaseLoader, PyPDFLoader
try:
    from langchain_community.document_loaders import YoutubeLoader
    YOUTUBE_LOADER_AVAILABLE = True
except ImportError:
    YOUTUBE_LOADER_AVAILABLE = False

# YouTube transcript imports with fallback
try:
    import youtube_transcript_api
    from youtube_transcript_api import YouTubeTranscriptApi
    YOUTUBE_TRANSCRIPT_AVAILABLE = True
except ImportError:
    try:
        import subprocess
        import sys
        subprocess.check_call([sys.executable, "-m", "pip", "install", "youtube-transcript-api"])
        from youtube_transcript_api import YouTubeTranscriptApi
        YOUTUBE_TRANSCRIPT_AVAILABLE = True
    except:
        YOUTUBE_TRANSCRIPT_AVAILABLE = False
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory

# Text analysis imports
from textblob import TextBlob
import nltk
from collections import Counter
from sentence_transformers import SentenceTransformer

# Report generation
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors

# Load environment variables
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Local embeddings wrapper for FAISS compatibility
class LocalEmbeddings:
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        self.model = SentenceTransformer(model_name)
    
    def embed_documents(self, texts):
        """Embed a list of documents"""
        return self.model.encode(texts).tolist()
    
    def embed_query(self, text):
        """Embed a single query"""
        return self.model.encode([text])[0].tolist()

# Thread-safe Google embeddings wrapper
class ThreadSafeGoogleEmbeddings:
    def __init__(self, api_key):
        self.api_key = api_key
        self._embeddings = None
        
    def _get_embeddings(self):
        """Lazy initialization of embeddings"""
        if self._embeddings is None:
            try:
                # Import here to avoid early initialization issues
                from langchain_google_genai import GoogleGenerativeAIEmbeddings
                self._embeddings = GoogleGenerativeAIEmbeddings(
                    model="models/embedding-001", 
                    google_api_key=self.api_key
                )
            except Exception as e:
                raise e
        return self._embeddings
    
    def embed_documents(self, texts):
        """Embed a list of documents"""
        try:
            embeddings = self._get_embeddings()
            return embeddings.embed_documents(texts)
        except Exception as e:
            raise RuntimeError(f"Google embeddings failed: {e}")
    
    def embed_query(self, text):
        """Embed a single query"""
        try:
            embeddings = self._get_embeddings()
            return embeddings.embed_query(text)
        except Exception as e:
            raise RuntimeError(f"Google embeddings failed: {e}")

# Initialize models with fallback
@st.cache_resource
def initialize_models():
    try:
        llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0, api_key=GROQ_API_KEY)
        
        # Try Google embeddings first, fallback to local
        try:
            # Check if Google API key is properly set
            if not GOOGLE_API_KEY or GOOGLE_API_KEY.strip() == "" or GOOGLE_API_KEY == "your_google_api_key_here":
                raise ValueError("Google API key not configured")
            
            # Use thread-safe wrapper to avoid asyncio issues
            embeddings = ThreadSafeGoogleEmbeddings(GOOGLE_API_KEY)
            
            # Test the embeddings with a small query
            test_result = embeddings.embed_query("test")
            embedding_type = "Google Gemini"
            st.success("🌐 Google Gemini embeddings loaded successfully!")
                
        except Exception as e:
            error_msg = str(e)
            if "event loop" in error_msg.lower() or "asyncio" in error_msg.lower():
                pass  # Silent fallback to local embeddings
            elif "credentials" in error_msg.lower():
                st.info("🔑 Google credentials not configured, using local embeddings")
            elif "quota" in error_msg.lower() or "429" in error_msg:
                st.warning("📊 Google API quota exceeded, using local embeddings")
            elif "api key" in error_msg.lower() or not GOOGLE_API_KEY:
                st.info("🔧 Google API key not set, using local embeddings")
            else:
                st.warning(f"⚠️ Google embeddings failed: {error_msg[:80]}...")
            
            embeddings = LocalEmbeddings()
            embedding_type = "Local Sentence Transformers"
            st.success("🔄 Local embeddings loaded successfully!")
        
        sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        st.success(f"✅ Models initialized successfully! Using {embedding_type} for embeddings.")
        return llm, embeddings, sentence_model
    except Exception as e:
        st.error(f"Error initializing models: {e}")
        return None, None, None

# Multi-source document loader
class MultiSourceLoader:
    def __init__(self):
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    
    def load_from_url(self, url):
        try:
            loader = WebBaseLoader(url)
            return loader.load()
        except Exception as e:
            st.error(f"Error loading URL {url}: {e}")
            return []
    
    def load_from_youtube(self, url):
        try:
            import re
            
            # Validate YouTube URL format
            youtube_pattern = r'(https?://)?(www\.)?(youtube|youtu|youtube-nocookie)\.(com|be)/'
            if not re.search(youtube_pattern, url):
                st.error("Please provide a valid YouTube URL")
                return []
            
            # Skip the problematic YoutubeLoader and go straight to reliable methods
            st.info("🔄 Loading YouTube content using reliable method...")
            
            # Method 1: Enhanced web scraping (most reliable)
            try:
                import requests
                from bs4 import BeautifulSoup
                import json
                
                # Extract video ID
                video_id_match = re.search(r'(?:v=|\/)([0-9A-Za-z_-]{11}).*', url)
                if not video_id_match:
                    raise ValueError("Could not extract video ID from URL")
                
                video_id = video_id_match.group(1)
                
                # Get video page with headers to avoid blocking
                headers = {
                    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
                }
                response = requests.get(f"https://www.youtube.com/watch?v={video_id}", headers=headers)
                soup = BeautifulSoup(response.content, 'html.parser')
                
                # Extract title (clean it up)
                title_tag = soup.find('title')
                title = title_tag.text.replace(' - YouTube', '') if title_tag else "YouTube Video"
                
                # Try to extract description and other metadata from JSON-LD
                content_parts = [f"Title: {title}"]
                
                # Look for JSON-LD structured data
                json_scripts = soup.find_all('script', type='application/ld+json')
                for script in json_scripts:
                    try:
                        data = json.loads(script.string)
                        if isinstance(data, list):
                            data = data[0]
                        
                        if 'description' in data:
                            content_parts.append(f"Description: {data['description'][:500]}")
                        if 'keywords' in data:
                            content_parts.append(f"Keywords: {data['keywords']}")
                        if 'uploadDate' in data:
                            content_parts.append(f"Upload Date: {data['uploadDate']}")
                        if 'duration' in data:
                            content_parts.append(f"Duration: {data['duration']}")
                    except:
                        continue
                
                # Try to extract meta description
                meta_desc = soup.find('meta', attrs={'name': 'description'})
                if meta_desc and meta_desc.get('content'):
                    content_parts.append(f"Meta Description: {meta_desc['content']}")
                
                # Try to extract keywords from meta tags
                meta_keywords = soup.find('meta', attrs={'name': 'keywords'})
                if meta_keywords and meta_keywords.get('content'):
                    content_parts.append(f"Tags: {meta_keywords['content']}")
                
                # Create enhanced content
                enhanced_content = "\n\n".join(content_parts)
                enhanced_content += f"\n\nURL: {url}\nVideo ID: {video_id}"
                enhanced_content += "\n\nNote: This content was extracted from YouTube page metadata. The analysis is based on title, description, and available metadata."
                
                # Create document with enhanced content
                from langchain.schema import Document
                doc = Document(
                    page_content=enhanced_content,
                    metadata={
                        "source": url, 
                        "type": "youtube_metadata", 
                        "title": title,
                        "video_id": video_id
                    }
                )
                
                st.success("✅ Successfully extracted YouTube video content")
                return [doc]
                
            except Exception as e1:
                st.error(f"❌ YouTube content extraction failed: {str(e1)[:100]}...")
                
                # Method 2: Minimal fallback
                try:
                    video_id_match = re.search(r'(?:v=|\/)([0-9A-Za-z_-]{11}).*', url)
                    if video_id_match:
                        video_id = video_id_match.group(1)
                        
                        # Create minimal document
                        from langchain.schema import Document
                        doc = Document(
                            page_content=f"YouTube Video\nURL: {url}\nVideo ID: {video_id}\nNote: Basic YouTube video reference - metadata extraction failed but video can still be referenced for analysis.",
                            metadata={"source": url, "type": "youtube_reference", "video_id": video_id}
                        )
                        
                        st.warning("⚠️ Created basic YouTube reference (metadata extraction failed)")
                        return [doc]
                        
                except Exception as e2:
                    st.error(f"❌ All YouTube methods failed: {str(e2)[:100]}...")
                    return []
                        
        except Exception as e:
            st.error(f"❌ YouTube loading error: {e}")
            return []
    
    def load_from_pdf(self, pdf_file):
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(pdf_file.getvalue())
                tmp_file_path = tmp_file.name
            
            loader = PyPDFLoader(tmp_file_path)
            docs = loader.load()
            os.unlink(tmp_file_path)
            return docs
        except Exception as e:
            st.error(f"Error loading PDF: {e}")
            return []
    
    def load_from_text(self, text):
        from langchain.schema import Document
        return [Document(page_content=text, metadata={"source": "user_input"})]

# Knowledge Graph Generator
class KnowledgeGraphGenerator:
    def __init__(self, llm):
        self.llm = llm
        self.extraction_prompt = ChatPromptTemplate.from_messages([
            """You are an expert knowledge graph extractor. Extract entities and relationships ONLY related to the focus topics.

Text to analyze: {text}

Focus topics: {topics}

CRITICAL INSTRUCTIONS:
1. ONLY extract entities that are directly related to the focus topics: {topics}
2. IGNORE entities that are not connected to these focus topics
3. Prioritize relationships between focus topic entities
4. If no focus topics provided, extract general key concepts

IMPORTANT: Return ONLY valid JSON in this exact format:
{{
    "entities": ["focus-related-entity1", "focus-related-entity2", "focus-related-entity3"],
    "relationships": [
        {{"source": "focus-related-entity1", "target": "focus-related-entity2", "relation": "specific relationship"}},
        {{"source": "focus-related-entity2", "target": "focus-related-entity3", "relation": "specific relationship"}}
    ]
}}

Extract 5-10 entities that are RELEVANT to focus topics and 3-8 meaningful relationships between them.
Return ONLY the JSON, no other text."""
        ])
    
    def generate_graph(self, documents, topics=""):
        entities = set()
        relationships = []
        
        if not documents:
            return [], []
        
        # Filter documents by topic relevance if topics provided
        if topics and topics.strip():
            topic_keywords = [t.strip().lower() for t in topics.split(',')]
            
            # Score documents by topic relevance
            scored_docs = []
            for doc in documents:
                content_lower = doc.page_content.lower()
                score = sum(1 for keyword in topic_keywords if keyword in content_lower)
                scored_docs.append((score, doc))
            
            # Sort by relevance and take top document (reduced to 1 for token limits)
            scored_docs.sort(key=lambda x: x[0], reverse=True)
            relevant_docs = [doc for score, doc in scored_docs[:1] if score > 0]
            
            if not relevant_docs:
                relevant_docs = documents[:1]  # Fallback to original if no matches (reduced for token limits)
            
            process_docs = relevant_docs
        else:
            process_docs = documents[:1]
        
        # Process filtered documents
        for i, doc in enumerate(process_docs):
            try:
                if not doc.page_content.strip():
                    continue
                    
                # Use first 300 characters to stay within token limits
                text_content = doc.page_content[:300]
                
                prompt = self.extraction_prompt.format_prompt(
                    text=text_content, 
                    topics=topics or "general analysis"
                )
                response = self.llm.invoke(prompt)
                
                # Parse JSON response with multiple strategies
                parsed_data = self.parse_graph_json(response.content)
                
                if parsed_data:
                    entities.update(parsed_data.get('entities', []))
                    relationships.extend(parsed_data.get('relationships', []))
                    
            except Exception as e:
                st.warning(f"Error processing document {i+1}: {str(e)[:50]}...")
                continue
        
        # Filter and clean entities
        clean_entities = [e.strip() for e in entities if e and e.strip()]
        clean_relationships = []
        
        # Validate relationships
        for rel in relationships:
            if (isinstance(rel, dict) and 
                'source' in rel and 'target' in rel and 'relation' in rel and
                rel['source'] in clean_entities and rel['target'] in clean_entities):
                clean_relationships.append(rel)
        
        return clean_entities[:15], clean_relationships[:20]  # Limit for performance
    
    def parse_graph_json(self, text):
        """Parse JSON response with multiple fallback strategies"""
        
        # Strategy 1: Direct JSON parsing
        try:
            return json.loads(text.strip())
        except:
            pass
        
        # Strategy 2: Extract from code blocks
        try:
            json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL | re.IGNORECASE)
            if json_match:
                return json.loads(json_match.group(1))
        except:
            pass
        
        # Strategy 3: Find JSON object
        try:
            json_match = re.search(r'\{.*\}', text, re.DOTALL)
            if json_match:
                return json.loads(json_match.group(0))
        except:
            pass
        
        # Strategy 4: Create fallback from text analysis
        lines = text.split('\n')
        entities = []
        relationships = []
        
        # Extract potential entities (capitalized words)
        for line in lines:
            words = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', line)
            entities.extend(words[:3])  # Limit per line
        
        # Create some basic relationships if we have entities
        unique_entities = list(set(entities))[:8]
        if len(unique_entities) >= 2:
            for i in range(min(3, len(unique_entities)-1)):
                relationships.append({
                    "source": unique_entities[i],
                    "target": unique_entities[i+1],
                    "relation": "related to"
                })
        
        return {
            "entities": unique_entities,
            "relationships": relationships
        }
    
    def create_network_graph(self, entities, relationships):
        G = nx.Graph()
        
        # Add nodes
        for entity in entities:
            G.add_node(entity)
        
        # Add edges
        for rel in relationships:
            if rel['source'] in entities and rel['target'] in entities:
                G.add_edge(rel['source'], rel['target'], label=rel['relation'])
        
        return G
    
    def visualize_graph(self, G, topics=""):
        try:
            import tempfile
            import json
            
            # Create network with pyvis - full width and height
            net = Network(height="600px", width="100%", bgcolor="#222222", font_color="white")
            net.from_nx(G)
            
            # Simple customization - just like before but bigger
            topic_keywords = [t.strip().lower() for t in topics.split(',') if t.strip()] if topics else []
            
            for node in net.nodes:
                # Check if node is topic-related
                is_topic_related = any(keyword in node["label"].lower() for keyword in topic_keywords) if topic_keywords else False
                node["color"] = "#ff6b6b" if is_topic_related else "#4ecdc4"
                node["size"] = 25
                node["font"] = {"size": 16, "color": "white"}
            
            # Simple edges
            for edge in net.edges:
                edge["color"] = "#888888"
                edge["width"] = 2
            
            # Set network options
            net.set_options("""
            var options = {
                "physics": {
                    "enabled": true,
                    "stabilization": {"iterations": 100},
                    "barnesHut": {
                        "gravitationalConstant": -2000,
                        "centralGravity": 0.3,
                        "springLength": 95,
                        "springConstant": 0.04,
                        "damping": 0.09
                    }
                },
                "interaction": {
                    "dragNodes": true,
                    "dragView": true,
                    "zoomView": true,
                    "hover": true
                }
            }
            """)
            
            # Generate HTML using pyvis
            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".html", mode='w', encoding='utf-8')
            net.save_graph(temp_file.name)
            temp_file.close()
            
            # Read and modify the HTML
            with open(temp_file.name, 'r', encoding='utf-8') as f:
                html_content = f.read()
            
            # Modify the HTML to make it full width and centered
            html_content = html_content.replace(
                'width: 100%; height: 600px;',
                'width: 100%; height: 600px; margin: 0 auto; display: block; border: 2px solid #444444; border-radius: 10px;'
            )
            
            # Clean up temp file
            import os
            try:
                os.unlink(temp_file.name)
            except:
                pass
            
            return html_content
            
        except Exception as e:
            # Fallback: Simple text representation
            st.warning(f"Visualization error: {e}. Showing text representation.")
            
            fallback_html = f"""
            <div style="background-color: #222222; color: white; padding: 20px; border-radius: 10px; width: 100%; height: 400px; margin: 0 auto; overflow-y: auto;">
                <h3>🕸️ Knowledge Graph (Text View)</h3>
                <h4>🔗 Entities ({len(G.nodes())} total):</h4>
                <ul>
                    {''.join([f'<li>{node}</li>' for node in G.nodes()])}
                </ul>
                <h4>↔️ Relationships ({len(G.edges())} total):</h4>
                <ul>
                    {''.join([f'<li>{edge[0]} ↔ {edge[1]}</li>' for edge in G.edges()])}
                </ul>
            </div>
            """
            
            return fallback_html

# Enhanced Analysis Engine
class EnhancedAnalyzer:
    def __init__(self, llm, embeddings):
        self.llm = llm
        self.embeddings = embeddings
        self.analysis_prompt = ChatPromptTemplate.from_messages([
            """You are an expert SOURCE SENSE AI System. Analyze content with STRICT FOCUS on the specified topics.

Content: {content}
Focus Topics: {topics}

CRITICAL INSTRUCTIONS:
1. If focus topics are provided, analyze ONLY information related to: {topics}
2. IGNORE content not related to the focus topics
3. Prioritize insights, summaries, and findings about the focus topics
4. If no focus topics, provide general comprehensive analysis

IMPORTANT: Return ONLY valid JSON in this exact format:
{{
    "summary": "Detailed summary focusing SPECIFICALLY on: {topics}",
    "key_topics": ["focus-topic-related1", "focus-topic-related2", "focus-topic-related3"],
    "insights": ["insight about focus topics", "finding related to focus topics", "analysis of focus topics"],
    "roadmap": [
        {{"step": 1, "title": "Focus Topic Foundation", "description": "Basic concepts about focus topics"}},
        {{"step": 2, "title": "Focus Topic Deep Dive", "description": "Advanced exploration of focus topics"}}
    ],
    "questions": ["question about focus topics?", "how does focus topic work?"],
    "recommendations": ["explore more about focus topics", "related focus topic areas"]
}}

Make everything LASER-FOCUSED on the specified topics. Return ONLY the JSON, no other text."""
        ])
    
    def analyze_content(self, documents, topics=""):
        try:
            # Filter and prioritize content based on focus topics
            if topics and topics.strip():
                # Create expanded keyword list with related terms
                topic_keywords = []
                for topic in topics.split(','):
                    base_topic = topic.strip().lower()
                    topic_keywords.append(base_topic)
                    
                    # Add related terms for common topics
                    if base_topic in ['dsa', 'data structures', 'algorithms']:
                        topic_keywords.extend(['data structure', 'algorithm', 'programming', 'coding', 'leetcode', 'array', 'linked list', 'tree', 'graph', 'sorting', 'searching', 'dynamic programming', 'recursion', 'stack', 'queue'])
                    elif base_topic in ['ai', 'artificial intelligence', 'machine learning', 'ml']:
                        topic_keywords.extend(['neural network', 'deep learning', 'model', 'training', 'prediction', 'classification', 'regression'])
                    elif base_topic in ['web development', 'frontend', 'backend']:
                        topic_keywords.extend(['javascript', 'html', 'css', 'react', 'node', 'api', 'database'])
                
                # Score documents by topic relevance with fuzzy matching
                scored_docs = []
                for doc in documents:
                    content_lower = doc.page_content.lower()
                    score = 0
                    
                    # Direct keyword matches
                    for keyword in topic_keywords:
                        if keyword in content_lower:
                            score += 2  # Higher weight for direct matches
                    
                    # Partial matches (substring matching)
                    for keyword in topic_keywords:
                        if len(keyword) > 3:  # Only for longer keywords
                            for word in content_lower.split():
                                if keyword in word or word in keyword:
                                    score += 1
                    
                    scored_docs.append((score, doc))
                
                # Sort by relevance and take top document
                scored_docs.sort(key=lambda x: x[0], reverse=True)
                
                # Use more lenient threshold - accept documents with any score > 0
                relevant_docs = [doc for score, doc in scored_docs[:1] if score > 0]
                
                if not relevant_docs:
                    # Even more lenient - check if any document contains any alphabetic content
                    content_docs = [doc for doc in documents[:1] if any(c.isalpha() for c in doc.page_content)]
                    if content_docs:
                        st.info(f"🔍 Analyzing available content for insights related to '{topics}'")
                        relevant_docs = content_docs
                    else:
                        st.warning(f"⚠️ No meaningful content found. Using available data.")
                        relevant_docs = documents[:1]
                else:
                    st.success(f"🎯 Found relevant content for '{topics}' analysis")
                
                content = "\n\n".join([doc.page_content[:400] for doc in relevant_docs])
            else:
                # No focus topics - use all content (reduced for token limits)
                content = "\n\n".join([doc.page_content[:400] for doc in documents[:1]])
            
            if not content.strip():
                st.error("❌ No content found to analyze. Please check your input.")
                return {}
            
            prompt = self.analysis_prompt.format_prompt(content=content, topics=topics or "general analysis")
            response = self.llm.invoke(prompt)
            
            parsed_result = self.parse_json_response(response.content)
            
            return parsed_result
        except Exception as e:
            st.error(f"Analysis error: {e}")
            return {}
    
    def parse_json_response(self, text):
        """Parse JSON response with multiple fallback strategies"""
        
        # Strategy 1: Try direct JSON parsing
        try:
            return json.loads(text.strip())
        except:
            pass
        
        # Strategy 2: Extract JSON from markdown code blocks
        try:
            json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL | re.IGNORECASE)
            if json_match:
                return json.loads(json_match.group(1))
        except:
            pass
        
        # Strategy 3: Find JSON object in text
        try:
            json_match = re.search(r'\{.*\}', text, re.DOTALL)
            if json_match:
                return json.loads(json_match.group(0))
        except:
            pass
        
        # Strategy 4: Create fallback response from text analysis
        # Note: Fallback analysis when JSON parsing fails
        
        # Simple text analysis as fallback
        lines = text.split('\n')
        summary = text[:500] + "..." if len(text) > 500 else text
        
        # Extract potential topics from text
        words = re.findall(r'\b[A-Z][a-z]+\b', text)
        key_topics = list(set(words))[:5] if words else ["General Analysis"]
        
        return {
            "summary": summary,
            "key_topics": key_topics,
            "insights": [f"Analysis based on {len(lines)} lines of content", "LLM response parsing failed, using text fallback"],
            "roadmap": [
                {"step": 1, "title": "Review Content", "description": "Examine the provided analysis"},
                {"step": 2, "title": "Extract Insights", "description": "Identify key patterns and themes"}
            ],
            "questions": ["What are the main themes in this content?", "How can this information be applied?"],
            "recommendations": ["Review the original content", "Try with more specific topics"]
        }

# Conversational Chatbot
class ConversationalBot:
    def __init__(self, llm, embeddings):
        self.llm = llm
        self.embeddings = embeddings
        self.vectorstore = None
        self.conversation_chain = None
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )
    
    def setup_vectorstore(self, documents):
        try:
            if documents and len(documents) > 0:
                # Filter out empty documents
                valid_docs = [doc for doc in documents if doc.page_content.strip()]
                
                if not valid_docs:
                    st.warning("⚠️ No valid content found for vectorstore. Using simple chat mode.")
                    return False
                
                # Limit documents to avoid quota issues (reduced for token limits)
                limited_docs = valid_docs[:2] if len(valid_docs) > 2 else valid_docs
                
                # Try to create vectorstore
                try:
                    self.vectorstore = FAISS.from_documents(limited_docs, self.embeddings)
                    self.conversation_chain = ConversationalRetrievalChain.from_llm(
                        llm=self.llm,
                        retriever=self.vectorstore.as_retriever(search_kwargs={"k": 3}),
                        memory=self.memory,
                        return_source_documents=True
                    )
                    st.success(f"✅ Advanced chat enabled with {len(limited_docs)} documents!")
                    return True
                except Exception as e:
                    if "quota" in str(e).lower() or "429" in str(e) or "embedding" in str(e).lower():
                        st.info("💬 Using simple chat mode (embedding limits reached)")
                        return False
                    else:
                        st.warning(f"⚠️ Vectorstore creation failed: {str(e)[:100]}...")
                        return False
        except Exception as e:
            st.warning(f"Vectorstore setup error: {e}")
        return False
    
    def chat(self, question):
        if self.conversation_chain:
            try:
                response = self.conversation_chain({"question": question})
                return response["answer"]
            except Exception as e:
                return f"Chat error: {e}"
        else:
            # Fallback: Simple context-based chat without vectorstore
            return self.simple_chat(question)
    
    def simple_chat(self, question):
        """Fallback chat method without vectorstore"""
        try:
            # Use session state content instead of instance variable
            import streamlit as st
            
            # Check if we have analysis data in session state
            analysis_data = st.session_state.get('analysis_data', {})
            analyzed_content = st.session_state.get('analyzed_content', '')
            
            if analysis_data or analyzed_content:
                # Use analysis data if available, otherwise use raw content
                if analysis_data:
                    # Format the analysis data for better context
                    context_parts = []
                    
                    if 'summary' in analysis_data:
                        context_parts.append(f"SUMMARY: {analysis_data['summary']}")
                    
                    if 'key_topics' in analysis_data:
                        topics = ', '.join(analysis_data['key_topics'])
                        context_parts.append(f"KEY TOPICS: {topics}")
                    
                    if 'insights' in analysis_data:
                        insights = '\n'.join([f"- {insight}" for insight in analysis_data['insights']])
                        context_parts.append(f"KEY INSIGHTS:\n{insights}")
                    
                    if 'recommendations' in analysis_data:
                        recs = '\n'.join([f"- {rec}" for rec in analysis_data['recommendations']])
                        context_parts.append(f"RECOMMENDATIONS:\n{recs}")
                    
                    context = '\n\n'.join(context_parts)
                else:
                    context = analyzed_content[:1500]
                
                # Enhanced prompt that's more helpful
                simple_prompt = f"""You are a helpful AI assistant that provides insights based on analyzed content.

CONTEXT FROM ANALYSIS:
{context}

USER QUESTION: {question}

Provide a helpful response based on the analyzed content. If asking for "main findings" or similar, summarize the key points, insights, and important information from the analysis. Be informative and useful.

RESPONSE:"""
                
                response = self.llm.invoke(simple_prompt)
                return response.content.strip()
            else:
                # Fallback for when no content is analyzed yet
                return "Please analyze some content first to enable meaningful chat. Go to the 'Multi-Source Input' tab to analyze websites, PDFs, YouTube videos, or text content. Once analyzed, I'll be able to provide insights and answer questions about your content."
        except Exception as e:
            return f"I encountered an error while processing your question. Please try rephrasing your question or analyze new content. Error details: {str(e)[:100]}"
    
    def set_fallback_content(self, documents):
        """Store content for fallback chat"""
        self.fallback_content = "\n\n".join([
            doc.page_content[:300] for doc in documents[:2]
        ])

# Report Generator
class ReportGenerator:
    def __init__(self):
        self.styles = getSampleStyleSheet()
    
    def generate_pdf_report(self, analysis_data, topics, source_info):
        buffer = BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=A4)
        story = []
        
        # Title
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=self.styles['Heading1'],
            fontSize=24,
            spaceAfter=30,
            textColor=colors.darkblue
        )
        story.append(Paragraph("SOURCE SENSE AI Report", title_style))
        story.append(Spacer(1, 20))
        
        # Metadata
        story.append(Paragraph(f"<b>Analysis Date:</b> {datetime.now().strftime('%Y-%m-%d %H:%M')}", self.styles['Normal']))
        story.append(Paragraph(f"<b>Focus Topics:</b> {topics}", self.styles['Normal']))
        story.append(Paragraph(f"<b>Sources:</b> {source_info}", self.styles['Normal']))
        story.append(Spacer(1, 20))
        
        # Summary
        if 'summary' in analysis_data:
            story.append(Paragraph("Executive Summary", self.styles['Heading2']))
            story.append(Paragraph(analysis_data['summary'], self.styles['Normal']))
            story.append(Spacer(1, 15))
        
        # Key Topics
        if 'key_topics' in analysis_data:
            story.append(Paragraph("Key Topics Identified", self.styles['Heading2']))
            for topic in analysis_data['key_topics']:
                story.append(Paragraph(f"• {topic}", self.styles['Normal']))
            story.append(Spacer(1, 15))
        
        # Insights
        if 'insights' in analysis_data:
            story.append(Paragraph("Key Insights", self.styles['Heading2']))
            for insight in analysis_data['insights']:
                story.append(Paragraph(f"• {insight}", self.styles['Normal']))
            story.append(Spacer(1, 15))
        
        doc.build(story)
        buffer.seek(0)
        return buffer

# Login Page Component
def show_login_page():
    st.set_page_config(
        page_title="Login - SOURCE SENSE AI",
        page_icon="🔐",
        layout="centered"
    )
    
    # Custom CSS for login page styling
    st.markdown("""
    <style>
    .login-container {
        max-width: 400px;
        margin: 0 auto;
        padding: 2rem;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 15px;
        box-shadow: 0 10px 25px rgba(0,0,0,0.2);
        color: white;
    }
    .login-title {
        text-align: center;
        font-size: 2.5rem;
        margin-bottom: 2rem;
        color: white;
    }
    .login-subtitle {
        text-align: center;
        margin-bottom: 2rem;
        opacity: 0.9;
    }
    .stButton > button {
        width: 100%;
        background: linear-gradient(45deg, #FE6B8B 30%, #FF8E53 90%);
        border: none;
        border-radius: 25px;
        color: white;
        font-weight: bold;
        padding: 0.75rem 1.5rem;
        font-size: 1.1rem;
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(0,0,0,0.3);
    }
    .stTextInput > div > div > input {
        border-radius: 10px;
        border: 2px solid rgba(255,255,255,0.3);
        background: rgba(255,255,255,0.1);
        color: white;
    }
    .stTextInput > div > div > input::placeholder {
        color: rgba(255,255,255,0.7);
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Center the login form
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.markdown('<div class="login-container">', unsafe_allow_html=True)
        
        # Login form header
        st.markdown('<h1 class="login-title">🧠 SOURCE SENSE AI</h1>', unsafe_allow_html=True)
        st.markdown('<p class="login-subtitle">Welcome to SOURCE SENSE AI Platform</p>', unsafe_allow_html=True)
        
        # Login form
        with st.form("login_form"):
            username = st.text_input(
                "Username",
                placeholder="Enter your username"
            )
            password = st.text_input(
                "Password",
                type="password",
                placeholder="Enter your password"
            )
            
            col_a, col_b, col_c = st.columns([1, 2, 1])
            with col_b:
                login_button = st.form_submit_button("🚀 Login")
            
            if login_button:
                if username.strip() and password.strip():
                    # Simple demo authentication - any non-empty credentials work
                    st.session_state.authenticated = True
                    st.session_state.username = username.strip()
                    st.success(f"Welcome, {username}! Redirecting to dashboard...")
                    st.rerun()
                else:
                    st.error("Please enter both username and password")
        
        
        # Features preview
        st.markdown("### ✨ Platform Features")
        st.markdown("""
        - 🌐 **Multi-Source Analysis**: Websites, PDFs, YouTube videos
        - 🧠 **AI-Powered Insights**: Advanced content analysis
        - 🕸️ **Knowledge Graphs**: Visual relationship mapping
        - 💬 **Smart Chat**: Context-aware AI assistant
        - 📊 **Professional Reports**: PDF and JSON exports
        """)
        
        st.markdown('</div>', unsafe_allow_html=True)

# Main Application
def main():
    st.set_page_config(
        page_title="SOURCE SENSE AI",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Initialize session state
    if 'authenticated' not in st.session_state:
        st.session_state.authenticated = False
    if 'username' not in st.session_state:
        st.session_state.username = ""
    if 'analysis_data' not in st.session_state:
        st.session_state.analysis_data = {}
    if 'documents' not in st.session_state:
        st.session_state.documents = []
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    if 'analyzed_content' not in st.session_state:
        st.session_state.analyzed_content = ""
    if 'content_analyzed' not in st.session_state:
        st.session_state.content_analyzed = False
    
    # Check authentication status
    if not st.session_state.authenticated:
        show_login_page()
        return
    
    # Initialize models
    llm, embeddings, sentence_model = initialize_models()
    
    if not llm:
        st.error("Failed to initialize AI models. Please check your API keys.")
        return
    
    # Initialize components
    loader = MultiSourceLoader()
    analyzer = EnhancedAnalyzer(llm, embeddings)
    graph_generator = KnowledgeGraphGenerator(llm)
    chatbot = ConversationalBot(llm, embeddings)
    report_gen = ReportGenerator()
    
    # Sidebar with user info and logout
    st.sidebar.title("🧠 SOURCE SENSE AI")
    st.sidebar.markdown("Transform any content into actionable insights")
    
    # User info and logout section
    st.sidebar.markdown("---")
    st.sidebar.markdown(f"👤 **Welcome, {st.session_state.username}!**")
    
    if st.sidebar.button("🚪 Logout", type="secondary"):
        # Clear all session state
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.success("Logged out successfully!")
        st.rerun()
    
    # API Status indicator
    st.sidebar.markdown("---")
    st.sidebar.subheader("🔧 System Status")
    
    # Check model initialization
    if llm and embeddings:
        st.sidebar.success("✅ AI Models: Ready")
        if isinstance(embeddings, LocalEmbeddings):
            st.sidebar.info("🔄 Using Local Embeddings")
            
            # Check why we're using local embeddings
            if not GOOGLE_API_KEY or GOOGLE_API_KEY.strip() == "" or GOOGLE_API_KEY == "your_google_api_key_here":
                st.sidebar.caption("💡 Add Google API key to .env for cloud embeddings")
                with st.sidebar.expander("🔧 Setup Google API"):
                    st.markdown("""
                    **Get your free API key:**
                    1. Visit [Google AI Studio](https://makersuite.google.com/app/apikey)
                    2. Create a new API key
                    3. Add to .env file:
                    ```
                    GOOGLE_API_KEY=your_key_here
                    ```
                    4. Restart the app
                    """)
            else:
                st.sidebar.caption("🔄 Google API issue detected, using offline mode")
        else:
            st.sidebar.success("🌐 Using Google Embeddings")
    else:
        st.sidebar.error("❌ AI Models: Failed")
    
    # Content analysis status
    st.sidebar.markdown("---")
    st.sidebar.subheader("📊 Analysis Status")
    if st.session_state.get('content_analyzed', False):
        st.sidebar.success("✅ Content Analyzed")
        content_length = len(st.session_state.get('analyzed_content', ''))
        st.sidebar.caption(f"📝 {content_length} characters ready for chat")
    else:
        st.sidebar.info("⏳ No content analyzed yet")
        st.sidebar.caption("Analyze content to enable chat")
    
    # Usage tips
    st.sidebar.markdown("---")
    st.sidebar.subheader("💡 Tips")
    st.sidebar.markdown("""
    - **Quota Issues?** App automatically switches to local embeddings
    - **Chat Not Working?** Try the simplified chat mode
    - **Large Files?** Break into smaller chunks
    - **Better Results?** Use specific topic keywords
    """)
    
    # Main content
    st.title("🌐 SOURCE SENSE AI")
    st.markdown("**Analyze websites, PDFs, YouTube videos, and text with advanced AI**")
    
    # Input section
    tab1, tab2, tab3, tab4 = st.tabs(["📥 Multi-Source Input", "🕸️ Knowledge Graph", "💬 AI Chat", "📊 Reports"])
    
    with tab1:
        st.header("Multi-Source Content Analysis")
        
        # Input methods
        input_method = st.selectbox(
            "Choose input method:",
            ["🌐 Website URLs", "🎥 YouTube Video", "📄 PDF Upload", "📝 Text Input"]
        )
        
        topics = st.text_input(
            "🎯 Focus Topics (comma-separated):",
            placeholder="artificial intelligence, machine learning, data science",
            help="⚡ PRIORITY ANALYSIS: Only content related to these topics will be analyzed. Leave empty for general analysis."
        )
        
        documents = []
        source_info = ""
        
        if input_method == "🌐 Website URLs":
            urls = st.text_area("Enter URLs (one per line):", placeholder="https://example.com")
            if st.button("🔍 Analyze Websites"):
                if urls:
                    url_list = [url.strip() for url in urls.split('\n') if url.strip()]
                    with st.spinner("Loading websites..."):
                        for url in url_list:
                            docs = loader.load_from_url(url)
                            documents.extend(docs)
                    source_info = f"{len(url_list)} websites"
        
        elif input_method == "🎥 YouTube Video":
            youtube_url = st.text_input("YouTube URL:", placeholder="https://youtube.com/watch?v=...")
            if st.button("🔍 Analyze Video"):
                if youtube_url:
                    with st.spinner("Loading YouTube transcript..."):
                        documents = loader.load_from_youtube(youtube_url)
                    source_info = "YouTube video"
        
        elif input_method == "📄 PDF Upload":
            pdf_file = st.file_uploader("Upload PDF", type=['pdf'])
            if st.button("🔍 Analyze PDF"):
                if pdf_file:
                    with st.spinner("Processing PDF..."):
                        documents = loader.load_from_pdf(pdf_file)
                    source_info = f"PDF: {pdf_file.name}"
        
        elif input_method == "📝 Text Input":
            text_input = st.text_area("Enter text to analyze:", height=200)
            if st.button("🔍 Analyze Text"):
                if text_input:
                    documents = loader.load_from_text(text_input)
                    source_info = "User text input"
        
        # Perform analysis
        if documents:
            st.session_state.documents = documents
            
            # Store analyzed content in session state (reduced for token limits)
            st.session_state.analyzed_content = "\n\n".join([
                doc.page_content[:500] for doc in documents[:3]
            ])
            st.session_state.content_analyzed = True
            
            with st.spinner("🧠 Performing AI analysis..."):
                # Enhanced analysis
                analysis_data = analyzer.analyze_content(documents, topics)
                st.session_state.analysis_data = analysis_data
                
                # Calculate accurate metrics
                sentiment_score = calculate_sentiment_score(documents, topics)
                relevance_score = calculate_topic_relevance_score(documents, topics)
                
                analysis_data['sentiment_score'] = sentiment_score
                analysis_data['topic_relevance_score'] = relevance_score
            
            # Display results
            if analysis_data:
                st.success("✅ Analysis completed!")
                
                # Metrics dashboard
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("📄 Documents", len(documents))
                
                with col2:
                    st.metric("😊 Sentiment", f"{sentiment_score:.2f}")
                
                with col3:
                    st.metric("🎯 Relevance", f"{relevance_score:.2f}")
                
                with col4:
                    st.metric("🔑 Key Topics", len(analysis_data.get('key_topics', [])))
                
                # Summary
                st.subheader("📋 Executive Summary")
                st.write(analysis_data.get('summary', 'No summary available'))
                
                # Key Topics
                st.subheader("🗂️ Key Topics")
                topics_list = analysis_data.get('key_topics', [])
                if topics_list:
                    cols = st.columns(3)
                    for i, topic in enumerate(topics_list):
                        with cols[i % 3]:
                            st.info(f"🔹 {topic}")
                
                # Insights
                st.subheader("💡 Key Insights")
                insights = analysis_data.get('insights', [])
                for insight in insights:
                    st.write(f"• {insight}")
                
                # Setup chatbot vectorstore
                vectorstore_success = chatbot.setup_vectorstore(documents)
                
                if not vectorstore_success:
                    st.info("💬 Chat feature will use simplified mode (no vectorstore)")
                else:
                    st.success("💬 Advanced chat with semantic search enabled!")
    
    with tab2:
        st.header("🕸️ Knowledge Graph Visualization")
        
        if st.session_state.get('content_analyzed', False) and st.session_state.documents:
            st.info("💡 **Tip:** Knowledge graphs work best with specific topics. Use the focus topics from your analysis.")
            
            # Show current topics if available
            if st.session_state.get('analysis_data', {}).get('key_topics'):
                current_topics = st.session_state.analysis_data['key_topics']
                st.caption(f"**Suggested topics from analysis:** {', '.join(current_topics[:5])}")
            
            col1, col2 = st.columns([3, 1])
            with col1:
                graph_topics = st.text_input(
                    "🎯 Focus topics for graph (optional):", 
                    value=topics if topics else "",
                    placeholder="artificial intelligence, machine learning, data science",
                    help="⚡ ENTITY FILTER: Only entities and relationships related to these topics will be extracted"
                )
            with col2:
                generate_button = st.button("🔄 Generate Graph", type="primary")
            
            if generate_button:
                with st.spinner("🧠 Extracting entities and relationships..."):
                    try:
                        entities, relationships = graph_generator.generate_graph(
                            st.session_state.documents, 
                            graph_topics or topics
                        )
                        
                        if entities and len(entities) >= 2:
                            st.success(f"✅ Found {len(entities)} entities and {len(relationships)} relationships!")
                            
                            # Create and display graph
                            G = graph_generator.create_network_graph(entities, relationships)
                            html_content = graph_generator.visualize_graph(G, graph_topics or topics)
                            
                            st.subheader("🕸️ Interactive Knowledge Graph")
                            st.caption("Click and drag nodes to explore relationships")
                            
                            # Full width, centered graph visualization
                            st.components.v1.html(html_content, height=650)
                            
                            # Graph statistics and details below the graph
                            st.markdown("---")
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("🔗 Entities", len(entities))
                            with col2:
                                st.metric("↔️ Relationships", len(relationships))
                            with col3:
                                st.metric("📊 Connections", len(G.edges()) if hasattr(G, 'edges') else 0)
                            
                            # Show entities and relationships below the graph
                            st.markdown("### 📋 Entities & Relationships Details")
                            col1, col2 = st.columns(2)
                            with col1:
                                st.subheader("🔗 Entities")
                                for entity in entities:
                                    st.write(f"• {entity}")
                            with col2:
                                st.subheader("↔️ Relationships")
                                for rel in relationships:
                                    st.write(f"• {rel['source']} **{rel['relation']}** {rel['target']}")
                        
                        elif entities and len(entities) == 1:
                            st.warning("⚠️ Only found 1 entity. Try with more content or different topics.")
                            st.info(f"Found entity: {entities[0]}")
                        else:
                            st.error("❌ Could not extract meaningful entities from the content.")
                            st.info("💡 **Tips to improve results:**")
                            st.write("- Use more specific focus topics")
                            st.write("- Analyze content with clearer concepts")
                            st.write("- Try different types of content (articles, papers, etc.)")
                            
                    except Exception as e:
                        st.error(f"Graph generation error: {e}")
                        st.info("The system will try to create a basic graph from the content structure.")
        else:
            st.warning("⚠️ **No content analyzed yet.**")
            st.info("👆 Go to the **'Multi-Source Input'** tab first to analyze some content, then come back here to generate a knowledge graph!")
    
    with tab3:
        st.header("💬 AI Chat Assistant")
        
        if st.session_state.get('content_analyzed', False) and st.session_state.get('analyzed_content', ''):
            st.success("🎯 **Chat is ready!** Ask questions about your analyzed content.")
            st.caption("The AI will only answer based on the content you've analyzed.")
            
            # Chat interface
            user_question = st.text_input(
                "Your question:", 
                placeholder="What are the main findings? Summarize the key points...",
                key="chat_input"
            )
            
            col1, col2 = st.columns([1, 4])
            with col1:
                send_button = st.button("💬 Send", type="primary")
            with col2:
                if st.button("🗑️ Clear Chat"):
                    st.session_state.chat_history = []
                    st.rerun()
            
            if send_button and user_question.strip():
                with st.spinner("🤔 Analyzing your question..."):
                    response = chatbot.chat(user_question.strip())
                    st.session_state.chat_history.append({
                        "user": user_question.strip(), 
                        "bot": response
                    })
                    st.rerun()
            
            # Display chat history (most recent first)
            if st.session_state.chat_history:
                st.subheader("💭 Conversation History")
                for i, chat in enumerate(reversed(st.session_state.chat_history)):
                    with st.container():
                        st.markdown(f"**🙋 You:** {chat['user']}")
                        st.markdown(f"**🤖 AI:** {chat['bot']}")
                        if i < len(st.session_state.chat_history) - 1:
                            st.divider()
            else:
                st.info("💡 **Tip:** Ask specific questions about the content you analyzed, like:\n- 'What are the main topics?'\n- 'Summarize the key findings'\n- 'What insights can you provide?'")
        else:
            st.warning("⚠️ **No content analyzed yet.**")
            st.info("👆 Go to the **'Multi-Source Input'** tab first to analyze some content, then come back here to chat about it!")
    
    with tab4:
        st.header("📊 Smart Reports")
        
        if st.session_state.analysis_data:
            st.subheader("Generate Professional Report")
            
            report_format = st.selectbox("Report Format:", ["📄 PDF Report", "📊 Data Export"])
            
            if report_format == "📄 PDF Report":
                if st.button("📥 Generate PDF Report"):
                    with st.spinner("Generating report..."):
                        pdf_buffer = report_gen.generate_pdf_report(
                            st.session_state.analysis_data,
                            topics,
                            source_info
                        )
                        
                        st.download_button(
                            label="📥 Download PDF Report",
                            data=pdf_buffer,
                            file_name=f"knowledge_discovery_report_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf",
                            mime="application/pdf"
                        )
            
            elif report_format == "📊 Data Export":
                if st.button("📥 Export Analysis Data"):
                    json_data = json.dumps(st.session_state.analysis_data, indent=2)
                    st.download_button(
                        label="📥 Download JSON Data",
                        data=json_data,
                        file_name=f"analysis_data_{datetime.now().strftime('%Y%m%d_%H%M')}.json",
                        mime="application/json"
                    )
        else:
            st.info("Please complete an analysis first to generate reports.")

# Helper functions (keeping the existing ones)
def calculate_sentiment_score(content_chunks, topics=""):
    # Your existing sentiment calculation function
    try:
        all_text = ""
        topic_keywords = [t.strip().lower() for t in topics.split(',') if t.strip()] if topics else []
        
        for chunk in content_chunks:
            text = chunk.page_content if hasattr(chunk, 'page_content') else str(chunk)
            if topic_keywords:
                sentences = text.split('.')
                relevant_sentences = []
                for sentence in sentences:
                    sentence_lower = sentence.lower()
                    if any(keyword in sentence_lower for keyword in topic_keywords):
                        relevant_sentences.append(sentence)
                if relevant_sentences:
                    all_text += ". ".join(relevant_sentences) + ". "
                else:
                    all_text += text[:200] + ". "
            else:
                all_text += text + ". "
        
        if not all_text.strip():
            return 0.5
        
        blob = TextBlob(all_text)
        polarity = blob.sentiment.polarity
        sentiment_score = (polarity + 1) / 2
        
        return round(sentiment_score, 3)
    except:
        return 0.5

def calculate_topic_relevance_score(content_chunks, topics):
    # Your existing relevance calculation function
    if not topics.strip() or not content_chunks:
        return 0.0
    
    topic_keywords = [t.strip().lower() for t in topics.split(',') if t.strip()]
    if not topic_keywords:
        return 0.0
    
    total_relevance_score = 0
    
    for chunk in content_chunks:
        content = chunk.page_content.lower() if hasattr(chunk, 'page_content') else str(chunk).lower()
        chunk_relevance = 0
        
        for keyword in topic_keywords:
            keyword_count = content.count(keyword)
            if keyword_count > 0:
                chunk_relevance += keyword_count * 10
        
        total_relevance_score += chunk_relevance
    
    max_possible_score = len(topic_keywords) * 50
    relevance_ratio = min(total_relevance_score / max_possible_score, 1.0)
    
    import math
    final_score = 1 / (1 + math.exp(-5 * (relevance_ratio - 0.5)))
    
    return round(final_score, 3)

if __name__ == "__main__":
    main()

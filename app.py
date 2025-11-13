# import os 
# import json
# from dotenv import load_dotenv
# from flask import Flask,request, jsonify
# from langchain_community.document_loaders import WebBaseLoader
# from langchain.text_splitter import RecursiveCharacterTextSplitter
# from langchain_google_genai import GoogleGenerativeAI
# from langchain_core.prompts import ChatPromptTemplate
# from langchain_groq import ChatGroq
# import re
# from typing import Dict, List



# load_dotenv()
# GOOGLE_API_KEY=os.getenv("GOOGLE_API_KEY")
# GROQ_API_KEY=os.getenv("GROQ_API_KEY")

# def string_to_json(text):
#     try:
#         match = re.search(r'\{.*\}', text, re.DOTALL)
#         if not match:
#             raise ValueError("No JSON object found in the string.")
        
#         json_str = match.group(0).strip()
#         return json.loads(json_str)
#     except (json.JSONDecodeError, ValueError) as e:
#         print(f"Error parsing JSON: {e}")
#         return None


# splitter = RecursiveCharacterTextSplitter(chunk_size=1024, chunk_overlap=200)
# embedding_model=GoogleGenerativeAI(model="models/embedding-001", api_key=GOOGLE_API_KEY)
# llm=ChatGroq(model="LLaMA3-8b-8192",temperature=0, api_key=GROQ_API_KEY)

# prompt=ChatPromptTemplate.from_messages([
# """
# You are a useful Website  analyzer

# You will be provided with 
# 1. Website content.
# 2. Topics to explore.

# You will perform the following tasks:
# 1. Analyze the content and provide a summary of the key points also with its sentiment score.
# 2. Provide a list of key topics discussed in the content with relevant to topics.
# 3. Create a roadmap for further exploration of the topics.
# 4. Provide a list of potential questions that could be asked based on the content.
# 5. Provide the response in JSON format with the following keys strictly no extra keys:
# - summary: Summary of the key points with sentiment score.
# - key_topics: List of key topics discussed in the content.
# - roadmap: Roadmap for further exploration of the topics.
# - questions: List of potential questions that could be asked based on the content.
# - sentiment_score: Sentiment score of the content.

# --- Input ---
# {content}
# {topics}
# --- Output ---
# {{"summary": "Provide a summary of the key points with sentiment score"}},
# {{"key_topics": "List of key topics discussed in the content"}},
# {{"roadmap": "Roadmap for further exploration of the topics"}},
# {{"questions": "List of potential questions that could be asked based on the content"}}
# {{"sentiment_score": "Sentiment score of the content"}}

# Follow this format strictly dont provide any extra headers and details
# """
# ])

# def analyze_website():
#     data= request.get_json()
#     urls = data.get("urls",[])
#     topics= data.get("topics", [])
#     topics = ", ".join(topics) if topics else ""
#     content=[]
#     for url in urls:
#         if not url.startswith("http"):
#             return jsonify({"status": "error", "message": "Invalid URL format"}), 400
#         loader = WebBaseLoader(url)
#         docs = loader.load()
#         content.extend(docs)
#     splits = splitter.split_documents(docs)
#     formatted_prompt = prompt.format_prompt(content=splits, topics=topics)
#     response = llm.invoke(formatted_prompt)
#     parsed_response = string_to_json(response.content)
#     return jsonify({
#         "status": "success", 
#         "message": "Website analysis completed successfully",
#         "data": {
#             "summary": parsed_response.get("summary", ""),
#             "sentiment_score": parsed_response.get("sentiment_score", ""),
#             "key_topics": parsed_response.get("key_topics", []),
#             "roadmap": parsed_response.get("roadmap", []),
#             "questions": parsed_response.get("questions", [])
#         }
#     }), 200


import os
import json
import re
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import WebBaseLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from textblob import TextBlob
import nltk
from collections import Counter

# Load API keys from .env
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Function to safely parse JSON from model response
def string_to_json(text):
    try:
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if not match:
            raise ValueError("No JSON object found in the string.")
        json_str = match.group(0).strip()
        return json.loads(json_str)
    except (json.JSONDecodeError, ValueError) as e:
        st.error(f"Error parsing JSON: {e}")
        return None

# Function to calculate accurate sentiment score
def calculate_sentiment_score(content_chunks, topics=""):
    """
    Calculate accurate sentiment score using TextBlob and topic-focused analysis.
    Returns a score between 0.0 (very negative) and 1.0 (very positive).
    """
    try:
        # Download required NLTK data if not present
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt', quiet=True)
        
        all_text = ""
        topic_keywords = [t.strip().lower() for t in topics.split(',') if t.strip()] if topics else []
        
        # Extract text from chunks
        for chunk in content_chunks:
            text = chunk.page_content if hasattr(chunk, 'page_content') else str(chunk)
            
            # If topics are specified, focus on sentences containing topic keywords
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
                    # If no topic-specific sentences, use all text but with lower weight
                    all_text += text[:200] + ". "
            else:
                all_text += text + ". "
        
        if not all_text.strip():
            return 0.5  # Neutral if no content
        
        # Calculate sentiment using TextBlob
        blob = TextBlob(all_text)
        polarity = blob.sentiment.polarity  # Range: -1 to 1
        
        # Convert to 0-1 scale
        sentiment_score = (polarity + 1) / 2
        
        # Add some context-aware adjustments
        positive_indicators = ['excellent', 'great', 'amazing', 'wonderful', 'fantastic', 
                             'outstanding', 'impressive', 'successful', 'beneficial', 'effective']
        negative_indicators = ['terrible', 'awful', 'horrible', 'disappointing', 'failed', 
                             'problematic', 'concerning', 'ineffective', 'poor', 'inadequate']
        
        text_lower = all_text.lower()
        positive_count = sum(1 for word in positive_indicators if word in text_lower)
        negative_count = sum(1 for word in negative_indicators if word in text_lower)
        
        # Slight adjustment based on indicator words
        if positive_count > negative_count:
            sentiment_score = min(1.0, sentiment_score + 0.1)
        elif negative_count > positive_count:
            sentiment_score = max(0.0, sentiment_score - 0.1)
        
        return round(sentiment_score, 3)
        
    except Exception as e:
        st.warning(f"Sentiment analysis error: {e}")
        return 0.5  # Return neutral on error

# Function to calculate accurate topic relevance score
def calculate_topic_relevance_score(content_chunks, topics):
    """
    Calculate accurate topic relevance score based on content analysis.
    Returns a score between 0.0 (no relevance) and 1.0 (highly relevant).
    """
    if not topics.strip() or not content_chunks:
        return 0.0
    
    topic_keywords = [t.strip().lower() for t in topics.split(',') if t.strip()]
    if not topic_keywords:
        return 0.0
    
    total_content_length = 0
    total_relevance_score = 0
    
    for chunk in content_chunks:
        content = chunk.page_content.lower() if hasattr(chunk, 'page_content') else str(chunk).lower()
        content_length = len(content.split())
        total_content_length += content_length
        
        chunk_relevance = 0
        
        # Calculate keyword density and positioning
        for keyword in topic_keywords:
            keyword_count = content.count(keyword)
            if keyword_count > 0:
                # Base score for keyword presence
                chunk_relevance += keyword_count * 10
                
                # Bonus for keyword density (keywords per 100 words)
                density = (keyword_count / max(content_length, 1)) * 100
                chunk_relevance += min(density * 2, 20)  # Cap density bonus
                
                # Bonus for early appearance (first 20% of content)
                early_content = content[:len(content)//5]
                if keyword in early_content:
                    chunk_relevance += 15
                
                # Bonus for title/header context (look for common patterns)
                title_patterns = ['title', 'heading', 'header', 'h1', 'h2', 'h3']
                for pattern in title_patterns:
                    if pattern in content and keyword in content:
                        # Check if keyword appears near title indicators
                        pattern_pos = content.find(pattern)
                        keyword_pos = content.find(keyword)
                        if abs(pattern_pos - keyword_pos) < 50:
                            chunk_relevance += 10
        
        # Bonus for multiple topic keywords in same chunk
        matching_keywords = sum(1 for keyword in topic_keywords if keyword in content)
        if matching_keywords > 1:
            chunk_relevance += matching_keywords * 8
        
        # Normalize by content length to avoid bias toward longer content
        if content_length > 0:
            chunk_relevance = chunk_relevance / max(content_length / 100, 1)
        
        total_relevance_score += chunk_relevance
    
    # Calculate final relevance score
    if total_content_length == 0:
        return 0.0
    
    # Normalize the score to 0-1 range
    max_possible_score = len(topic_keywords) * 50  # Theoretical maximum per keyword
    relevance_ratio = min(total_relevance_score / max_possible_score, 1.0)
    
    # Apply sigmoid-like transformation for better distribution
    import math
    final_score = 1 / (1 + math.exp(-5 * (relevance_ratio - 0.5)))
    
    return round(final_score, 3)

# Function to filter content chunks based on topic relevance
def filter_relevant_chunks(chunks, topics, max_chunks=8, min_relevance_threshold=0.5):
    """
    Filter and prioritize content chunks based on topic relevance.
    Returns only chunks that meet the relevance threshold, up to max_chunks.
    """
    if not topics.strip():
        return chunks[:max_chunks]
    
    topic_keywords = [t.strip().lower() for t in topics.split(',')]
    scored_chunks = []
    
    for chunk in chunks:
        content = chunk.page_content.lower()
        relevance_score = 0
        
        # Score based on keyword presence
        for keyword in topic_keywords:
            if keyword in content:
                # Higher score for exact matches
                relevance_score += content.count(keyword) * 2
                # Bonus for keyword in prominent positions
                if keyword in content[:200]:  # First 200 chars
                    relevance_score += 1
        
        # Bonus for chunks with multiple topic keywords
        matching_keywords = sum(1 for keyword in topic_keywords if keyword in content)
        if matching_keywords > 1:
            relevance_score += matching_keywords * 0.5
            
        scored_chunks.append((chunk, relevance_score))
    
    # Sort by relevance score (descending)
    scored_chunks.sort(key=lambda x: x[1], reverse=True)
    
    # Determine dynamic relevance threshold
    if scored_chunks:
        max_score = scored_chunks[0][1]  # Highest score
        # Set threshold as 10% of max score, but at least 1 if any matches exist
        dynamic_threshold = max(max_score * 0.1, 1) if max_score > 0 else 0
    else:
        dynamic_threshold = 0
    
    # Filter chunks that meet the relevance threshold
    relevant_chunks = []
    for chunk, score in scored_chunks:
        if score >= dynamic_threshold and score > 0:  # Must have actual keyword matches
            relevant_chunks.append(chunk)
        if len(relevant_chunks) >= max_chunks:
            break
    
    # If no relevant chunks found, return top 3 chunks anyway (fallback)
    if not relevant_chunks:
        fallback_count = min(3, len(scored_chunks))
        relevant_chunks = [chunk for chunk, score in scored_chunks[:fallback_count]]
    
    return relevant_chunks

# LangChain setup
splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
embedding_model = GoogleGenerativeAI(model="models/embedding-001", api_key=GOOGLE_API_KEY)
llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0, api_key=GROQ_API_KEY)

prompt = ChatPromptTemplate.from_messages([
"""
You are an expert Website Content Analyzer specializing in topic-focused exploration.

CRITICAL INSTRUCTIONS:
- The user has specified particular topics they want to explore deeply
- Your analysis must PRIORITIZE and FOCUS heavily on the user-specified topics
- Extract content that is MOST RELEVANT to the specified topics
- Ignore or minimize content that doesn't relate to the specified topics

You will be provided with:
1. Website content chunks
2. Specific topics the user wants to explore (THESE ARE YOUR PRIMARY FOCUS)

ANALYSIS TASKS (all must be topic-focused):
1. Create a summary that emphasizes content related to the specified topics
2. Extract key topics that are directly relevant to the user's specified topics
3. Build a detailed, step-by-step roadmap for exploring the specified topics deeper
4. Generate targeted questions that help explore the specified topics further
5. Provide sentiment analysis specifically for content related to the specified topics

TOPIC RELEVANCE PRIORITY:
- High Priority: Content directly discussing the specified topics
- Medium Priority: Content that supports or relates to the specified topics  
- Low Priority: General content not related to specified topics

OUTPUT FORMAT (JSON with these exact keys):
- summary: Focus on how the content relates to the specified topics
- key_topics: Only topics that are relevant to the user's specified topics
- roadmap: Detailed learning path specifically for the specified topics
- questions: Questions that dive deeper into the specified topics

--- Input ---
Website Content: {content}
User's Focus Topics: {topics}

--- Output Format ---
{{"summary": "Topic-focused summary emphasizing user's specified topics"}},
{{"key_topics": ["topic1", "topic2", "topic3"]}},
{{"roadmap": [
    {{"step": 1, "title": "Foundation", "description": "Basic concepts", "focus_areas": ["area1", "area2"]}},
    {{"step": 2, "title": "Intermediate", "description": "Deeper exploration", "focus_areas": ["area3", "area4"]}}
]}},
{{"questions": ["Targeted question 1?", "Targeted question 2?"]}}

REMEMBER: Everything must be filtered through the lens of the user's specified topics!
"""
])

port = os.environ.get("PORT")
st.set_page_config(page_title="NASA Web Analyzer", layout="wide")

# Streamlit UI
st.title("🌐 Website Analyzer")

st.markdown("### 🔗 Website URLs")
urls_input = st.text_area(
    "Enter website URLs (one per line):",
    placeholder="https://example.com\nhttps://another-site.com",
    help="Enter one URL per line. Make sure URLs start with http:// or https://"
)

st.markdown("### 🎯 Topics to Explore (Critical for Focused Analysis)")
topics_input = st.text_area(
    "Enter specific topics you want to explore deeply:",
    placeholder="machine learning, neural networks, deep learning algorithms",
    help="Be specific! The more focused your topics, the better the analysis. Separate multiple topics with commas."
)

if topics_input.strip():
    st.info(f"🎯 **Focus Topics:** {topics_input}")
else:
    st.warning("⚠️ **No topics specified** - Analysis will be general. Add specific topics for focused exploration!")

if st.button("Analyze Website"):
    urls = [url.strip() for url in urls_input.split("\n") if url.strip()]
    topics = ", ".join([t.strip() for t in topics_input.split(",") if t.strip()])

    if not urls:
        st.error("Please enter at least one valid URL.")
    else:
        try:
            content = []
            for url in urls:
                if not url.startswith("http"):
                    st.error(f"Invalid URL format: {url}")
                    st.stop()
                loader = WebBaseLoader(url)
                docs = loader.load()
                content.extend(docs)

            splits = splitter.split_documents(content)
            # Filter and prioritize chunks based on topic relevance
            relevant_splits = filter_relevant_chunks(splits, topics, max_chunks=8)
            
            # Calculate how many chunks actually contain topic keywords
            topic_keywords = [t.strip().lower() for t in topics.split(',') if t.strip()] if topics else []
            chunks_with_keywords = 0
            if topic_keywords:
                for chunk in splits:
                    content_lower = chunk.page_content.lower()
                    if any(keyword in content_lower for keyword in topic_keywords):
                        chunks_with_keywords += 1
            
            # Show detailed filtering information
            if topic_keywords:
                if chunks_with_keywords > 0:
                    st.info(f"📊 Analyzed **{len(relevant_splits)} most relevant** content chunks out of {len(splits)} total chunks ({chunks_with_keywords} chunks contained your topic keywords)")
                else:
                    st.warning(f"⚠️ No chunks found containing your topic keywords. Analyzed top {len(relevant_splits)} chunks out of {len(splits)} total chunks for general content.")
            else:
                st.info(f"📊 Analyzed {len(relevant_splits)} content chunks out of {len(splits)} total chunks (no specific topics provided)")
            
            formatted_prompt = prompt.format_prompt(content=relevant_splits, topics=topics)
            response = llm.invoke(formatted_prompt)

            parsed_response = string_to_json(response.content)
            if parsed_response:
                # Calculate accurate sentiment score using our dedicated function
                accurate_sentiment = calculate_sentiment_score(relevant_splits, topics)
                parsed_response['sentiment_score'] = accurate_sentiment
                
                # Calculate accurate topic relevance score using our dedicated function
                accurate_relevance = calculate_topic_relevance_score(relevant_splits, topics)
                parsed_response['topic_relevance_score'] = accurate_relevance
                
                # Store additional info for debugging (optional display)
                topic_keywords = [t.strip().lower() for t in topics.split(',') if t.strip()]
                total_keywords_found = 0
                for chunk in relevant_splits:
                    content = chunk.page_content.lower()
                    for keyword in topic_keywords:
                        total_keywords_found += content.count(keyword)
                parsed_response['debug_info'] = {
                    'total_keywords_found': total_keywords_found,
                    'topic_keywords': topic_keywords,
                    'chunks_analyzed': len(relevant_splits)
                }
                st.success("✅ Website analysis completed successfully")

                # Summary
                st.subheader("📄 Summary")
                st.markdown(f"**{parsed_response.get('summary', 'No summary available.')}**")

                # Sentiment Score and Topic Relevance
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("📊 Accurate Sentiment Analysis")
                    sentiment_score = float(parsed_response.get("sentiment_score", 0))
                    st.progress(sentiment_score)
                    st.write(f"**Score:** {sentiment_score:.3f}")
                    
                    # Add sentiment interpretation
                    if sentiment_score >= 0.7:
                        st.success("😊 Positive sentiment")
                    elif sentiment_score >= 0.6:
                        st.info("🙂 Slightly positive")
                    elif sentiment_score >= 0.4:
                        st.warning("😐 Neutral sentiment")
                    elif sentiment_score >= 0.3:
                        st.warning("🙁 Slightly negative")
                    else:
                        st.error("😞 Negative sentiment")
                    
                    st.caption("*Based on TextBlob analysis of topic-relevant content*")
                
                with col2:
                    st.subheader("🎯 Accurate Topic Relevance")
                    relevance_score = float(parsed_response.get("topic_relevance_score", 0))
                    st.progress(relevance_score)
                    st.write(f"**Relevance:** {relevance_score:.3f}")
                    
                    # Add detailed relevance interpretation
                    if relevance_score >= 0.9:
                        st.success("🎯 Excellent topic match!")
                    elif relevance_score >= 0.8:
                        st.success("✅ Highly relevant content")
                    elif relevance_score >= 0.7:
                        st.info("👍 Good topic relevance")
                    elif relevance_score >= 0.5:
                        st.warning("⚠️ Moderate relevance")
                    elif relevance_score >= 0.3:
                        st.warning("📉 Low relevance")
                    else:
                        st.error("❌ Very low relevance - refine topics")
                    
                    st.caption("*Based on keyword density, positioning & context analysis*")
                    
                    # Add expandable debug info
                    debug_info = parsed_response.get('debug_info', {})
                    if debug_info:
                        with st.expander("🔍 Relevance Calculation Details"):
                            st.write(f"**Keywords searched:** {', '.join(debug_info.get('topic_keywords', []))}")
                            st.write(f"**Total keyword matches:** {debug_info.get('total_keywords_found', 0)}")
                            st.write(f"**Content chunks analyzed:** {debug_info.get('chunks_analyzed', 0)}")
                            
                            # Show filtering statistics
                            if 'chunks_with_keywords' in locals():
                                st.write(f"**Chunks containing keywords:** {chunks_with_keywords} out of {len(splits)}")
                                st.write(f"**Chunks selected for analysis:** {len(relevant_splits)}")
                                if chunks_with_keywords != len(relevant_splits):
                                    st.caption("*Some chunks were filtered out based on relevance threshold*")
                            
                            st.write("**Scoring factors:**")
                            st.markdown("""
                            - ✅ Keyword frequency (base score)
                            - 📊 Keyword density per 100 words
                            - 🔝 Early appearance bonus (first 20% of content)
                            - 📰 Title/header context bonus
                            - 🎯 Multiple keywords in same chunk
                            - 📏 Content length normalization
                            - 🎚️ Dynamic relevance threshold (10% of max score)
                            """)

                # Key Topics
                st.subheader("🗂 Key Topics")
                key_topics = parsed_response.get("key_topics", [])
                if key_topics:
                    cols = st.columns(2)
                    for i, topic in enumerate(key_topics):
                        with cols[i % 2]:
                            st.markdown(f"✓ **{topic}**")
                else:
                    st.write("No key topics found.")

                # Topic-Focused Learning Roadmap
                st.subheader("🛣 Topic-Focused Learning Roadmap")
                roadmap = parsed_response.get("roadmap", [])
                if roadmap:
                    for step_data in roadmap:
                        if isinstance(step_data, dict):
                            step_num = step_data.get('step', 1)
                            title = step_data.get('title', 'Learning Step')
                            description = step_data.get('description', '')
                            focus_areas = step_data.get('focus_areas', [])
                            
                            with st.expander(f"📚 **Step {step_num}: {title}**", expanded=(step_num==1)):
                                if description:
                                    st.markdown(f"**📝 Description:** {description}")
                                
                                if focus_areas:
                                    st.markdown("**🎯 Focus Areas for Your Topics:**")
                                    cols = st.columns(2)
                                    for idx, area in enumerate(focus_areas):
                                        with cols[idx % 2]:
                                            st.markdown(f"• {area}")
                                
                                # Add progress tracking
                                st.markdown("---")
                                if st.checkbox(f"Mark Step {step_num} as completed", key=f"step_{step_num}"):
                                    st.success(f"✅ Step {step_num} completed!")
                        else:
                            # Fallback for plain text
                            st.markdown(f"• {step_data}")
                else:
                    st.write("No roadmap available - try providing more specific topics.")

                # Questions
                st.subheader("❓ Potential Questions to Explore")
                questions = parsed_response.get("questions", [])
                if questions:
                    for i, q in enumerate(questions, 1):
                        with st.container():
                            st.markdown(f"**Q{i}.** {q}")
                            st.divider()
                else:
                    st.write("No questions generated.")

        except Exception as e:
            st.error(f"An error occurred: {e}")

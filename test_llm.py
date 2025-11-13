#!/usr/bin/env python3
"""
Test script to verify LLM is working properly
"""

import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

# Load environment variables
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

def test_groq_llm():
    """Test if Groq LLM is working"""
    print("🧪 Testing Groq LLM...")
    
    if not GROQ_API_KEY:
        print("❌ GROQ_API_KEY not found in environment")
        return False
    
    try:
        # Initialize LLM
        llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0, api_key=GROQ_API_KEY)
        print("✅ LLM initialized successfully")
        
        # Test simple query
        response = llm.invoke("Return a JSON object with a single key 'test' and value 'success': ")
        print(f"✅ LLM response received: {response.content}")
        
        # Test JSON generation
        json_prompt = """Return ONLY valid JSON in this exact format:
{
    "summary": "This is a test summary",
    "key_topics": ["topic1", "topic2"],
    "insights": ["insight1", "insight2"]
}"""
        
        json_response = llm.invoke(json_prompt)
        print(f"✅ JSON test response: {json_response.content}")
        
        # Try to parse the JSON
        import json
        try:
            parsed = json.loads(json_response.content.strip())
            print(f"✅ JSON parsing successful: {list(parsed.keys())}")
            return True
        except Exception as e:
            print(f"❌ JSON parsing failed: {e}")
            print(f"Raw response: {json_response.content}")
            return False
            
    except Exception as e:
        print(f"❌ LLM test failed: {e}")
        return False

def test_content_analysis():
    """Test content analysis with sample data"""
    print("\n🧪 Testing Content Analysis...")
    
    try:
        llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0, api_key=GROQ_API_KEY)
        
        sample_content = """
        Artificial Intelligence is revolutionizing the technology industry. 
        Machine learning algorithms are being used in various applications 
        including natural language processing, computer vision, and robotics.
        """
        
        analysis_prompt = f"""You are an expert SOURCE SENSE AI System.

Analyze the content and provide comprehensive insights.

Content: {sample_content}
Focus Topics: artificial intelligence, machine learning

IMPORTANT: Return ONLY valid JSON in this exact format:
{{
    "summary": "Detailed summary focusing on specified topics",
    "key_topics": ["topic1", "topic2", "topic3"],
    "insights": ["insight1", "insight2", "insight3"],
    "roadmap": [
        {{"step": 1, "title": "Foundation", "description": "Basic concepts"}},
        {{"step": 2, "title": "Intermediate", "description": "Deeper exploration"}}
    ],
    "questions": ["question1?", "question2?"],
    "recommendations": ["recommendation1", "recommendation2"]
}}

Make everything topic-focused and research-grade quality. Return ONLY the JSON, no other text."""

        response = llm.invoke(analysis_prompt)
        print(f"📊 Analysis response length: {len(response.content)}")
        
        # Try to parse
        import json
        try:
            parsed = json.loads(response.content.strip())
            print(f"✅ Analysis JSON parsing successful!")
            print(f"   Summary: {parsed.get('summary', 'N/A')[:100]}...")
            print(f"   Key topics: {parsed.get('key_topics', [])}")
            print(f"   Insights count: {len(parsed.get('insights', []))}")
            return True
        except Exception as e:
            print(f"❌ Analysis JSON parsing failed: {e}")
            print(f"Raw response: {response.content[:500]}...")
            return False
            
    except Exception as e:
        print(f"❌ Content analysis test failed: {e}")
        return False

if __name__ == "__main__":
    print("🔧 Testing LLM Functionality")
    print("=" * 40)
    
    # Test basic LLM
    llm_works = test_groq_llm()
    
    # Test content analysis
    analysis_works = test_content_analysis()
    
    print("\n" + "=" * 40)
    print("📊 Test Results:")
    print(f"   LLM Basic: {'✅ PASS' if llm_works else '❌ FAIL'}")
    print(f"   Analysis: {'✅ PASS' if analysis_works else '❌ FAIL'}")
    
    if llm_works and analysis_works:
        print("\n🎉 All tests passed! LLM is working correctly.")
    else:
        print("\n⚠️ Some tests failed. Check the error messages above.")

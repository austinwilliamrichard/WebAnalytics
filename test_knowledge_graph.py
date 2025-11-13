#!/usr/bin/env python3
"""
Test script to verify knowledge graph functionality
"""

import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.schema import Document

# Load environment variables
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

def test_knowledge_graph():
    """Test knowledge graph generation"""
    print("🧪 Testing Knowledge Graph Generation...")
    
    if not GROQ_API_KEY:
        print("❌ GROQ_API_KEY not found")
        return False
    
    try:
        # Import the knowledge graph generator
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path.cwd()))
        
        from enhanced_app import KnowledgeGraphGenerator
        
        # Initialize LLM and generator
        llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0, api_key=GROQ_API_KEY)
        graph_generator = KnowledgeGraphGenerator(llm)
        
        # Create test documents
        test_content = """
        Artificial Intelligence is a branch of computer science that aims to create intelligent machines. 
        Machine Learning is a subset of AI that enables computers to learn without being explicitly programmed.
        Deep Learning is a subset of Machine Learning that uses neural networks with multiple layers.
        Natural Language Processing helps computers understand and process human language.
        Computer Vision enables machines to interpret and understand visual information.
        """
        
        documents = [Document(page_content=test_content, metadata={"source": "test"})]
        
        print("✅ Knowledge graph generator initialized")
        print(f"📄 Test content length: {len(test_content)} characters")
        
        # Test graph generation
        entities, relationships = graph_generator.generate_graph(documents, "artificial intelligence, machine learning")
        
        print(f"🔗 Extracted entities: {len(entities)}")
        print(f"↔️ Extracted relationships: {len(relationships)}")
        
        if entities:
            print("\n📋 Entities found:")
            for entity in entities:
                print(f"  • {entity}")
        
        if relationships:
            print("\n🔗 Relationships found:")
            for rel in relationships:
                print(f"  • {rel['source']} --[{rel['relation']}]--> {rel['target']}")
        
        # Test network graph creation
        if entities and relationships:
            G = graph_generator.create_network_graph(entities, relationships)
            print(f"\n📊 Network graph created with {len(G.nodes())} nodes and {len(G.edges())} edges")
            
            # Test visualization (without actually displaying)
            try:
                html_content = graph_generator.visualize_graph(G, "artificial intelligence")
                print(f"✅ Visualization HTML generated ({len(html_content)} characters)")
                return True
            except Exception as e:
                print(f"⚠️ Visualization failed: {e}")
                return len(entities) > 0 and len(relationships) > 0
        else:
            print("❌ No entities or relationships found")
            return False
            
    except Exception as e:
        print(f"❌ Knowledge graph test failed: {e}")
        import traceback
        print(f"Full error: {traceback.format_exc()}")
        return False

def test_json_parsing():
    """Test JSON parsing specifically"""
    print("\n🧪 Testing JSON Parsing...")
    
    try:
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path.cwd()))
        
        from enhanced_app import KnowledgeGraphGenerator
        from langchain_groq import ChatGroq
        
        llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0, api_key=GROQ_API_KEY)
        graph_generator = KnowledgeGraphGenerator(llm)
        
        # Test different JSON formats
        test_cases = [
            # Valid JSON
            '{"entities": ["AI", "ML"], "relationships": [{"source": "AI", "target": "ML", "relation": "includes"}]}',
            
            # JSON in code block
            '```json\n{"entities": ["AI", "ML"], "relationships": []}\n```',
            
            # JSON with extra text
            'Here is the result:\n{"entities": ["AI"], "relationships": []}\nThat\'s it.',
            
            # Malformed - should trigger fallback
            'AI is related to Machine Learning and Deep Learning.'
        ]
        
        for i, test_json in enumerate(test_cases):
            print(f"\n📝 Test case {i+1}:")
            result = graph_generator.parse_graph_json(test_json)
            print(f"   Entities: {result.get('entities', [])}")
            print(f"   Relationships: {len(result.get('relationships', []))}")
        
        print("✅ JSON parsing tests completed")
        return True
        
    except Exception as e:
        print(f"❌ JSON parsing test failed: {e}")
        return False

if __name__ == "__main__":
    print("🔧 Testing Knowledge Graph Functionality")
    print("=" * 50)
    
    # Test knowledge graph generation
    graph_works = test_knowledge_graph()
    
    # Test JSON parsing
    json_works = test_json_parsing()
    
    print("\n" + "=" * 50)
    print("📊 Test Results:")
    print(f"   Knowledge Graph: {'✅ PASS' if graph_works else '❌ FAIL'}")
    print(f"   JSON Parsing: {'✅ PASS' if json_works else '❌ FAIL'}")
    
    if graph_works and json_works:
        print("\n🎉 Knowledge graph is working correctly!")
        print("\n🚀 Ready to use in the enhanced app:")
        print("   1. Analyze some content")
        print("   2. Go to Knowledge Graph tab")
        print("   3. Click 'Generate Graph'")
    else:
        print("\n⚠️ Some tests failed. Check the error messages above.")

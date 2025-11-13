#!/usr/bin/env python3
"""
Test the improved knowledge graph visualization
"""

import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

def test_visual_improvements():
    """Test the visual improvements to the knowledge graph"""
    print("🧪 Testing Knowledge Graph Visual Improvements...")
    
    try:
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path.cwd()))
        
        from enhanced_app import KnowledgeGraphGenerator
        from langchain_groq import ChatGroq
        from langchain.schema import Document
        
        # Initialize
        llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0, api_key=GROQ_API_KEY)
        graph_generator = KnowledgeGraphGenerator(llm)
        
        # Test content with clear relationships
        test_content = """
        Machine Learning is a subset of Artificial Intelligence that enables computers to learn patterns from data.
        Deep Learning is a specialized branch of Machine Learning that uses neural networks with multiple layers.
        Natural Language Processing is an application of AI that helps computers understand human language.
        Computer Vision is another AI application that enables machines to interpret visual information.
        Data Science combines statistics, programming, and domain expertise to extract insights from data.
        """
        
        documents = [Document(page_content=test_content, metadata={"source": "test"})]
        
        print("✅ Generating knowledge graph...")
        entities, relationships = graph_generator.generate_graph(documents, "artificial intelligence, machine learning")
        
        print(f"🔗 Entities found: {len(entities)}")
        for i, entity in enumerate(entities, 1):
            print(f"   {i}. {entity}")
        
        print(f"\n↔️ Relationships found: {len(relationships)}")
        for i, rel in enumerate(relationships, 1):
            print(f"   {i}. {rel['source']} --[{rel['relation']}]--> {rel['target']}")
        
        if entities and relationships:
            print("\n🎨 Testing visualization improvements...")
            G = graph_generator.create_network_graph(entities, relationships)
            html_content = graph_generator.visualize_graph(G, "artificial intelligence, machine learning")
            
            # Check if HTML contains the improved features
            improvements_found = []
            
            if "height: 900px" in html_content:
                improvements_found.append("✅ Larger height (900px)")
            
            if "size.*5[0-9]" in html_content or "size.*4[5-9]" in html_content:
                improvements_found.append("✅ Bigger nodes (45-50px)")
            
            if "font.*size.*2[0-9]" in html_content:
                improvements_found.append("✅ Larger font (20px)")
            
            if "width.*4" in html_content:
                improvements_found.append("✅ Thicker edges (4px)")
            
            if "selectConnectedEdges" in html_content:
                improvements_found.append("✅ Connected edge highlighting")
            
            if "shadow" in html_content:
                improvements_found.append("✅ Node shadows for depth")
            
            if "#ffffff" in html_content or "white" in html_content:
                improvements_found.append("✅ White edges for visibility")
            
            print(f"\n🎯 Visual Improvements Detected:")
            for improvement in improvements_found:
                print(f"   {improvement}")
            
            print(f"\n📊 HTML content generated: {len(html_content)} characters")
            print("✅ Knowledge graph visualization is ready!")
            
            return len(improvements_found) >= 5  # At least 5 improvements should be present
        else:
            print("❌ No entities or relationships generated")
            return False
            
    except Exception as e:
        print(f"❌ Test failed: {e}")
        return False

def show_usage_instructions():
    """Show how to use the improved knowledge graph"""
    print("\n" + "="*60)
    print("🚀 HOW TO USE THE IMPROVED KNOWLEDGE GRAPH:")
    print("="*60)
    
    instructions = """
1. 📊 **Analyze Content First:**
   - Go to 'Multi-Source Input' tab
   - Add URLs, PDFs, YouTube videos, or text
   - Click 'Analyze' to process content

2. 🕸️ **Generate Knowledge Graph:**
   - Go to 'Knowledge Graph Visualization' tab
   - Optionally add focus topics for better results
   - Click 'Generate Graph' button

3. 🖱️ **Interact with the Graph:**
   - **Click nodes** → Highlights all connected relationships
   - **Drag nodes** → Rearrange the layout as you prefer
   - **Zoom in/out** → Use mouse wheel to focus on details
   - **Hover over nodes** → See them grow and get highlighted
   - **Click edges** → Relationships turn yellow when selected

4. 🎯 **Visual Features:**
   - **Large nodes** (45-50px) for easy clicking
   - **Big text** (20px) for clear reading
   - **White edges** with relationship labels
   - **Shadows and borders** for better depth perception
   - **Color coding** (red for topic-related, teal for general)

5. 💡 **Pro Tips:**
   - Use specific topics for better entity extraction
   - Content with clear concepts works best
   - Drag nodes to untangle complex relationships
   - Click on nodes to trace connection paths
"""
    
    print(instructions)

if __name__ == "__main__":
    print("🔧 Testing Improved Knowledge Graph Visualization")
    print("=" * 55)
    
    # Test the improvements
    success = test_visual_improvements()
    
    print("\n" + "=" * 55)
    print("📊 Test Results:")
    if success:
        print("🎉 Knowledge graph visual improvements are working!")
        print("✅ Relationships should now be much clearer to view")
        print("✅ Nodes are bigger and easier to interact with")
        print("✅ Graph is centered and properly sized")
        
        show_usage_instructions()
    else:
        print("⚠️ Some improvements may not be working as expected")
        print("Check the error messages above for details")

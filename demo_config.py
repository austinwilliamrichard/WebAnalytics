"""
Demo Configuration for SOURCE SENSE AI
Contains sample data and demo scenarios for presentation
"""

# Sample URLs for demonstration
DEMO_URLS = {
    "AI & Technology": [
        "https://openai.com/blog/chatgpt",
        "https://www.deepmind.com/blog",
        "https://ai.googleblog.com"
    ],
    "Climate & Environment": [
        "https://climate.nasa.gov/news/",
        "https://www.ipcc.ch/reports/",
        "https://www.unep.org/news-and-stories"
    ],
    "Space & Science": [
        "https://www.nasa.gov/news/",
        "https://www.spacex.com/updates/",
        "https://www.esa.int/Newsroom"
    ],
    "Healthcare & Medicine": [
        "https://www.who.int/news",
        "https://www.nature.com/nm/",
        "https://www.nejm.org/"
    ]
}

# Sample YouTube videos for demonstration
DEMO_YOUTUBE = {
    "AI Lectures": [
        "https://www.youtube.com/watch?v=aircAruvnKk",  # Neural Networks
        "https://www.youtube.com/watch?v=IHZwWFHWa-w",  # Machine Learning
    ],
    "Science Talks": [
        "https://www.youtube.com/watch?v=QcUey-DVYjk",  # TED Talks
        "https://www.youtube.com/watch?v=1La4QzGeaaQ",  # Science Explained
    ]
}

# Sample topics for focused analysis
DEMO_TOPICS = {
    "Technology": [
        "artificial intelligence, machine learning, neural networks",
        "blockchain, cryptocurrency, decentralized systems",
        "quantum computing, quantum algorithms, quantum supremacy",
        "robotics, automation, autonomous systems"
    ],
    "Science": [
        "climate change, global warming, carbon emissions",
        "space exploration, mars mission, lunar program",
        "genetic engineering, CRISPR, biotechnology",
        "renewable energy, solar power, wind energy"
    ],
    "Business": [
        "digital transformation, cloud computing, enterprise AI",
        "sustainable business, ESG, corporate responsibility",
        "fintech, digital banking, payment systems",
        "e-commerce, digital marketing, customer experience"
    ]
}

# Sample text content for demonstration
DEMO_TEXT_CONTENT = {
    "AI Research Paper Abstract": """
    Artificial Intelligence has revolutionized numerous fields through the development of 
    sophisticated machine learning algorithms and neural network architectures. This paper 
    presents a comprehensive analysis of deep learning methodologies, focusing on 
    transformer models and their applications in natural language processing. We examine 
    the evolution from traditional rule-based systems to modern AI frameworks, highlighting 
    key breakthroughs in computer vision, speech recognition, and automated reasoning. 
    Our findings demonstrate significant improvements in accuracy and efficiency across 
    multiple domains, with particular emphasis on the ethical implications and future 
    directions of AI development.
    """,
    
    "Climate Change Report": """
    Climate change represents one of the most pressing challenges of our time, with 
    far-reaching implications for global ecosystems, human societies, and economic systems. 
    Recent scientific evidence indicates accelerating trends in global temperature rise, 
    sea level elevation, and extreme weather events. This comprehensive assessment examines 
    the primary drivers of climate change, including greenhouse gas emissions, deforestation, 
    and industrial activities. We analyze mitigation strategies such as renewable energy 
    adoption, carbon capture technologies, and international policy frameworks. The report 
    emphasizes the urgent need for coordinated global action to limit temperature increases 
    and adapt to unavoidable climate impacts.
    """,
    
    "Space Technology Innovation": """
    The space industry is experiencing unprecedented growth driven by technological 
    innovations, private sector investment, and international collaboration. This analysis 
    explores breakthrough developments in rocket propulsion, satellite technology, and 
    space exploration missions. Key areas include reusable launch vehicles, advanced 
    materials science, and autonomous navigation systems. We examine the commercial 
    space economy, including satellite internet constellations, space tourism, and 
    asteroid mining prospects. The study highlights the transformative potential of 
    space technology for Earth-based applications, including telecommunications, 
    Earth observation, and scientific research.
    """
}

# Demo scenarios for presentation
DEMO_SCENARIOS = [
    {
        "title": "🤖 AI Research Analysis",
        "description": "Analyze cutting-edge AI research papers and blogs",
        "input_type": "urls",
        "content": DEMO_URLS["AI & Technology"],
        "topics": DEMO_TOPICS["Technology"][0],
        "expected_insights": [
            "Latest AI model architectures",
            "Breakthrough applications",
            "Ethical considerations",
            "Future research directions"
        ]
    },
    {
        "title": "🌍 Climate Science Deep Dive",
        "description": "Comprehensive analysis of climate change research",
        "input_type": "text",
        "content": DEMO_TEXT_CONTENT["Climate Change Report"],
        "topics": DEMO_TOPICS["Science"][0],
        "expected_insights": [
            "Key climate indicators",
            "Mitigation strategies",
            "Policy recommendations",
            "Scientific consensus"
        ]
    },
    {
        "title": "🚀 Space Technology Trends",
        "description": "Explore innovations in space technology and exploration",
        "input_type": "urls",
        "content": DEMO_URLS["Space & Science"],
        "topics": DEMO_TOPICS["Science"][1],
        "expected_insights": [
            "Mission objectives",
            "Technological breakthroughs",
            "Commercial opportunities",
            "International collaboration"
        ]
    }
]

# Presentation talking points
PRESENTATION_POINTS = {
    "technical_highlights": [
        "Multi-source content integration (Web, PDF, YouTube, Text)",
        "Advanced NLP pipeline with LangChain and Groq LLM",
        "Interactive knowledge graph visualization",
        "Conversational AI with context retention",
        "Professional report generation system"
    ],
    
    "innovation_aspects": [
        "Novel approach to unified content analysis",
        "Real-time knowledge graph generation",
        "Topic-focused sentiment and relevance scoring",
        "Explainable AI with transparent calculations",
        "Scalable architecture for enterprise deployment"
    ],
    
    "practical_applications": [
        "Academic research and literature review",
        "Business intelligence and market analysis",
        "Content creation and knowledge management",
        "Educational resource development",
        "Competitive analysis and trend monitoring"
    ],
    
    "future_enhancements": [
        "Chrome extension for one-click analysis",
        "User authentication and history tracking",
        "API integration for external applications",
        "Real-time collaborative features",
        "Advanced visualization dashboards"
    ]
}

# Performance benchmarks for demonstration
PERFORMANCE_METRICS = {
    "accuracy": {
        "sentiment_analysis": "85%+",
        "topic_relevance": "90%+",
        "entity_extraction": "88%+",
        "relationship_mapping": "82%+"
    },
    
    "processing_speed": {
        "website_analysis": "<30 seconds",
        "pdf_processing": "<45 seconds",
        "youtube_transcript": "<60 seconds",
        "knowledge_graph": "<20 seconds"
    },
    
    "scalability": {
        "max_document_size": "50MB",
        "concurrent_users": "100+",
        "api_response_time": "<2 seconds",
        "storage_efficiency": "95%+"
    }
}

def get_demo_scenario(scenario_name):
    """Get a specific demo scenario by name"""
    for scenario in DEMO_SCENARIOS:
        if scenario_name.lower() in scenario["title"].lower():
            return scenario
    return None

def get_sample_content(category):
    """Get sample content for a specific category"""
    return {
        "urls": DEMO_URLS.get(category, []),
        "topics": DEMO_TOPICS.get(category, []),
        "text": DEMO_TEXT_CONTENT
    }

# Export configuration for easy import
__all__ = [
    'DEMO_URLS',
    'DEMO_YOUTUBE', 
    'DEMO_TOPICS',
    'DEMO_TEXT_CONTENT',
    'DEMO_SCENARIOS',
    'PRESENTATION_POINTS',
    'PERFORMANCE_METRICS',
    'get_demo_scenario',
    'get_sample_content'
]

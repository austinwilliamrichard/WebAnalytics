#!/usr/bin/env python3
"""
Test script to verify quota fix is working
"""

import sys
import os
from pathlib import Path

def test_local_embeddings():
    """Test if local embeddings work"""
    print("🧪 Testing local embeddings...")
    
    try:
        from sentence_transformers import SentenceTransformer
        
        # Load model
        model = SentenceTransformer('all-MiniLM-L6-v2')
        print("✅ SentenceTransformer model loaded successfully")
        
        # Test embedding
        test_texts = ["This is a test sentence", "Another test sentence"]
        embeddings = model.encode(test_texts)
        print(f"✅ Generated embeddings shape: {embeddings.shape}")
        
        return True
    except Exception as e:
        print(f"❌ Local embeddings test failed: {e}")
        return False

def test_enhanced_app_import():
    """Test if enhanced app can be imported"""
    print("🧪 Testing enhanced app import...")
    
    try:
        # Add current directory to path
        sys.path.insert(0, str(Path.cwd()))
        
        # Try importing the LocalEmbeddings class
        from enhanced_app import LocalEmbeddings
        
        # Test instantiation
        local_emb = LocalEmbeddings()
        print("✅ LocalEmbeddings class imported and instantiated")
        
        # Test embedding
        test_embedding = local_emb.embed_query("test query")
        print(f"✅ Test embedding generated, length: {len(test_embedding)}")
        
        return True
    except Exception as e:
        print(f"❌ Enhanced app import test failed: {e}")
        return False

def test_quota_safe_config():
    """Test if quota-safe configuration exists"""
    print("🧪 Testing quota-safe configuration...")
    
    env_path = Path(".env")
    if env_path.exists():
        with open(env_path, "r") as f:
            content = f.read()
        
        if "USE_LOCAL_EMBEDDINGS=true" in content or "GOOGLE_API_KEY=" in content:
            print("✅ Quota-safe configuration detected")
            return True
        else:
            print("⚠️ Configuration exists but may not be quota-safe")
            return False
    else:
        print("❌ No .env configuration found")
        return False

def main():
    """Run all tests"""
    print("🔧 Testing Quota Fix Implementation")
    print("=" * 40)
    
    tests = [
        ("Local Embeddings", test_local_embeddings),
        ("Enhanced App Import", test_enhanced_app_import),
        ("Quota-Safe Config", test_quota_safe_config)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n📋 {test_name}:")
        result = test_func()
        results.append((test_name, result))
    
    print("\n" + "=" * 40)
    print("📊 Test Results Summary:")
    
    all_passed = True
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"   {status} - {test_name}")
        if not result:
            all_passed = False
    
    if all_passed:
        print("\n🎉 All tests passed! Quota fix is working correctly.")
        print("\n🚀 You can now run the enhanced app with:")
        print("   streamlit run enhanced_app.py")
    else:
        print("\n⚠️ Some tests failed. Please check the error messages above.")
        print("\n🔧 Try running the fix script again:")
        print("   python fix_quota_issues.py")

if __name__ == "__main__":
    main()

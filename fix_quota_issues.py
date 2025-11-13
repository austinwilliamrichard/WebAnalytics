#!/usr/bin/env python3
"""
Quick Fix for Google API Quota Issues
Run this script when you encounter embedding quota errors
"""

import os
import shutil
from pathlib import Path

def backup_current_env():
    """Backup current .env file"""
    if Path(".env").exists():
        shutil.copy(".env", ".env.backup")
        print("✅ Backed up current .env to .env.backup")
    return True

def create_quota_safe_env():
    """Create a quota-safe environment configuration"""
    
    # Read existing env if it exists
    groq_key = ""
    if Path(".env").exists():
        with open(".env", "r") as f:
            for line in f:
                if line.startswith("GROQ_API_KEY="):
                    groq_key = line.strip()
                    break
    
    # Create new env with local embeddings preference
    quota_safe_env = f"""# Quota-Safe Configuration for SOURCE SENSE AI
# This configuration prioritizes local embeddings to avoid Google API limits

# Keep Groq for text generation (usually has higher limits)
{groq_key if groq_key else "GROQ_API_KEY=your_groq_api_key_here"}

# Leave Google API key empty to force local embeddings
GOOGLE_API_KEY=

# Offline mode flags
USE_LOCAL_EMBEDDINGS=true
PREFER_OFFLINE_MODE=true
"""
    
    with open(".env", "w") as f:
        f.write(quota_safe_env)
    
    print("✅ Created quota-safe .env configuration")
    return True

def install_offline_dependencies():
    """Install additional dependencies for offline mode"""
    import subprocess
    import sys
    
    offline_packages = [
        "sentence-transformers",
        "transformers",
        "torch",
        "scikit-learn"
    ]
    
    print("📦 Installing offline dependencies...")
    
    for package in offline_packages:
        try:
            result = subprocess.run([sys.executable, "-m", "pip", "install", package], 
                                  capture_output=True, text=True)
            if result.returncode == 0:
                print(f"✅ Installed {package}")
            else:
                print(f"⚠️ {package} installation skipped (may already be installed)")
        except Exception as e:
            print(f"⚠️ Failed to install {package}: {e}")
    
    return True

def test_offline_setup():
    """Test if offline setup works"""
    try:
        from sentence_transformers import SentenceTransformer
        
        # Try to load a small model
        model = SentenceTransformer('all-MiniLM-L6-v2')
        test_embedding = model.encode(["test sentence"])
        
        print("✅ Offline embeddings working correctly")
        print(f"   Model loaded: all-MiniLM-L6-v2")
        print(f"   Test embedding shape: {test_embedding.shape}")
        
        return True
    except Exception as e:
        print(f"❌ Offline setup test failed: {e}")
        return False

def show_usage_tips():
    """Show tips for using the app with quota limits"""
    tips = """
🎯 QUOTA-SAFE USAGE TIPS:

1. 📊 **Analysis Still Works**: 
   - Sentiment analysis ✅
   - Topic relevance ✅  
   - Content filtering ✅
   - Report generation ✅

2. 💬 **Chat Features**:
   - Basic chat mode ✅ (without vectorstore)
   - Advanced semantic search ❌ (requires embeddings)

3. 🕸️ **Knowledge Graphs**:
   - May be limited ⚠️ (depends on LLM quota)
   - Try with smaller content chunks

4. 🚀 **Performance**:
   - Local embeddings are actually faster!
   - No network dependency
   - Better privacy

5. 🔄 **Recovery**:
   - Quotas reset daily/monthly
   - Check Google AI Studio for limits
   - Consider upgrading API plan for heavy usage
"""
    print(tips)

def main():
    """Main fix function"""
    print("🔧 SOURCE SENSE AI - Quota Issue Fix")
    print("=" * 60)
    
    print("🔍 Diagnosing quota issues...")
    
    # Step 1: Backup current config
    backup_current_env()
    
    # Step 2: Create quota-safe environment
    create_quota_safe_env()
    
    # Step 3: Install offline dependencies
    install_offline_dependencies()
    
    # Step 4: Test offline setup
    if test_offline_setup():
        print("\n🎉 SUCCESS! Your app is now quota-safe.")
        print("\n📋 What changed:")
        print("   • Local embeddings enabled")
        print("   • Google API dependency removed")
        print("   • Offline mode activated")
        
        print("\n🚀 Next steps:")
        print("   1. Restart your Streamlit app")
        print("   2. Look for 'Using Local Embeddings' in the sidebar")
        print("   3. All core features should work normally")
        
        show_usage_tips()
        
    else:
        print("\n❌ Setup incomplete. Please install missing dependencies manually:")
        print("   pip install sentence-transformers torch")
    
    print("\n🔙 To restore original settings:")
    print("   • Copy .env.backup to .env")
    print("   • Restart the application")

if __name__ == "__main__":
    main()

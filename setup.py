#!/usr/bin/env python3
"""
Setup script for SOURCE SENSE AI
Final Year Project by Siranjeevi
"""

import subprocess
import sys
import os
from pathlib import Path

def install_requirements():
    """Install required packages"""
    print("🔧 Installing required packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "dependencies.txt"])
        print("✅ All packages installed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error installing packages: {e}")
        return False

def setup_env_file():
    """Create .env file template"""
    env_path = Path(".env")
    if not env_path.exists():
        print("📝 Creating .env file template...")
        env_content = """# SOURCE SENSE AI - API Keys
# Get your API keys from:
# Google AI Studio: https://makersuite.google.com/app/apikey
# Groq: https://console.groq.com/keys

GOOGLE_API_KEY=your_google_api_key_here
GROQ_API_KEY=your_groq_api_key_here
"""
        with open(env_path, "w") as f:
            f.write(env_content)
        print("✅ .env file created! Please add your API keys.")
    else:
        print("✅ .env file already exists.")

def download_nltk_data():
    """Download required NLTK data"""
    print("📚 Downloading NLTK data...")
    try:
        import nltk
        nltk.download('punkt', quiet=True)
        nltk.download('vader_lexicon', quiet=True)
        print("✅ NLTK data downloaded successfully!")
    except Exception as e:
        print(f"⚠️ NLTK download warning: {e}")

def create_directories():
    """Create necessary directories"""
    directories = ["reports", "temp", "graphs"]
    for dir_name in directories:
        Path(dir_name).mkdir(exist_ok=True)
    print("✅ Project directories created!")

def main():
    """Main setup function"""
    print("🚀 Setting up SOURCE SENSE AI...")
    print("=" * 50)
    
    # Install requirements
    if not install_requirements():
        print("❌ Setup failed at package installation.")
        return False
    
    # Setup environment file
    setup_env_file()
    
    # Download NLTK data
    download_nltk_data()
    
    # Create directories
    create_directories()
    
    print("\n" + "=" * 50)
    print("🎉 Setup completed successfully!")
    print("\n📋 Next steps:")
    print("1. Add your API keys to the .env file")
    print("2. Run: streamlit run enhanced_app.py")
    print("3. Open your browser and start analyzing!")
    print("\n🔗 Get API keys from:")
    print("   • Google AI Studio: https://makersuite.google.com/app/apikey")
    print("   • Groq Console: https://console.groq.com/keys")
    
    return True

if __name__ == "__main__":
    main()

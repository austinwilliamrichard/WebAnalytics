#!/usr/bin/env python3
"""
Install and verify YouTube dependencies for the enhanced_app.py
"""
import subprocess
import sys
import os

def install_package(package):
    """Install a package using pip"""
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", package])
        print(f"✅ Successfully installed {package}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install {package}: {e}")
        return False

def test_import(module_name, package_name):
    """Test if a module can be imported"""
    try:
        __import__(module_name)
        print(f"✅ {package_name} import successful")
        return True
    except ImportError as e:
        print(f"❌ {package_name} import failed: {e}")
        return False

def main():
    print("🔧 Installing YouTube dependencies...")
    
    # Install packages
    packages = [
        "youtube-transcript-api==0.6.2",
        "pytube==15.0.0",
        "beautifulsoup4",
        "requests"
    ]
    
    success = True
    for package in packages:
        if not install_package(package):
            success = False
    
    print("\n🧪 Testing imports...")
    
    # Test imports
    imports = [
        ("youtube_transcript_api", "youtube-transcript-api"),
        ("pytube", "pytube"),
        ("bs4", "beautifulsoup4"),
        ("requests", "requests")
    ]
    
    for module, package in imports:
        if not test_import(module, package):
            success = False
    
    if success:
        print("\n✅ All dependencies installed and working!")
    else:
        print("\n❌ Some dependencies failed. Please check the errors above.")
    
    return success

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Debug script to diagnose YouTube import issues
"""
import sys
import os
import subprocess

def check_environment():
    print("=== PYTHON ENVIRONMENT DIAGNOSIS ===")
    print(f"Python executable: {sys.executable}")
    print(f"Python version: {sys.version}")
    print(f"Python path: {sys.path}")
    print()

def check_pip_packages():
    print("=== PIP PACKAGES CHECK ===")
    try:
        result = subprocess.run([sys.executable, "-m", "pip", "list"], 
                              capture_output=True, text=True, timeout=30)
        if "youtube-transcript-api" in result.stdout:
            print("✅ youtube-transcript-api is installed")
            # Get version
            for line in result.stdout.split('\n'):
                if 'youtube-transcript-api' in line:
                    print(f"   Version: {line}")
        else:
            print("❌ youtube-transcript-api NOT found in pip list")
        
        if "pytube" in result.stdout:
            print("✅ pytube is installed")
            for line in result.stdout.split('\n'):
                if 'pytube' in line and not 'youtube-transcript-api' in line:
                    print(f"   Version: {line}")
        else:
            print("❌ pytube NOT found in pip list")
            
    except Exception as e:
        print(f"❌ Error checking pip packages: {e}")
    print()

def test_direct_import():
    print("=== DIRECT IMPORT TEST ===")
    
    # Test youtube_transcript_api
    try:
        import youtube_transcript_api
        print("✅ youtube_transcript_api module imported successfully")
        print(f"   Module location: {youtube_transcript_api.__file__}")
        
        from youtube_transcript_api import YouTubeTranscriptApi
        print("✅ YouTubeTranscriptApi class imported successfully")
        
    except ImportError as e:
        print(f"❌ youtube_transcript_api import failed: {e}")
    except Exception as e:
        print(f"❌ Unexpected error importing youtube_transcript_api: {e}")
    
    # Test pytube
    try:
        import pytube
        print("✅ pytube module imported successfully")
        print(f"   Module location: {pytube.__file__}")
    except ImportError as e:
        print(f"❌ pytube import failed: {e}")
    except Exception as e:
        print(f"❌ Unexpected error importing pytube: {e}")
    
    print()

def test_langchain_youtube():
    print("=== LANGCHAIN YOUTUBE LOADER TEST ===")
    try:
        from langchain_community.document_loaders import YoutubeLoader
        print("✅ YoutubeLoader imported successfully")
        
        # Try to create a loader (this is where the error usually occurs)
        test_url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"  # Rick Roll for testing
        try:
            loader = YoutubeLoader.from_youtube_url(test_url, add_video_info=False)
            print("✅ YoutubeLoader instance created successfully")
        except Exception as e:
            print(f"❌ YoutubeLoader instance creation failed: {e}")
            
    except ImportError as e:
        print(f"❌ YoutubeLoader import failed: {e}")
    except Exception as e:
        print(f"❌ Unexpected error with YoutubeLoader: {e}")
    
    print()

def install_missing_packages():
    print("=== INSTALLING MISSING PACKAGES ===")
    packages_to_install = ["youtube-transcript-api", "pytube"]
    
    for package in packages_to_install:
        try:
            print(f"Installing {package}...")
            result = subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade", package], 
                                  capture_output=True, text=True, timeout=60)
            if result.returncode == 0:
                print(f"✅ {package} installed successfully")
            else:
                print(f"❌ {package} installation failed: {result.stderr}")
        except Exception as e:
            print(f"❌ Error installing {package}: {e}")
    print()

def main():
    check_environment()
    check_pip_packages()
    test_direct_import()
    test_langchain_youtube()
    
    # If imports failed, try installing
    try:
        import youtube_transcript_api
    except ImportError:
        print("youtube-transcript-api not available, attempting installation...")
        install_missing_packages()
        print("Re-testing after installation...")
        test_direct_import()

if __name__ == "__main__":
    main()

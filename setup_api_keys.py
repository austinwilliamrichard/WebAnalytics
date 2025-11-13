#!/usr/bin/env python3
"""
API Key Setup Helper for SOURCE SENSE AI
Helps users configure their API keys properly
"""

import os
from pathlib import Path
import webbrowser

def check_current_env():
    """Check current .env configuration"""
    env_path = Path(".env")
    
    if not env_path.exists():
        print("❌ No .env file found")
        return None, None
    
    google_key = ""
    groq_key = ""
    
    with open(env_path, "r") as f:
        for line in f:
            if line.startswith("GOOGLE_API_KEY="):
                google_key = line.split("=", 1)[1].strip()
            elif line.startswith("GROQ_API_KEY="):
                groq_key = line.split("=", 1)[1].strip()
    
    return google_key, groq_key

def create_env_file(google_key="", groq_key=""):
    """Create or update .env file"""
    env_content = f"""# SOURCE SENSE AI - API Keys
# Get your API keys from the links below

# Google AI Studio: https://makersuite.google.com/app/apikey
GOOGLE_API_KEY={google_key}

# Groq Console: https://console.groq.com/keys  
GROQ_API_KEY={groq_key}

# Optional: Force local embeddings (set to true if you want offline mode)
USE_LOCAL_EMBEDDINGS=false
"""
    
    with open(".env", "w") as f:
        f.write(env_content)
    
    print("✅ .env file created/updated successfully!")

def validate_api_key(key, service_name):
    """Basic validation of API key format"""
    if not key or key.strip() == "":
        return False, f"❌ {service_name} API key is empty"
    
    if key == "your_google_api_key_here" or key == "your_groq_api_key_here":
        return False, f"❌ {service_name} API key is still placeholder"
    
    if len(key) < 10:
        return False, f"❌ {service_name} API key seems too short"
    
    return True, f"✅ {service_name} API key format looks valid"

def interactive_setup():
    """Interactive API key setup"""
    print("🔧 Interactive API Key Setup")
    print("=" * 40)
    
    # Check current status
    google_key, groq_key = check_current_env()
    
    print("\n📋 Current Status:")
    if google_key:
        valid, msg = validate_api_key(google_key, "Google")
        print(f"   Google API: {msg}")
    else:
        print("   Google API: ❌ Not configured")
    
    if groq_key:
        valid, msg = validate_api_key(groq_key, "Groq")
        print(f"   Groq API: {msg}")
    else:
        print("   Groq API: ❌ Not configured")
    
    print("\n" + "=" * 40)
    
    # Setup Google API key
    print("\n🌐 Google AI Studio API Key Setup:")
    print("   This enables cloud embeddings (optional but recommended)")
    
    choice = input("\n   Open Google AI Studio in browser? (y/n): ").lower().strip()
    if choice == 'y':
        webbrowser.open("https://makersuite.google.com/app/apikey")
        print("   📱 Browser opened - create your API key there")
    
    new_google_key = input(f"\n   Enter Google API key (current: {'✅ Set' if google_key else '❌ Empty'}): ").strip()
    if not new_google_key and google_key:
        new_google_key = google_key  # Keep existing
    
    # Setup Groq API key
    print("\n🚀 Groq API Key Setup:")
    print("   This enables the AI text generation (required)")
    
    choice = input("\n   Open Groq Console in browser? (y/n): ").lower().strip()
    if choice == 'y':
        webbrowser.open("https://console.groq.com/keys")
        print("   📱 Browser opened - create your API key there")
    
    new_groq_key = input(f"\n   Enter Groq API key (current: {'✅ Set' if groq_key else '❌ Empty'}): ").strip()
    if not new_groq_key and groq_key:
        new_groq_key = groq_key  # Keep existing
    
    # Validate and save
    print("\n🔍 Validating API keys...")
    
    google_valid, google_msg = validate_api_key(new_google_key, "Google")
    groq_valid, groq_msg = validate_api_key(new_groq_key, "Groq")
    
    print(f"   {google_msg}")
    print(f"   {groq_msg}")
    
    if not groq_valid:
        print("\n⚠️ Warning: Groq API key is required for the app to work!")
        choice = input("   Continue anyway? (y/n): ").lower().strip()
        if choice != 'y':
            print("   Setup cancelled.")
            return False
    
    # Save configuration
    create_env_file(new_google_key, new_groq_key)
    
    print("\n🎉 Setup completed!")
    print("\n📋 Summary:")
    print(f"   • Google API: {'✅ Configured' if new_google_key else '❌ Not set (will use local embeddings)'}")
    print(f"   • Groq API: {'✅ Configured' if new_groq_key else '❌ Not set'}")
    
    return True

def quick_setup():
    """Quick setup with prompts"""
    print("⚡ Quick API Key Setup")
    print("=" * 30)
    
    print("\n🔗 Get your API keys from:")
    print("   • Google AI Studio: https://makersuite.google.com/app/apikey")
    print("   • Groq Console: https://console.groq.com/keys")
    
    google_key = input("\n🌐 Google API key (optional, press Enter to skip): ").strip()
    groq_key = input("🚀 Groq API key (required): ").strip()
    
    if not groq_key:
        print("❌ Groq API key is required! Setup cancelled.")
        return False
    
    create_env_file(google_key, groq_key)
    
    print("\n✅ Quick setup completed!")
    if not google_key:
        print("💡 App will use local embeddings (faster and more private)")
    
    return True

def test_configuration():
    """Test if the configuration works"""
    print("🧪 Testing API Configuration...")
    
    try:
        from dotenv import load_dotenv
        load_dotenv()
        
        google_key = os.getenv("GOOGLE_API_KEY")
        groq_key = os.getenv("GROQ_API_KEY")
        
        print(f"   Google API: {'✅ Loaded' if google_key else '❌ Not found'}")
        print(f"   Groq API: {'✅ Loaded' if groq_key else '❌ Not found'}")
        
        if groq_key:
            print("\n🚀 Ready to run: streamlit run enhanced_app.py")
            return True
        else:
            print("\n❌ Groq API key missing - app won't work properly")
            return False
            
    except ImportError:
        print("❌ python-dotenv not installed. Run: pip install python-dotenv")
        return False
    except Exception as e:
        print(f"❌ Configuration test failed: {e}")
        return False

def main():
    """Main setup function"""
    print("🔧 SOURCE SENSE AI - API Key Setup")
    print("=" * 55)
    
    print("\nChoose setup method:")
    print("1. 🎯 Interactive setup (recommended)")
    print("2. ⚡ Quick setup")
    print("3. 🧪 Test current configuration")
    print("4. ❌ Exit")
    
    choice = input("\nEnter choice (1-4): ").strip()
    
    if choice == "1":
        success = interactive_setup()
    elif choice == "2":
        success = quick_setup()
    elif choice == "3":
        success = test_configuration()
        return
    elif choice == "4":
        print("👋 Setup cancelled.")
        return
    else:
        print("❌ Invalid choice.")
        return
    
    if success:
        print("\n🎉 All done! You can now run:")
        print("   streamlit run enhanced_app.py")
        
        # Test configuration
        print("\n🧪 Testing configuration...")
        test_configuration()

if __name__ == "__main__":
    main()

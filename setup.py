#!/usr/bin/env python3
"""
Setup script for the Agentic AI system.
"""
import os
import sys
import subprocess
import shutil

def check_python_version():
    """Check if Python version is compatible."""
    if sys.version_info < (3, 8):
        print("❌ Python 3.8+ is required")
        print(f"Current version: {sys.version}")
        return False
    print(f"✅ Python version: {sys.version}")
    return True

def check_pip():
    """Check if pip is available."""
    try:
        subprocess.run([sys.executable, "-m", "pip", "--version"], 
                      check=True, capture_output=True)
        print("✅ pip is available")
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("❌ pip is not available")
        return False

def install_dependencies():
    """Install required dependencies."""
    print("\n📦 Installing dependencies...")
    
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], 
                      check=True)
        print("✅ Dependencies installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install dependencies: {e}")
        return False

def create_directories():
    """Create necessary directories."""
    print("\n📁 Creating directories...")
    
    directories = [
        "chroma_db",
        "faiss_db",
        "examples"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✅ Created directory: {directory}")

def check_environment_variables():
    """Check and guide user on environment variables."""
    print("\n🔑 Checking environment variables...")
    
    groq_key = os.getenv("GROQ_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")
    gemini_key = os.getenv("GEMINI_API_KEY")
    gemini_project = os.getenv("GEMINI_PROJECT_ID")
    
    # Check required keys
    if not groq_key:
        print("❌ GROQ_API_KEY is not set")
        print("   Get your API key from: https://console.groq.com/")
        print("   Set it with: export GROQ_API_KEY='your-api-key'")
        groq_ok = False
    else:
        print("✅ GROQ_API_KEY is set")
        groq_ok = True
    
    # Check embedding providers
    embedding_ok = False
    if openai_key:
        print("✅ OPENAI_API_KEY is set (OpenAI embeddings available)")
        embedding_ok = True
    
    if gemini_key and gemini_project:
        print("✅ GEMINI_API_KEY and GEMINI_PROJECT_ID are set (Gemini embeddings available)")
        embedding_ok = True
    elif gemini_key:
        print("⚠️ GEMINI_API_KEY is set but GEMINI_PROJECT_ID is missing")
        print("   Get your project ID from: https://console.cloud.google.com/")
        print("   Set it with: export GEMINI_PROJECT_ID='your-project-id'")
    elif gemini_project:
        print("⚠️ GEMINI_PROJECT_ID is set but GEMINI_API_KEY is missing")
        print("   Get your API key from: https://makersuite.google.com/app/apikey")
        print("   Set it with: export GEMINI_API_KEY='your-api-key'")
    
    if not embedding_ok:
        print("❌ No embedding provider is fully configured")
        print("   You need at least one of:")
        print("   - OPENAI_API_KEY for OpenAI embeddings")
        print("   - GEMINI_API_KEY + GEMINI_PROJECT_ID for Gemini embeddings")
    
    return groq_ok and embedding_ok

def run_tests():
    """Run system tests."""
    print("\n🧪 Running system tests...")
    
    try:
        result = subprocess.run([sys.executable, "test_system.py"], 
                              check=True, capture_output=True, text=True)
        print("✅ System tests passed")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ System tests failed: {e}")
        if e.stdout:
            print("STDOUT:", e.stdout)
        if e.stderr:
            print("STDERR:", e.stderr)
        return False

def print_next_steps():
    """Print next steps for the user."""
    print("\n🎉 Setup completed successfully!")
    print("\n📋 Next steps:")
    print("1. Set your API keys:")
    print("   export GROQ_API_KEY='your-groq-api-key'")
    print("   # Choose one embedding provider:")
    print("   export OPENAI_API_KEY='your-openai-api-key'")
    print("   # OR")
    print("   export GEMINI_API_KEY='your-gemini-api-key'")
    print("   export GEMINI_PROJECT_ID='your-gcp-project-id'")
    print("\n2. Start the application:")
    print("   python main.py")
    print("\n3. Run examples:")
    print("   python examples/example_usage.py")
    print("\n4. View help:")
    print("   python main.py")
    print("   Then type 'help' in the CLI")
    print("\n📚 For more information, see README.md")

def print_embedding_info():
    """Print information about embedding providers."""
    print("\n🔤 Embedding Provider Information:")
    print("=" * 40)
    print("The system supports two embedding providers:")
    print("\n1. OpenAI Embeddings:")
    print("   - Models: text-embedding-3-small, text-embedding-3-large")
    print("   - Cost: Pay-per-token")
    print("   - Setup: export OPENAI_API_KEY='your-key'")
    print("\n2. Gemini (Google Cloud) Embeddings:")
    print("   - Models: text-embedding-004")
    print("   - Cost: Pay-per-token (often cheaper than OpenAI)")
    print("   - Setup: export GEMINI_API_KEY='your-key'")
    print("            export GEMINI_PROJECT_ID='your-project-id'")
    print("\n💡 You can use both providers simultaneously for different databases!")

def main():
    """Main setup function."""
    print("🤖 AGENTIC AI SYSTEM - SETUP")
    print("=" * 50)
    
    # Check prerequisites
    if not check_python_version():
        sys.exit(1)
    
    if not check_pip():
        print("Please install pip and try again")
        sys.exit(1)
    
    # Install dependencies
    if not install_dependencies():
        print("Failed to install dependencies. Please check the error above.")
        sys.exit(1)
    
    # Create directories
    create_directories()
    
    # Show embedding provider information
    print_embedding_info()
    
    # Check environment variables
    env_ok = check_environment_variables()
    
    # Run tests if environment is set up
    if env_ok:
        if run_tests():
            print_next_steps()
        else:
            print("\n❌ Setup completed but tests failed.")
            print("Please check the errors above and try running tests manually:")
            print("python test_system.py")
    else:
        print("\n⚠️ Setup completed but environment variables are not set.")
        print("Please set your API keys and run tests manually:")
        print("python test_system.py")

if __name__ == "__main__":
    main()

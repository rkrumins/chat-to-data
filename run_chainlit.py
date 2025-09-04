#!/usr/bin/env python3
"""
Startup script for the Chainlit application.
Handles environment setup and launches the web interface.
"""
import os
import sys
import subprocess
import webbrowser
import time
from pathlib import Path

def check_dependencies():
    """Check if required dependencies are installed."""
    try:
        import chainlit
        print("✅ Chainlit is installed")
    except ImportError:
        print("❌ Chainlit is not installed. Installing...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "chainlit==1.0.0"])
        print("✅ Chainlit installed successfully")
    
    try:
        import langchain
        print("✅ Langchain is installed")
    except ImportError:
        print("❌ Langchain is not installed")
        return False
    
    return True

def check_environment():
    """Check if required environment variables are set."""
    required_vars = ["GROQ_API_KEY"]
    optional_vars = ["OPENAI_API_KEY", "GEMINI_API_KEY", "GEMINI_PROJECT_ID"]
    
    print("🔍 Checking environment variables...")
    
    # Check required variables
    missing_required = []
    for var in required_vars:
        if not os.getenv(var):
            missing_required.append(var)
    
    if missing_required:
        print(f"❌ Missing required environment variables: {', '.join(missing_required)}")
        print("   Please set these variables and try again.")
        return False
    
    # Check optional variables
    missing_optional = []
    for var in optional_vars:
        if not os.getenv(var):
            missing_optional.append(var)
    
    if missing_optional:
        print(f"⚠️  Missing optional environment variables: {', '.join(missing_optional)}")
        print("   At least one embedding provider is recommended.")
    
    print("✅ Environment check completed")
    return True

def create_chainlit_config():
    """Create Chainlit configuration directory if it doesn't exist."""
    config_dir = Path(".chainlit")
    if not config_dir.exists():
        config_dir.mkdir()
        print("📁 Created .chainlit configuration directory")

def start_chainlit():
    """Start the Chainlit application."""
    print("🚀 Starting Chainlit application...")
    
    # Create configuration directory
    create_chainlit_config()
    
    # Set Chainlit environment variables
    os.environ["CHAINLIT_HOST"] = "0.0.0.0"
    os.environ["CHAINLIT_PORT"] = "8000"
    os.environ["CHAINLIT_WORKERS"] = "1"
    
    # Start the application
    try:
        # Open browser after a short delay
        def open_browser():
            time.sleep(3)
            webbrowser.open("http://localhost:8000")
        
        # Start browser in background thread
        import threading
        browser_thread = threading.Thread(target=open_browser)
        browser_thread.daemon = True
        browser_thread.start()
        
        # Run Chainlit
        subprocess.run([
            sys.executable, "-m", "chainlit", "run", "chainlit_app.py",
            "--host", "0.0.0.0",
            "--port", "8000",
            "--workers", "1"
        ])
        
    except KeyboardInterrupt:
        print("\n👋 Shutting down Chainlit application...")
    except Exception as e:
        print(f"❌ Error starting Chainlit: {e}")
        return False
    
    return True

def main():
    """Main function to run the startup process."""
    print("🤖 AGENTIC AI SYSTEM - CHAINLIT INTEGRATION")
    print("=" * 60)
    
    # Check dependencies
    if not check_dependencies():
        print("❌ Dependency check failed. Please install required packages.")
        return 1
    
    # Check environment
    if not check_environment():
        print("❌ Environment check failed. Please set required variables.")
        return 1
    
    print("\n✅ All checks passed! Starting application...")
    print("\n🌐 The application will open in your browser at: http://localhost:8000")
    print("📱 You can also access it from other devices on your network")
    print("⏹️  Press Ctrl+C to stop the application")
    print("\n" + "=" * 60)
    
    # Start the application
    if start_chainlit():
        print("✅ Application started successfully")
        return 0
    else:
        print("❌ Failed to start application")
        return 1

if __name__ == "__main__":
    sys.exit(main())

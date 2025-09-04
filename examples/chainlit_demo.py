#!/usr/bin/env python3
"""
Demo script for the Chainlit integration.
Shows how to use the web-based chat interface.
"""
import os
import sys
import subprocess
import time

def print_demo_info():
    """Print information about the Chainlit demo."""
    print("🌐 CHAINLIT INTEGRATION DEMO")
    print("=" * 50)
    print()
    print("The Agentic AI System now includes a modern web-based chat interface!")
    print()
    print("🚀 **Features:**")
    print("  • Beautiful web UI with real-time chat")
    print("  • Interactive buttons and actions")
    print("  • File upload support")
    print("  • Memory management interface")
    print("  • System status dashboard")
    print("  • Responsive design for all devices")
    print()
    print("💡 **How to use:**")
    print("  1. Set your environment variables")
    print("  2. Run the startup script")
    print("  3. Open your browser to the provided URL")
    print("  4. Start chatting with the AI system!")
    print()

def check_environment():
    """Check if environment is properly configured."""
    print("🔍 **Environment Check:**")
    
    # Check required variables
    groq_key = os.getenv("GROQ_API_KEY")
    if groq_key:
        print("  ✅ GROQ_API_KEY: Set")
    else:
        print("  ❌ GROQ_API_KEY: Missing (required)")
        return False
    
    # Check optional variables
    openai_key = os.getenv("OPENAI_API_KEY")
    gemini_key = os.getenv("GEMINI_API_KEY")
    gemini_project = os.getenv("GEMINI_PROJECT_ID")
    
    if openai_key:
        print("  ✅ OPENAI_API_KEY: Set")
    else:
        print("  ⚠️  OPENAI_API_KEY: Missing (optional)")
    
    if gemini_key and gemini_project:
        print("  ✅ GEMINI_API_KEY: Set")
        print("  ✅ GEMINI_PROJECT_ID: Set")
    else:
        print("  ⚠️  GEMINI credentials: Missing (optional)")
    
    if not openai_key and not (gemini_key and gemini_project):
        print("  ⚠️  At least one embedding provider is recommended")
    
    print()
    return True

def show_startup_options():
    """Show different ways to start the Chainlit app."""
    print("🚀 **Startup Options:**")
    print()
    print("**Option 1: Automated Startup Script**")
    print("  python run_chainlit.py")
    print("  • Automatically checks dependencies")
    print("  • Opens browser automatically")
    print("  • Handles configuration")
    print()
    print("**Option 2: Direct Chainlit Command**")
    print("  chainlit run chainlit_app.py")
    print("  • Basic Chainlit startup")
    print("  • Manual browser navigation required")
    print()
    print("**Option 3: Enhanced Features**")
    print("  chainlit run chainlit_app_enhanced.py")
    print("  • Advanced UI features")
    print("  • File upload support")
    print("  • Interactive actions")
    print()

def show_usage_examples():
    """Show example usage patterns."""
    print("💬 **Usage Examples:**")
    print()
    print("**Basic Conversation:**")
    print("  • Type: 'Hello, how are you?'")
    print("  • Response: Direct LLM (fast)")
    print()
    print("**Database Queries:**")
    print("  • Type: 'Search for documents about AI'")
    print("  • Response: Tools + Vector DBs (comprehensive)")
    print()
    print("**File Uploads:**")
    print("  • Upload: TXT, PDF, DOCX, MD files")
    print("  • Ask questions about uploaded content")
    print()
    print("**Interactive Actions:**")
    print("  • Click buttons for system information")
    print("  • View memory status")
    print("  • Clear conversation history")
    print()

def show_troubleshooting():
    """Show common troubleshooting tips."""
    print("🔧 **Troubleshooting:**")
    print()
    print("**Common Issues:**")
    print("  • Port 8000 already in use:")
    print("    - Change port in run_chainlit.py")
    print("    - Or kill process using port 8000")
    print()
    print("  • Dependencies not found:")
    print("    - Run: pip install -r requirements.txt")
    print("    - Or: pip install chainlit==1.0.0")
    print()
    print("  • Environment variables not loaded:")
    print("    - Check .env file exists")
    print("    - Restart terminal after setting variables")
    print()
    print("  • Browser doesn't open automatically:")
    print("    - Navigate manually to http://localhost:8000")
    print("    - Check firewall settings")
    print()

def main():
    """Main demo function."""
    print_demo_info()
    
    # Check environment
    if not check_environment():
        print("❌ Environment not properly configured.")
        print("   Please set the required environment variables and try again.")
        return 1
    
    # Show startup options
    show_startup_options()
    
    # Show usage examples
    show_usage_examples()
    
    # Show troubleshooting
    show_troubleshooting()
    
    print("🎉 **Ready to start!**")
    print()
    print("Choose your preferred startup method and enjoy the web interface!")
    print()
    print("For more information, check the README.md file.")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())

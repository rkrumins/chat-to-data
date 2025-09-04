#!/usr/bin/env python3
"""
Test script for Chainlit integration.
Verifies that the web interface components work correctly.
"""
import os
import sys
import importlib.util

def test_chainlit_import():
    """Test if Chainlit can be imported."""
    print("🧪 Testing Chainlit Import")
    print("=" * 40)
    
    try:
        import chainlit
        print(f"✅ Chainlit imported successfully (version: {chainlit.__version__})")
        return True
    except ImportError as e:
        print(f"❌ Chainlit import failed: {e}")
        print("   Install with: pip install chainlit==1.0.0")
        return False

def test_chainlit_app_files():
    """Test if Chainlit app files exist and are valid."""
    print("\n🧪 Testing Chainlit App Files")
    print("=" * 40)
    
    app_files = [
        "chainlit_app.py",
        "chainlit_app_enhanced.py",
        "run_chainlit.py"
    ]
    
    all_exist = True
    for app_file in app_files:
        if os.path.exists(app_file):
            print(f"✅ {app_file}: Found")
            
            # Check if file is valid Python
            try:
                with open(app_file, 'r') as f:
                    content = f.read()
                compile(content, app_file, 'exec')
                print(f"   ✅ Valid Python syntax")
            except SyntaxError as e:
                print(f"   ❌ Python syntax error: {e}")
                all_exist = False
        else:
            print(f"❌ {app_file}: Not found")
            all_exist = False
    
    return all_exist

def test_chainlit_config():
    """Test if Chainlit configuration exists."""
    print("\n🧪 Testing Chainlit Configuration")
    print("=" * 40)
    
    config_dir = ".chainlit"
    config_file = os.path.join(config_dir, "config.toml")
    
    if os.path.exists(config_dir):
        print(f"✅ Configuration directory: {config_dir}")
    else:
        print(f"❌ Configuration directory: {config_dir} (will be created automatically)")
    
    if os.path.exists(config_file):
        print(f"✅ Configuration file: {config_file}")
        
        # Check if config is valid TOML
        try:
            import tomllib
            with open(config_file, 'r') as f:
                tomllib.loads(f.read())
            print("   ✅ Valid TOML syntax")
        except Exception as e:
            print(f"   ❌ TOML syntax error: {e}")
            return False
    else:
        print(f"⚠️  Configuration file: {config_file} (will be created automatically)")
    
    return True

def test_dependencies():
    """Test if all required dependencies are available."""
    print("\n🧪 Testing Dependencies")
    print("=" * 40)
    
    required_modules = [
        "langchain",
        "langchain_groq",
        "chromadb",
        "faiss",
        "pydantic"
    ]
    
    all_available = True
    for module in required_modules:
        try:
            importlib.import_module(module)
            print(f"✅ {module}: Available")
        except ImportError as e:
            print(f"❌ {module}: Not available - {e}")
            all_available = False
    
    return all_available

def test_environment_variables():
    """Test environment variable configuration."""
    print("\n🧪 Testing Environment Variables")
    print("=" * 40)
    
    required_vars = ["GROQ_API_KEY"]
    optional_vars = ["OPENAI_API_KEY", "GEMINI_API_KEY", "GEMINI_PROJECT_ID"]
    
    # Check required variables
    missing_required = []
    for var in required_vars:
        if os.getenv(var):
            print(f"✅ {var}: Set")
        else:
            print(f"❌ {var}: Missing (required)")
            missing_required.append(var)
    
    # Check optional variables
    missing_optional = []
    for var in optional_vars:
        if os.getenv(var):
            print(f"✅ {var}: Set")
        else:
            print(f"⚠️  {var}: Missing (optional)")
            missing_optional.append(var)
    
    if missing_required:
        print(f"\n❌ Missing required environment variables: {', '.join(missing_required)}")
        return False
    
    if not any(os.getenv(var) for var in ["OPENAI_API_KEY", "GEMINI_API_KEY"]):
        print(f"\n⚠️  No embedding provider configured")
        print("   At least one of OPENAI_API_KEY or GEMINI_API_KEY is recommended")
    
    return True

def test_startup_script():
    """Test the startup script functionality."""
    print("\n🧪 Testing Startup Script")
    print("=" * 40)
    
    startup_script = "run_chainlit.py"
    
    if not os.path.exists(startup_script):
        print(f"❌ Startup script not found: {startup_script}")
        return False
    
    # Check if script is executable
    if os.access(startup_script, os.X_OK):
        print(f"✅ {startup_script}: Executable")
    else:
        print(f"⚠️  {startup_script}: Not executable (will run with python)")
    
    # Check script content
    try:
        with open(startup_script, 'r') as f:
            content = f.read()
        
        # Check for key functions
        required_functions = [
            "check_dependencies",
            "check_environment",
            "start_chainlit",
            "main"
        ]
        
        for func in required_functions:
            if func in content:
                print(f"   ✅ Function {func}: Found")
            else:
                print(f"   ❌ Function {func}: Missing")
                return False
        
        print("   ✅ All required functions found")
        return True
        
    except Exception as e:
        print(f"   ❌ Error reading script: {e}")
        return False

def main():
    """Run all Chainlit integration tests."""
    print("🤖 AGENTIC AI SYSTEM - CHAINLIT INTEGRATION TESTS")
    print("=" * 70)
    
    tests = [
        test_chainlit_import,
        test_chainlit_app_files,
        test_chainlit_config,
        test_dependencies,
        test_environment_variables,
        test_startup_script
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
        print()
    
    print("=" * 70)
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All Chainlit integration tests passed!")
        print("\n💡 The web interface is ready to use:")
        print("   - Run: python run_chainlit.py")
        print("   - Open: http://localhost:8000")
        print("   - Enjoy the modern chat interface!")
    else:
        print("❌ Some tests failed. Please check the errors above.")
        print("\n🔧 To fix issues:")
        print("   - Install missing dependencies: pip install -r requirements.txt")
        print("   - Set required environment variables")
        print("   - Check file permissions")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
Setup Script - Cinema Claude Miller Project
Initializes the environment and runs basic checks
"""

import os
import sys
import subprocess
from pathlib import Path

def create_directories():
    """Create necessary directories"""
    dirs = [
        'data/raw',
        'data/processed',
        'notebooks',
        'src',
        'logs'
    ]
    
    for dir_path in dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        print(f"✅ Created directory: {dir_path}")

def check_python_version():
    """Check Python version"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print(f"❌ Python 3.8+ required. You have {version.major}.{version.minor}")
        return False
    
    print(f"✅ Python version: {version.major}.{version.minor}.{version.micro}")
    return True

def install_requirements():
    """Install Python packages"""
    print("\n📦 Installing requirements...")
    
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Requirements installed")
        return True
    except Exception as e:
        print(f"❌ Error installing requirements: {e}")
        return False

def check_imports():
    """Check if main packages are available"""
    packages = [
        'pandas',
        'numpy',
        'sklearn',
        'matplotlib',
        'seaborn',
        'plotly',
        'streamlit'
    ]
    
    print("\n🔍 Checking packages...")
    all_ok = True
    
    for package in packages:
        try:
            __import__(package)
            print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package} not found")
            all_ok = False
    
    return all_ok

def create_env_file():
    """Create .env file from .env.example if it doesn't exist"""
    if not Path('.env').exists() and Path('.env.example').exists():
        import shutil
        shutil.copy('.env.example', '.env')
        print("✅ Created .env file from .env.example")
    elif not Path('.env').exists():
        print("⚠️  .env file not found")

def run_tests():
    """Run basic tests"""
    print("\n🧪 Running basic tests...")
    
    try:
        import pandas as pd
        df = pd.DataFrame({'a': [1, 2, 3]})
        print(f"✅ Pandas works (created DataFrame with {len(df)} rows)")
    except Exception as e:
        print(f"❌ Pandas test failed: {e}")
        return False
    
    try:
        from sklearn.ensemble import RandomForestRegressor
        print("✅ Scikit-learn works (imported RandomForestRegressor)")
    except Exception as e:
        print(f"❌ Scikit-learn test failed: {e}")
        return False
    
    return True

def main():
    """Main setup function"""
    print("="*60)
    print("🎬 Cinema Claude Miller - Setup Script")
    print("="*60)
    
    # Create directories
    print("\n📂 Creating directories...")
    create_directories()
    
    # Check Python version
    print("\n🐍 Checking Python version...")
    if not check_python_version():
        sys.exit(1)
    
    # Install requirements
    print("\n📦 Installing requirements...")
    if not install_requirements():
        print("⚠️  Some requirements failed to install")
    
    # Check imports
    if not check_imports():
        print("⚠️  Some packages are missing")
    
    # Create .env file
    print("\n⚙️  Configuring environment...")
    create_env_file()
    
    # Run tests
    if not run_tests():
        print("❌ Some tests failed")
        sys.exit(1)
    
    print("\n" + "="*60)
    print("✅ Setup completed successfully!")
    print("="*60)
    print("\n🚀 Next steps:")
    print("   1. Run: jupyter notebook")
    print("   2. Open notebooks/01_exploration.ipynb")
    print("   3. Or run: streamlit run app.py")
    print("="*60)

if __name__ == '__main__':
    main()

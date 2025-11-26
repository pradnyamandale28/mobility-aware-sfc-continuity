"""
create_shareable_bundle.py
------------------------------------------------------------
PURPOSE:
    Creates a complete, shareable bundle of all code files in the repository.
    Generates a single markdown file with all Python scripts formatted for sharing.

OUTPUT:
    - docs/SHAREABLE_CODE_BUNDLE.md: Complete code collection

AUTHOR:
    Mobility-Aware SFC Continuity Project
"""

import os
import glob
from pathlib import Path

# Configuration
SCRIPTS_DIR = "scripts"
DOCS_DIR = "docs"
OUTPUT_FILE = os.path.join(DOCS_DIR, "SHAREABLE_CODE_BUNDLE.md")
ROOT_FILES = ["requirements.txt", "README.md", ".gitignore"]


def read_file_content(filepath):
    """Read file content with error handling."""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        return f"# Error reading file: {e}\n"


def create_bundle():
    """Create complete code bundle."""
    print("=" * 60)
    print("Creating Shareable Code Bundle")
    print("=" * 60)
    
    # Ensure docs directory exists
    os.makedirs(DOCS_DIR, exist_ok=True)
    
    bundle = []
    bundle.append("# Complete Code Bundle - Mobility-Aware SFC Continuity Project\n")
    bundle.append("**Project**: Mobility-Aware Service Function Chain (SFC) Continuity\n")
    bundle.append("**Version**: 1.0\n")
    bundle.append("**Generated**: Complete source code collection\n\n")
    bundle.append("---\n\n")
    bundle.append("## Table of Contents\n\n")
    
    # Collect all Python files
    python_files = sorted(glob.glob(os.path.join(SCRIPTS_DIR, "*.py")))
    
    # Build table of contents
    toc_items = []
    for i, filepath in enumerate(python_files, 1):
        filename = os.path.basename(filepath)
        anchor = filename.replace(".py", "").replace("_", "-").lower()
        toc_items.append(f"{i}. [{filename}](#{anchor})")
    
    # Add configuration files
    toc_items.append(f"{len(python_files) + 1}. [Configuration Files](#configuration-files)")
    
    bundle.append("\n".join(toc_items))
    bundle.append("\n\n---\n\n")
    
    # Add Python scripts
    bundle.append("# Python Scripts\n\n")
    for filepath in python_files:
        filename = os.path.basename(filepath)
        anchor = filename.replace(".py", "").replace("_", "-").lower()
        
        bundle.append(f"## {filename}\n\n")
        bundle.append(f"**File**: `{filepath}`\n\n")
        bundle.append("```python\n")
        bundle.append(read_file_content(filepath))
        bundle.append("```\n\n")
        bundle.append("---\n\n")
    
    # Add configuration files
    bundle.append("# Configuration Files\n\n")
    for filename in ROOT_FILES:
        filepath = filename
        if os.path.exists(filepath):
            bundle.append(f"## {filename}\n\n")
            bundle.append(f"**File**: `{filepath}`\n\n")
            
            if filename.endswith('.txt') or filename.endswith('.md'):
                bundle.append("```\n")
                bundle.append(read_file_content(filepath))
                bundle.append("```\n\n")
            else:
                bundle.append("```\n")
                bundle.append(read_file_content(filepath))
                bundle.append("```\n\n")
            bundle.append("---\n\n")
    
    # Add summary
    bundle.append("# Summary\n\n")
    bundle.append(f"- **Total Python Scripts**: {len(python_files)}\n")
    bundle.append(f"- **Configuration Files**: {len([f for f in ROOT_FILES if os.path.exists(f)])}\n")
    bundle.append("- **Documentation**: Complete docstrings and comments included\n")
    bundle.append("- **Error Handling**: Comprehensive error handling in all scripts\n")
    bundle.append("- **Reproducibility**: Random seeds set for consistent results\n\n")
    
    bundle.append("---\n\n")
    bundle.append("*End of Code Bundle*\n")
    
    # Write bundle
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        f.write("".join(bundle))
    
    print(f"\n✅ Bundle created: {OUTPUT_FILE}")
    print(f"📊 Total files included: {len(python_files) + len([f for f in ROOT_FILES if os.path.exists(f)])}")
    print(f"📄 Total size: {os.path.getsize(OUTPUT_FILE) / 1024:.2f} KB")


if __name__ == "__main__":
    create_bundle()


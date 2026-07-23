"""
Convert REPORT.md to PDF
Requires: pip install markdown2 pdfkit
Optional: wkhtmltopdf (for better PDF generation)
"""
import os

def generate_simple_html(md_file, html_file):
    """Convert markdown to simple HTML without external dependencies"""
    try:
        import markdown2
        
        with open(md_file, 'r', encoding='utf-8') as f:
            md_content = f.read()
        
        html_content = markdown2.markdown(md_content, extras=['tables', 'fenced-code-blocks'])
        
        # Add CSS styling
        styled_html = f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <style>
        body {{
            font-family: Arial, sans-serif;
            max-width: 800px;
            margin: 40px auto;
            padding: 20px;
            line-height: 1.6;
        }}
        h1 {{
            color: #2c3e50;
            border-bottom: 3px solid #3498db;
            padding-bottom: 10px;
        }}
        h2 {{
            color: #34495e;
            margin-top: 30px;
            border-bottom: 1px solid #bdc3c7;
            padding-bottom: 5px;
        }}
        h3 {{
            color: #555;
        }}
        code {{
            background: #f4f4f4;
            padding: 2px 6px;
            border-radius: 3px;
            font-family: 'Courier New', monospace;
        }}
        pre {{
            background: #f4f4f4;
            padding: 15px;
            border-radius: 5px;
            overflow-x: auto;
        }}
        table {{
            border-collapse: collapse;
            width: 100%;
            margin: 20px 0;
        }}
        th, td {{
            border: 1px solid #ddd;
            padding: 12px;
            text-align: left;
        }}
        th {{
            background-color: #3498db;
            color: white;
        }}
        strong {{
            color: #2c3e50;
        }}
    </style>
</head>
<body>
{html_content}
</body>
</html>
"""
        
        with open(html_file, 'w', encoding='utf-8') as f:
            f.write(styled_html)
        
        print(f"✓ Generated HTML: {html_file}")
        return True
        
    except ImportError:
        print("ERROR: markdown2 not installed")
        print("Install with: python -m pip install markdown2")
        return False

def convert_to_pdf(html_file, pdf_file):
    """Convert HTML to PDF using pdfkit"""
    try:
        import pdfkit
        pdfkit.from_file(html_file, pdf_file)
        print(f"✓ Generated PDF: {pdf_file}")
        return True
    except ImportError:
        print("\nWARNING: pdfkit not installed")
        print("Install with: python -m pip install pdfkit")
        print("You'll also need wkhtmltopdf: https://wkhtmltopdf.org/downloads.html")
        print(f"\nYou can manually convert {html_file} to PDF using:")
        print("  - Chrome/Edge: Open HTML file -> Print -> Save as PDF")
        print("  - Online converter: https://www.html2pdf.com/")
        return False
    except Exception as e:
        print(f"\nWARNING: PDF conversion failed: {e}")
        print(f"\nYou can manually convert {html_file} to PDF using:")
        print("  - Chrome/Edge: Open HTML file -> Print -> Save as PDF")
        return False

if __name__ == "__main__":
    md_file = "REPORT.md"
    html_file = "REPORT.html"
    pdf_file = "REPORT.pdf"
    
    if not os.path.exists(md_file):
        print(f"ERROR: {md_file} not found")
        exit(1)
    
    print("Converting REPORT.md to HTML and PDF...")
    print("-" * 50)
    
    # Generate HTML (always works if markdown2 is installed)
    if generate_simple_html(md_file, html_file):
        print(f"\n✓ HTML report created: {html_file}")
        print("  You can open this in any browser")
        
        # Try to generate PDF
        print("\nAttempting PDF conversion...")
        if convert_to_pdf(html_file, pdf_file):
            print(f"\n✓ PDF report created: {pdf_file}")
        else:
            print(f"\n⚠️  PDF not generated, but HTML is ready")
            print(f"   Open {html_file} in Chrome and use Print -> Save as PDF")
    else:
        print("\nFailed to generate report")
        print("Install markdown2: python -m pip install markdown2")

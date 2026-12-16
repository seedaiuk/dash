import re
from pathlib import Path

filepath = Path('C:/Projects/dash/scripts/dash.py')
with open(filepath, 'r', encoding='utf-8') as f:
    content = f.read()

# Fix all SVG tags that have viewBox but no width/height
def fix_svg(match):
    full_tag = match.group(0)
    attrs = match.group(1)
    size = match.group(2)
    tail = match.group(3)
    # Skip if width or height already present
    if 'width=' in attrs or 'height=' in attrs:
        return full_tag
    # Insert width and height right after viewBox
    new_tag = f'<svg {attrs}viewBox="0 0 {size} {size}" width="{size}" height="{size}"{tail}>'
    return new_tag

# Pattern matches <svg ... viewBox="0 0 N N" ...> without width=
pattern = r'<svg([^>]*?)viewBox="0 0 (\d+) (\d+)"([^>]*)>'

new_content = re.sub(pattern, fix_svg, content)

with open(filepath, 'w', encoding='utf-8') as f:
    f.write(new_content)

print("Done fixing SVG width/height attributes")

with open('dash.py', 'r', encoding='utf-8') as f:
    content = f.read()
content = content.replace('{{{', '{{')
with open('dash.py', 'w', encoding='utf-8') as f:
    f.write(content)
print('Done replacing {{{ with {{')
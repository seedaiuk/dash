with open('dash.py', 'r', encoding='utf-8') as f:
    content = f.read()

try:
    compile(content, 'dash.py', 'exec')
    print('Syntax OK')
except SyntaxError as e:
    print(f'Syntax error at line {e.lineno}: {e.msg}')
    print(f'Text: {e.text.strip() if e.text else "<empty>"}')
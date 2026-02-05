content = open('app.py', 'r', encoding='utf-8').read()
content = content.replace("width='100%'", "width='stretch'")
open('app.py', 'w', encoding='utf-8').write(content)
print('✅ Replaced all width="100%" with width="stretch"')

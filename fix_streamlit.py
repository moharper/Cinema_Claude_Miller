import sys

content = open('app.py', 'r', encoding='utf-8').read()
content = content.replace('use_container_width=True', "width='100%'")
open('app.py', 'w', encoding='utf-8').write(content)
print('✅ Replaced all use_container_width=True with width="100%"')

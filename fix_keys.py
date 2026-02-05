content = open('app.py', 'r', encoding='utf-8').read()
content = content.replace("['r2_score']", "['r2']")
open('app.py', 'w', encoding='utf-8').write(content)
print('✅ Replaced all ["r2_score"] with ["r2"]')

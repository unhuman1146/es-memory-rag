from pathlib import Path
root=Path('D:/moyuan-next-20261116/tools')
text=(root/'package_v24.py').read_text(encoding='utf-8').replace('2.4.0','2.4.1')
text=text.replace("OUTPUT / 'moyuan-2.3.0'", "OUTPUT / 'moyuan-2.4.0'")
text=text.replace('added_since_2_3_0','added_since_2_4_0').replace('omitted_since_2_3_0','omitted_since_2_4_0')
text=text.replace("    original = {", "    original = {\n        'moyuan-2.4.0-src.zip': '8e2831948d2da5deeac52e10e391bb145eaefd2c105d27fe575c1ef4ba9027b8',\n        'moyuan_memory-2.4.0-py3-none-any.whl': '66c821a7ca859f4dda891274b471cf6e0494f1a783504922284f81872b69a390',")
text=text.replace('GroupAssistBench and REALTALK raw corpus/questions/labels','GroupAssistBench, REALTALK, PerLTQA and LongMemEval raw corpus/questions/labels')
text=text.replace('without replacing 2.2.1','without replacing any previous release')
target=root/'package_v241.py'
assert not target.exists()
target.write_text(text,encoding='utf-8')
print(target)

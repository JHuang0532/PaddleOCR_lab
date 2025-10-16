from paddleocr import LayoutDetection

model = LayoutDetection(model_name="PP-DocLayout_plus-L",model_dir=r"C:\Users\curti\Documents\PP-DocLayout_plus-L")
output = model.predict(r"c:\Users\curti\Documents\DataSet\deliver\20250218__00001.jpg", batch_size=1, layout_nms=True)
for res in output:
    res.print()
    res.save_to_img(save_path="./output/")
    res.save_to_json(save_path="./output/res.json")


import ast
import sys

def analyze_imports(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        tree = ast.parse(f.read())
    
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name.split('.')[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imports.add(node.module.split('.')[0])
    
    return imports

imports = analyze_imports('layoutdetection.py')
print("直接 import 的模組:", imports)
import sys
import importlib

def trace_all_imports():
    # 記錄執行前已載入的模組
    initial_modules = set(sys.modules.keys())
    
    # 執行你的程式碼
    exec(open('layoutdetection.py').read())
    
    # 找出新載入的模組
    new_modules = set(sys.modules.keys()) - initial_modules
    
    return new_modules

print("執行時載入的所有模組:")
for module in sorted(trace_all_imports()):
    print(f"  {module}")
from paddleocr import TextImageUnwarping

model = TextImageUnwarping(model_name="UVDoc")
output = model.predict(r"c:\Users\curti\Documents\DataSet\ocr_llm_test\bct\transfer43.png", batch_size=1)
for res in output:
    res.print()
    res.save_to_img(save_path="./output/")
    res.save_to_json(save_path="./output/res.json")
#矯正變形圖片
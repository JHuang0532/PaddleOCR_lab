import requests
import json
import base64
from PIL import Image
import io

# 將圖片轉換為 base64 (這裡需要實際的圖片數據)
# 由於我無法直接訪問上傳的圖片，讓我們使用 HTTP 請求來測試 MCP 服務

def test_paddleocr_mcp():
    """測試 PaddleOCR MCP 服務"""
    
    # MCP 服務的 URL
    mcp_url = "http://127.0.0.1:8000/mcp"
    
    # 準備 MCP 請求
    payload = {
        "jsonrpc": "2.0",
        "method": "tools/call",
        "params": {
            "name": "ocr_image",
            "arguments": {
                "image_path": "temp_image.png",  # 假設圖片路徑
                "options": {
                    "lang": "en",
                    "output_format": "detailed"
                }
            }
        },
        "id": 1
    }
    
    try:
        response = requests.post(mcp_url, json=payload, timeout=30)
        print(f"HTTP 狀態碼: {response.status_code}")
        print(f"回應內容: {response.text}")
        
        if response.status_code == 200:
            result = response.json()
            print("MCP 服務回應:")
            print(json.dumps(result, indent=2, ensure_ascii=False))
        else:
            print(f"服務回應錯誤: {response.status_code}")
            
    except requests.exceptions.RequestException as e:
        print(f"連接 MCP 服務失敗: {e}")
    except Exception as e:
        print(f"處理回應時發生錯誤: {e}")

if __name__ == "__main__":
    test_paddleocr_mcp()
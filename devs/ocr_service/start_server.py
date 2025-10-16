#!/usr/bin/env python3
"""
啟動 FastAPI OCR 服務的腳本
"""

import uvicorn
import os
import sys

def main():
    """啟動 FastAPI 應用程式"""
    
    # 確保當前目錄在 Python 路徑中
    current_dir = os.path.dirname(os.path.abspath(__file__))
    if current_dir not in sys.path:
        sys.path.insert(0, current_dir)
    
    print("正在啟動 PaddleOCR FastAPI 服務...")
    print("服務將在 http://localhost:5600 上運行")
    print("API 文檔可在 http://localhost:5600/docs 查看")
    
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=5600,
        reload=True,
        log_level="info"
    )

if __name__ == "__main__":
    main()

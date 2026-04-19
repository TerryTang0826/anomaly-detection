from ultralytics import YOLO

def main():
    # 加载预训练模型
    model = YOLO("yolov8n.pt")  

    # 开始训练
    model.train(
        data="data/data.yaml",  
        epochs=100,        
        imgsz=640,        
        batch=16,          
        device="0",      
        patience=50,      
        save_period=10,  
        workers=4          
    )

if __name__ == "__main__":
    main()

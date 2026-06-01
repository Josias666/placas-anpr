from ultralytics import YOLO

class PlateDetector:
    def __init__(self, model_path='yolov8n.pt'):
        """
        Inicializa el modelo YOLO. 
        Nota Arquitectónica: Para producción, 'model_path' debe apuntar a un 
        modelo YOLOv8 entrenado específicamente con un dataset de placas vehiculares.
        Aquí usamos el modelo nano genérico como placeholder del MVP.
        """
        try:
            self.model = YOLO(model_path)
        except Exception as e:
            print(f"Error al cargar el modelo YOLO desde {model_path}: {e}")
            raise

    def detect(self, image):
        """Ejecuta la inferencia sobre la imagen."""
        try:
            # predict devuelve una lista de resultados
            results = self.model.predict(source=image, conf=0.6, verbose=False)
            return results
        except Exception as e:
            print(f"Error durante la detección con YOLO: {e}")
            return []
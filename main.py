import os
import sys
import cv2
import csv
from services.detector import PlateDetector
from services.preprocess import Preprocessor
from services.ocr import OCRService
from utils.helpers import ensure_directories, save_image

def main(image_name):
    # 1. Configuración de la estructura de directorios
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dirs = ['models', 'images', 'outputs']
    ensure_directories([os.path.join(base_dir, d) for d in dirs])

    image_path = os.path.join(base_dir, 'images', image_name)
    if not os.path.exists(image_path):
        print(f"[-] Error: No se encontró la imagen en {image_path}")
        print("[!] Por favor, coloca una imagen de prueba en la carpeta 'images/'.")
        return

    # 2. Inicialización de Servicios
    print("[*] Inicializando servicios (esto puede tardar unos segundos la primera vez)...")
    try:
        # Nota: Descargará yolov8n.pt automáticamente en el directorio actual si no existe
        model_path = os.path.join(base_dir, 'models', 'yolov8n.pt')
        detector = PlateDetector(model_path=model_path)
        preprocessor = Preprocessor()
        ocr = OCRService()
    except Exception as e:
        print(f"[-] Error crítico al inicializar los servicios: {e}")
        sys.exit(1)

    # 3. Lectura de la imagen
    img = cv2.imread(image_path)
    if img is None:
        print("[-] Error: El archivo no es una imagen válida o está corrupto.")
        return

    print("[*] Procesando imagen...")
    
    # 4. Detectar placa
    results = detector.detect(img)
    plate_found = False

    for result in results:
        boxes = result.boxes
        for box in boxes:
            # En un modelo real de placas, validaríamos que el id de clase corresponda a "placa".
            # Aquí asumiremos que las detecciones de nuestro modelo corresponden a nuestro objetivo.
            
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            
            # Recortar la región de interés (ROI)
            plate_crop = img[y1:y2, x1:x2]
            
            if plate_crop.size == 0:
                continue
                
            plate_found = True

            # 5. Preprocesamiento y OCR
            processed_crop = preprocessor.prepare_for_ocr(plate_crop)
            text, confidence = ocr.read_text(processed_crop)
            
            display_text = text if text else "DESC"

            # Mostrar en consola
            print(f"[+] Placa detectada: {display_text} | Confianza: {confidence:.2f}")

            # 6. Dibujar Bounding Box y Texto
            color = (0, 255, 0) # Verde
            thickness = 2
            cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
            
            # Fondo para el texto para mejor legibilidad
            (w, h), _ = cv2.getTextSize(display_text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
            cv2.rectangle(img, (x1, y1 - 30), (x1 + w, y1), color, -1)
            cv2.putText(img, display_text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)

            # 7. Guardar recortes y resultados
            base_name = os.path.splitext(image_name)[0]
            crop_path = os.path.join(base_dir, 'outputs', f"{base_name}_crop.jpg")
            result_path = os.path.join(base_dir, 'outputs', f"{base_name}_bbox.jpg")
            
            save_image(crop_path, plate_crop)
            save_image(result_path, img)

    if not plate_found:
        print("[-] No se detectaron placas en la imagen proporcionada.")
    else:
        print(f"[+] Proceso finalizado con éxito. Resultados guardados en: {os.path.join(base_dir, 'outputs')}")

if __name__ == "__main__":
    # Permite pasar el nombre de la imagen por consola
    if len(sys.argv) > 1:
        target_image = sys.argv[1]
    else:
        target_image = 'test.jpg'
        print(f"[*] Modo de uso: python main.py <nombre_de_imagen_en_carpeta_images>")
        print(f"[*] Ejecutando con imagen por defecto: '{target_image}'\n")
    
    main(target_image)
import os
import time
import csv
import cv2
from services.detector import PlateDetector
from services.preprocess import Preprocessor
from services.ocr import OCRService
from utils.helpers import ensure_directories, save_image

def run_batch_validation():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    images_dir = os.path.join(base_dir, 'images')
    outputs_dir = os.path.join(base_dir, 'outputs')
    ensure_directories([images_dir, outputs_dir])

    # Archivo de resultados
    csv_path = os.path.join(outputs_dir, 'validacion_monografia.csv')
    
    # Inicializar servicios
    print("[*] Cargando modelos de IA en memoria...")
    detector = PlateDetector(model_path=os.path.join(base_dir, 'models', 'yolov8n.pt'))
    preprocessor = Preprocessor()
    ocr = OCRService()

    # Obtener lista de imágenes (solo jpg, png, jpeg)
    valid_extensions = ('.jpg', '.jpeg', '.png')
    image_files = [f for f in os.listdir(images_dir) if f.lower().endswith(valid_extensions)]
    
    if not image_files:
        print("[-] No hay imágenes en la carpeta 'images/'. Agrega tus 50 imágenes y vuelve a intentar.")
        return

    print(f"[*] Se encontraron {len(image_files)} imágenes. Iniciando procesamiento por lotes...\n")

    total_time = 0
    
    # Abrir CSV para escribir los resultados
    with open(csv_path, mode='w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        # Encabezados del CSV
        writer.writerow(['Archivo', 'Placa_Detectada', 'Texto_OCR', 'Confianza_OCR', 'Tiempo_Segundos'])

        for img_name in image_files:
            img_path = os.path.join(images_dir, img_name)
            img = cv2.imread(img_path)
            
            if img is None:
                continue

            print(f"Procesando: {img_name}...", end=" ")
            
            # Iniciar cronómetro
            start_time = time.time()
            
            results = detector.detect(img)
            plate_found = False
            best_text = "N/A"
            best_conf = 0.0

            for result in results:
                for box in result.boxes:
                    # Ajusta la confianza si usas un modelo especializado
                    if float(box.conf[0]) < 0.60: 
                        continue
                        
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    plate_crop = img[y1:y2, x1:x2]
                    
                    if plate_crop.size > 0:
                        plate_found = True
                        processed_crop = preprocessor.prepare_for_ocr(plate_crop)
                        text, confidence = ocr.read_text(processed_crop)
                        
                        if confidence > best_conf:
                            best_text = text if text else "DESC"
                            best_conf = confidence
                        
                        # Guardar recortes para revisión visual
                        base_name = os.path.splitext(img_name)[0]
                        save_image(os.path.join(outputs_dir, f"{base_name}_crop.jpg"), plate_crop)

            # Detener cronómetro
            process_time = time.time() - start_time
            total_time += process_time
            
            # Guardar en CSV
            detectado_str = "SI" if plate_found else "NO"
            writer.writerow([img_name, detectado_str, best_text, f"{best_conf:.2f}", f"{process_time:.2f}"])
            
            print(f"[{detectado_str}] | Tiempo: {process_time:.2f}s")

    # Resumen final
    avg_time = total_time / len(image_files)
    print("\n" + "="*50)
    print("RESUMEN DE VALIDACIÓN")
    print("="*50)
    print(f"Total imágenes procesadas: {len(image_files)}")
    print(f"Tiempo promedio por imagen: {avg_time:.2f} segundos")
    print(f"Resultados guardados en: {csv_path}")
    print("="*50)

if __name__ == "__main__":
    run_batch_validation()
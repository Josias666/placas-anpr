import easyocr
import re

class OCRService:
    def __init__(self, langs=['en', 'es']):
        """
        Inicializa EasyOCR. En Windows, si no tienes CUDA (GPU) configurado,
        gpu=False previene errores y fuerza el uso de la CPU.
        """
        try:
            self.reader = easyocr.Reader(langs, gpu=False)
        except Exception as e:
            print(f"Error al inicializar EasyOCR: {e}")
            raise

    def read_text(self, image):
        """
        Extrae texto, filtra palabras no deseadas (como 'BOLIVIA') 
        y valida la estructura básica de una placa.
        """
        try:
            results = self.reader.readtext(image)
            valid_results = []

            for bbox, text, conf in results:
                raw_text = text.upper()
                
                # 1. Ignorar explícitamente la palabra BOLIVIA (o variaciones comunes de lectura)
                if 'BOLIVIA' in raw_text or 'B0LIVIA' in raw_text:
                    continue
                
                # 2. Limpieza con Regex: dejar solo letras y números
                clean_text = re.sub(r'[^A-Z0-9]', '', raw_text)
                
                # 3. Validación lógica: Una placa en Bolivia rara vez tiene menos de 5 o más de 8 caracteres
                if 5 <= len(clean_text) <= 8:
                    valid_results.append((clean_text, conf))

            if valid_results:
                # Seleccionar el mejor resultado SOLO entre los que pasaron los filtros
                best_result = max(valid_results, key=lambda item: item[1])
                return best_result[0], best_result[1]
                
            return None, 0.0
            
        except Exception as e:
            print(f"Error durante la lectura OCR: {e}")
            return None, 0.0
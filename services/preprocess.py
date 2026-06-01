import cv2
import numpy as np

class Preprocessor:
    def __init__(self):
        pass

    @staticmethod
    def prepare_for_ocr(image):
        """
        Aplica técnicas avanzadas de visión computacional para resaltar el texto
        y prepararlo para el motor EasyOCR.
        """
        try:
            # 1. Ampliar la imagen (Upscaling x2)
            # EasyOCR lee mucho mejor cuando los caracteres tienen mayor resolución
            enlarged = cv2.resize(image, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            
            # 2. Convertir a escala de grises
            gray = cv2.cvtColor(enlarged, cv2.COLOR_BGR2GRAY)
            
            # 3. Filtro bilateral para reducir el ruido (polvo/suciedad) preservando bordes
            bfilter = cv2.bilateralFilter(gray, 11, 17, 17)
            
            # 4. Ecualización adaptativa de histograma (CLAHE)
            # Esto mejora brutalmente el contraste entre las letras oscuras y el fondo claro,
            # eliminando problemas por sombras proyectadas.
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            enhanced = clahe.apply(bfilter)
            
            # 5. Padding (Márgenes)
            # Agregar un borde blanco de 20 píxeles alrededor. Los motores OCR fallan 
            # cuando la primera o última letra tocan el borde de la imagen.
            padded = cv2.copyMakeBorder(
                enhanced, 
                top=20, bottom=20, left=20, right=20, 
                borderType=cv2.BORDER_CONSTANT, 
                value=[255, 255, 255] # Color blanco
            )
            
            return padded
        except Exception as e:
            print(f"[-] Error en el preprocesamiento avanzado: {e}")
            return image
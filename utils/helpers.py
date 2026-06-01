import os
import cv2

def ensure_directories(directories):
    """Crea los directorios si no existen."""
    for directory in directories:
        os.makedirs(directory, exist_ok=True)

def save_image(path, image):
    """Guarda una imagen en la ruta especificada de forma segura."""
    try:
        cv2.imwrite(path, image)
    except Exception as e:
        print(f"Error al guardar la imagen en {path}: {e}")
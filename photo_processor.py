import io
import base64
import cv2
import numpy as np
from PIL import Image
from typing import Optional, Tuple
import logging

logger = logging.getLogger(__name__)

class PhotoProcessor:
    """Класс для обработки фотографий"""
    
    def __init__(self):
        self.face_cascade = None
        self._init_face_detector()
    
    def _init_face_detector(self):
        """Инициализация детектора лиц"""
        try:
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            self.face_cascade = cv2.CascadeClassifier(cascade_path)
            logger.info("✅ Детектор лиц загружен")
        except Exception as e:
            logger.warning(f"❌ Детектор лиц не загружен: {e}")
            self.face_cascade = None
    
    def preprocess_image(self, image: Image.Image, max_size: int = 512) -> Image.Image:
        """Подготовка изображения"""
        if image.mode != "RGB":
            image = image.convert("RGB")
        
        width, height = image.size
        if max(width, height) > max_size:
            ratio = max_size / max(width, height)
            new_width = int(width * ratio)
            new_height = int(height * ratio)
            image = image.resize((new_width, new_height), Image.LANCZOS)
        
        return image
    
    def apply_style(self, image: Image.Image, style: str) -> Image.Image:
        """Применение стиля к изображению"""
        img_array = np.array(image)
        
        style = style.lower()
        
        if "космонавт" in style:
            # Синий космический эффект
            blue_tint = np.array([200, 200, 255], dtype=np.uint8)
            img_array = cv2.addWeighted(img_array, 0.7, np.full_like(img_array, blue_tint), 0.3, 0)
            img_array = cv2.GaussianBlur(img_array, (5, 5), 0)
            
        elif "супергерой" in style:
            # Яркие насыщенные цвета
            img_array = cv2.convertScaleAbs(img_array, alpha=1.3, beta=20)
            
        elif "киберпанк" in style:
            # Неоновый эффект
            lab = cv2.cvtColor(img_array, cv2.COLOR_RGB2LAB)
            lab[:,:,0] = cv2.equalizeHist(lab[:,:,0])
            img_array = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
            
        elif "аниме" in style:
            # Эффект аниме (контуры)
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            edges = cv2.Canny(gray, 100, 200)
            edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
            img_array = cv2.addWeighted(img_array, 0.8, edges, 0.2, 0)
            
        elif "ван гог" in style or "импрессионизм" in style:
            # Эффект масляной живописи
            img_array = cv2.stylization(img_array, sigma_s=60, sigma_r=0.6)
            
        else:
            # Общий художественный фильтр
            img_array = cv2.stylization(img_array, sigma_s=30, sigma_r=0.3)
        
        return Image.fromarray(img_array)
    
    def preserve_faces(self, original: np.ndarray, styled: np.ndarray) -> np.ndarray:
        """Сохранение черт лица"""
        if self.face_cascade is None:
            return styled
        
        try:
            gray = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
            
            for (x, y, w, h) in faces:
                # Расширяем область
                x = max(0, x - 15)
                y = max(0, y - 15)
                w = min(original.shape[1] - x, w + 30)
                h = min(original.shape[0] - y, h + 30)
                
                # Смешиваем оригинальное лицо со стилизованным
                face_orig = original[y:y+h, x:x+w].astype(float)
                face_styled = styled[y:y+h, x:x+w].astype(float)
                
                # Плавное смешивание (ближе к центру - больше оригинала)
                mask = np.zeros((h, w), dtype=float)
                cv2.circle(mask, (w//2, h//2), min(w, h)//3, 1.0, -1)
                mask = cv2.GaussianBlur(mask, (51, 51), 20)
                mask = mask[:, :, np.newaxis]
                
                blended = (face_orig * mask + face_styled * (1 - mask)).astype(np.uint8)
                styled[y:y+h, x:x+w] = blended
                
        except Exception as e:
            logger.warning(f"Ошибка сохранения лица: {e}")
        
        return styled
    
    def process(self, image_bytes: bytes, prompt: str) -> Tuple[str, str]:
        """Основной метод обработки"""
        try:
            # Открываем изображение
            image = Image.open(io.BytesIO(image_bytes))
            
            # Подготавливаем
            processed = self.preprocess_image(image)
            original_np = np.array(processed)
            
            # Применяем стиль
            styled_img = self.apply_style(processed, prompt)
            styled_np = np.array(styled_img)
            
            # Сохраняем лица
            final_np = self.preserve_faces(original_np, styled_np)
            final_image = Image.fromarray(final_np)
            
            # Конвертируем в base64
            original_b64 = self.image_to_base64(processed)
            result_b64 = self.image_to_base64(final_image)
            
            return original_b64, result_b64
            
        except Exception as e:
            logger.error(f"Ошибка обработки: {e}")
            raise
    
    def image_to_base64(self, image: Image.Image) -> str:
        """Конвертация в base64"""
        buffered = io.BytesIO()
        image.save(buffered, format="PNG", quality=90)
        img_str = base64.b64encode(buffered.getvalue()).decode()
        return f"data:image/png;base64,{img_str}"

# Глобальный экземпляр процессора - ВАЖНО: именно processor
processor = PhotoProcessor()
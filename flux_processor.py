import torch
from diffusers import AutoPipelineForImage2Image, StableDiffusionImg2ImgPipeline
from PIL import Image
import io
import base64
import cv2
import numpy as np
import logging
from typing import Optional
import os

logger = logging.getLogger(__name__)

class AIPhotoProcessor:
    """Процессор с реальным ИИ для трансформации фото"""
    
    def __init__(self, model_name: str = "sdxl-turbo"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_name = model_name
        self.pipe = None
        self.face_cascade = None
        
        self._init_face_detector()
        self._load_model()
    
    def _init_face_detector(self):
        """Инициализация детектора лиц"""
        try:
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            self.face_cascade = cv2.CascadeClassifier(cascade_path)
            logger.info("✅ Детектор лиц загружен")
        except Exception as e:
            logger.warning(f"❌ Детектор лиц не загружен: {e}")
    
    def _load_model(self):
        """Загрузка ИИ модели"""
        try:
            logger.info(f"Загрузка модели {self.model_name}...")
            
            if self.model_name == "sdxl-turbo":
                # Быстрая модель для интерактивной обработки
                self.pipe = AutoPipelineForImage2Image.from_pretrained(
                    "stabilityai/sdxl-turbo",
                    torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                    variant="fp16" if self.device == "cuda" else None,
                    use_safetensors=True
                )
                self.inference_steps = 4
                self.guidance_scale = 0.0  # SDXL-Turbo не требует guidance
                
            elif self.model_name == "realistic-vision":
                # Очень качественная модель для лиц
                self.pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
                    "SG161222/Realistic_Vision_V5.1_noVAE",
                    torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                    safety_checker=None
                )
                self.inference_steps = 25
                self.guidance_scale = 7.5
                
            elif self.model_name == "dreamshaper":
                # Художественная модель для стилей
                self.pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
                    "Lykon/dreamshaper-8",
                    torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
                )
                self.inference_steps = 30
                self.guidance_scale = 7.5
                
            elif self.model_name == "playground":
                # Качественная и современная
                from diffusers import DiffusionPipeline
                self.pipe = DiffusionPipeline.from_pretrained(
                    "playgroundai/playground-v2.5-1024px-aesthetic",
                    torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                    variant="fp16" if self.device == "cuda" else None
                )
                self.inference_steps = 25
                self.guidance_scale = 3.0
                
            else:
                # По умолчанию SD 1.5
                self.pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
                    "runwayml/stable-diffusion-v1-5",
                    torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
                )
                self.inference_steps = 50
                self.guidance_scale = 7.5
            
            # Оптимизация для экономии памяти
            if self.device == "cuda":
                self.pipe.to("cuda")
                self.pipe.enable_attention_slicing()
                
                # Если мало памяти, включаем дополнительные оптимизации
                if torch.cuda.get_device_properties(0).total_memory < 8 * 1024**3:  # < 8GB
                    self.pipe.enable_model_cpu_offload()
                    self.pipe.enable_sequential_cpu_offload()
            else:
                self.pipe.to("cpu")
                self.inference_steps = min(self.inference_steps, 20)  # Меньше шагов на CPU
            
            logger.info(f"✅ Модель {self.model_name} загружена!")
            
        except Exception as e:
            logger.error(f"❌ Ошибка загрузки модели: {e}")
            self.pipe = None
    
    def _enhance_prompt(self, original_prompt: str) -> str:
        """Улучшение промпта для лучших результатов"""
        prompt_lower = original_prompt.lower()
        
        # Специальные промпты для разных стилей
        style_prompts = {
            "космонавт": (
                "RAW photo, portrait of person as astronaut in detailed space suit, "
                "helmet with reflection showing face, NASA photography, space station background, "
                "8k uhd, dslr, soft lighting, high quality, film grain, Fujifilm XT3"
            ),
            "супергерой": (
                "cinematic shot, portrait of person as superhero in comic book style costume, "
                "dynamic pose, epic city background, dramatic lighting, detailed face, "
                "Marvel style, concept art, sharp focus, 8k"
            ),
            "пират": (
                "realistic photography, portrait of person as pirate with eyepatch and pirate hat, "
                "weathered face, on ship deck, golden hour lighting, detailed skin texture, "
                "film noir style, 35mm photograph"
            ),
            "киберпанк": (
                "cyberpunk style, portrait of person with cybernetic implants and neon lights, "
                "rainy night city background, reflective wet face, Blade Runner aesthetic, "
                "neon noir, cinematic lighting, 8k"
            ),
            "аниме": (
                "anime style, portrait of person with vibrant colors and detailed eyes, "
                "manga aesthetic, keeping facial likeness, Studio Ghibli art style, "
                "beautiful, elegant, digital art"
            ),
            "ван гог": (
                "oil painting in style of Vincent van Gogh, portrait of person, "
                "visible thick brush strokes, vibrant colors, post-impressionism, "
                "artistic, textured canvas, museum quality"
            ),
            "эльф": (
                "fantasy art, portrait of person as mystical elf with pointed ears, "
                "magical glow, enchanted forest background, ethereal lighting, "
                "concept art, detailed, digital painting"
            ),
            "рыцарь": (
                "medieval portrait, person as knight in full plate armor, detailed metal textures, "
                "castle background, dramatic torch lighting, historical accuracy, "
                "Renaissance painting style"
            ),
            "зомби": (
                "horror movie still, portrait of person as zombie with decaying skin and wounds, "
                "dark atmosphere, scary, cinematic lighting, detailed gore effects, "
                "8k, photorealistic"
            ),
            "робот": (
                "sci-fi portrait, person as humanoid robot with mechanical parts and glowing eyes, "
                "futuristic, metallic textures, neon accents, detailed machinery, "
                "concept art, Blade Runner style"
            ),
            "викинг": (
                "historical portrait, person as viking warrior with braided beard and fur clothing, "
                "Nordic tattoos, snowy landscape, dramatic sky, realistic, detailed, "
                "photography, 8k"
            ),
            "фея": (
                "fantasy portrait, person as magical fairy with translucent wings, "
                "sparkling dust, enchanted forest, soft glowing light, ethereal beauty, "
                "concept art, digital painting"
            )
        }
        
        # Ищем подходящий стиль
        for style_key, style_prompt in style_prompts.items():
            if style_key in prompt_lower:
                return style_prompt
        
        # Если стиль не найден, используем общий шаблон
        return (
            f"photorealistic portrait of person as {original_prompt}, "
            "detailed face, professional photography, studio lighting, "
            "8k uhd, dslr, high quality, sharp focus"
        )
    
    def _get_negative_prompt(self, style: str) -> str:
        """Негативный промпт для улучшения качества"""
        base_negative = (
            "deformed, distorted, disfigured, poorly drawn, bad anatomy, "
            "wrong anatomy, extra limb, missing limb, floating limbs, "
            "mutated hands and fingers, disconnected limbs, mutation, "
            "mutated, ugly, disgusting, blurry, amputation"
        )
        
        if "космонавт" in style.lower():
            return f"{base_negative}, unrealistic helmet, fake suit"
        elif "супергерой" in style.lower():
            return f"{base_negative}, cheap costume, plastic"
        elif "реалистичн" in style.lower() or "фото" in style.lower():
            return f"{base_negative}, cartoon, anime, painting, drawing"
        
        return base_negative
    
    def preprocess_image(self, image: Image.Image, size: int = 512) -> Image.Image:
        """Подготовка изображения"""
        if image.mode != "RGB":
            image = image.convert("RGB")
        
        # Сохраняем пропорции
        width, height = image.size
        if max(width, height) > size:
            ratio = size / max(width, height)
            new_width = int(width * ratio)
            new_height = int(height * ratio)
            image = image.resize((new_width, new_height), Image.LANCZOS)
        
        return image
    
    def process_with_ai(self, image: Image.Image, prompt: str) -> Image.Image:
        """Обработка с помощью ИИ модели"""
        if self.pipe is None:
            raise RuntimeError("ИИ модель не загружена")
        
        enhanced_prompt = self._enhance_prompt(prompt)
        negative_prompt = self._get_negative_prompt(prompt)
        
        # Подготавливаем изображение
        processed_img = self.preprocess_image(image)
        
        logger.info(f"Генерация: {prompt}")
        
        try:
            # Генерация с разными параметрами в зависимости от модели
            if hasattr(self.pipe, 'guidance_scale'):
                # Для моделей с guidance
                result = self.pipe(
                    prompt=enhanced_prompt,
                    negative_prompt=negative_prompt,
                    image=processed_img,
                    num_inference_steps=self.inference_steps,
                    guidance_scale=self.guidance_scale,
                    strength=0.7,  # Сила влияния оригинального изображения
                    generator=torch.Generator(self.device).manual_seed(42)
                ).images[0]
            else:
                # Для моделей без guidance (например, SDXL-Turbo)
                result = self.pipe(
                    prompt=enhanced_prompt,
                    image=processed_img,
                    num_inference_steps=self.inference_steps,
                    strength=0.7,
                    guidance_scale=0.0,
                    generator=torch.Generator(self.device).manual_seed(42)
                ).images[0]
            
            return result
            
        except Exception as e:
            logger.error(f"Ошибка генерации ИИ: {e}")
            # Возвращаем оригинал в случае ошибки
            return processed_img
    
    def preserve_face(self, original: Image.Image, generated: Image.Image) -> Image.Image:
        """Сохранение черт лица из оригинала"""
        if self.face_cascade is None:
            return generated
        
        try:
            orig_np = np.array(original)
            gen_np = np.array(generated)
            
            # Приводим к одинаковому размеру
            if orig_np.shape != gen_np.shape:
                gen_np = cv2.resize(gen_np, (orig_np.shape[1], orig_np.shape[0]))
            
            # Детекция лиц
            gray = cv2.cvtColor(orig_np, cv2.COLOR_RGB2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
            
            for (x, y, w, h) in faces:
                # Расширяем область лица
                x = max(0, x - 20)
                y = max(0, y - 20)
                w = min(orig_np.shape[1] - x, w + 40)
                h = min(orig_np.shape[0] - y, h + 40)
                
                # Создаём эллиптическую маску для плавного смешивания
                mask = np.zeros((h, w), dtype=np.float32)
                cv2.ellipse(mask, 
                           (w//2, h//2),
                           (w//3, h//3),
                           0, 0, 360, 1.0, -1)
                mask = cv2.GaussianBlur(mask, (99, 99), 30)
                mask = np.clip(mask, 0, 1)
                mask = mask[:, :, np.newaxis]
                
                # Смешиваем оригинальное лицо с сгенерированным
                face_orig = orig_np[y:y+h, x:x+w].astype(float)
                face_gen = gen_np[y:y+h, x:x+w].astype(float)
                
                # Плавное смешивание: в центре больше оригинала, по краям - генерация
                blended = (face_orig * mask + face_gen * (1 - mask)).astype(np.uint8)
                gen_np[y:y+h, x:x+w] = blended
            
            return Image.fromarray(gen_np)
            
        except Exception as e:
            logger.warning(f"Ошибка при сохранении лица: {e}")
            return generated
    
    def process(self, image_bytes: bytes, prompt: str) -> tuple[str, str]:
        """Основной метод обработки"""
        try:
            # Открываем и подготавливаем изображение
            image = Image.open(io.BytesIO(image_bytes))
            processed = self.preprocess_image(image)
            
            if self.pipe is not None:
                logger.info(f"Использую ИИ модель {self.model_name} для: {prompt}")
                result = self.process_with_ai(processed, prompt)
                result = self.preserve_face(processed, result)
            else:
                logger.warning("ИИ модель не загружена, использую базовую обработку")
                result = self._apply_basic_style(processed, prompt)
            
            # Конвертируем в base64
            original_b64 = self._image_to_base64(processed)
            result_b64 = self._image_to_base64(result)
            
            return original_b64, result_b64
            
        except Exception as e:
            logger.error(f"Ошибка обработки: {e}", exc_info=True)
            # В случае ошибки возвращаем хотя бы оригинал
            try:
                image = Image.open(io.BytesIO(image_bytes))
                processed = self.preprocess_image(image)
                b64 = self._image_to_base64(processed)
                return b64, b64
            except:
                return "", ""
    
    def _apply_basic_style(self, image: Image.Image, prompt: str) -> Image.Image:
        """Базовая обработка если ИИ не доступен"""
        img_array = np.array(image)
        
        # Простые цветовые фильтры
        if "космонавт" in prompt.lower():
            blue_tint = np.array([180, 180, 220])
            img_array = cv2.addWeighted(img_array, 0.6, np.full_like(img_array, blue_tint), 0.4, 0)
            img_array = cv2.GaussianBlur(img_array, (3, 3), 0)
        elif "киберпанк" in prompt.lower():
            lab = cv2.cvtColor(img_array, cv2.COLOR_RGB2LAB)
            lab[:,:,0] = cv2.equalizeHist(lab[:,:,0])
            img_array = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
            # Добавляем неоновый эффект
            hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
            hsv[:,:,1] = hsv[:,:,1] * 1.5  # Увеличиваем насыщенность
            img_array = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        elif "аниме" in prompt.lower():
            # Упрощенный аниме эффект
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            edges = cv2.Canny(gray, 100, 200)
            edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
            img_array = cv2.addWeighted(img_array, 0.85, edges, 0.15, 0)
        
        return Image.fromarray(img_array)
    
    def _image_to_base64(self, image: Image.Image) -> str:
        """Конвертация в base64"""
        buffered = io.BytesIO()
        image.save(buffered, format="PNG", quality=95)
        img_str = base64.b64encode(buffered.getvalue()).decode()
        return f"data:image/png;base64,{img_str}"
    
    def get_model_info(self) -> dict:
        """Информация о загруженной модели"""
        return {
            "model": self.model_name,
            "device": self.device,
            "loaded": self.pipe is not None,
            "inference_steps": self.inference_steps if self.pipe else None
        }

# Создаём глобальный экземпляр с SDXL-Turbo (быстрая и качественная)
processor = AIPhotoProcessor(model_name="sdxl-turbo")
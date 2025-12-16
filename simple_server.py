from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import io
import base64
import cv2
import numpy as np
import os
import uvicorn

app = FastAPI(title="AI Photo Booth - Тестовый сервер")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Статика
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

class SimpleProcessor:
    """Простой процессор с эффектами (без загрузки моделей)"""
    
    def __init__(self):
        self.effects = {
            "космонавт": self.astronaut_effect,
            "супергерой": self.superhero_effect,
            "киберпанк": self.cyberpunk_effect,
            "пират": self.pirate_effect,
            "аниме": self.anime_effect,
            "ван гог": self.vangogh_effect,
            "эльф": self.elf_effect,
            "рыцарь": self.knight_effect,
        }
    
    def process(self, image_bytes: bytes, prompt: str):
        """Обработка изображения"""
        # Открываем изображение
        img = Image.open(io.BytesIO(image_bytes))
        if img.mode != "RGB":
            img = img.convert("RGB")
        
        # Ресайз для скорости
        img.thumbnail((512, 512))
        
        # Конвертируем в numpy для OpenCV
        img_array = np.array(img)
        
        # Применяем эффект в зависимости от промпта
        prompt_lower = prompt.lower()
        effect_applied = False
        
        for effect_name, effect_func in self.effects.items():
            if effect_name in prompt_lower:
                result_array = effect_func(img_array)
                effect_applied = True
                break
        
        if not effect_applied:
            # Общий эффект по умолчанию
            result_array = self.general_effect(img_array, prompt)
        
        # Конвертируем обратно в PIL
        result_img = Image.fromarray(result_array)
        
        # В base64
        original_b64 = self.image_to_base64(img)
        result_b64 = self.image_to_base64(result_img)
        
        return original_b64, result_b64
    
    def image_to_base64(self, image: Image.Image) -> str:
        """Конвертация в base64"""
        buffered = io.BytesIO()
        image.save(buffered, format="PNG", quality=90)
        img_str = base64.b64encode(buffered.getvalue()).decode()
        return f"data:image/png;base64,{img_str}"
    
    def astronaut_effect(self, img: np.ndarray) -> np.ndarray:
        """Эффект космонавта"""
        # Синий оттенок
        blue_tint = np.array([150, 150, 255], dtype=np.uint8)
        result = cv2.addWeighted(img, 0.6, np.full_like(img, blue_tint), 0.4, 0)
        
        # Добавляем "шлем" - круглое размытие по краям
        h, w = img.shape[:2]
        mask = np.zeros((h, w), dtype=np.float32)
        cv2.circle(mask, (w//2, h//2), min(w, h)//2 - 20, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (201, 201), 100)
        mask = mask[:, :, np.newaxis]
        
        # Размываем края как в шлеме
        blurred = cv2.GaussianBlur(result, (51, 51), 0)
        result = (result * mask + blurred * (1 - mask)).astype(np.uint8)
        
        # Добавляем блики как на стекле шлема
        y, x = np.ogrid[:h, :w]
        center_x, center_y = w//2, h//2
        dist = np.sqrt((x - center_x)**2 + (y - center_y)**2)
        max_dist = min(w, h)//2
        highlight = np.clip(1 - dist/max_dist, 0, 1)
        highlight = highlight[:, :, np.newaxis] * 50
        result = np.clip(result.astype(float) + highlight, 0, 255).astype(np.uint8)
        
        return result
    
    def superhero_effect(self, img: np.ndarray) -> np.ndarray:
        """Эффект супергероя"""
        # Усиливаем контраст и насыщенность
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        l = clahe.apply(l)
        lab = cv2.merge([l, a, b])
        result = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        
        # Добавляем виньетку для драматичности
        h, w = img.shape[:2]
        kernel_x = cv2.getGaussianKernel(w, w/3)
        kernel_y = cv2.getGaussianKernel(h, h/3)
        kernel = kernel_y * kernel_x.T
        mask = kernel / kernel.max()
        mask = mask[:, :, np.newaxis]
        
        # Затемняем края
        result = (result * 0.7 + result * mask * 0.3).astype(np.uint8)
        
        # Добавляем "силовое поле" - голубую обводку
        edges = cv2.Canny(img, 100, 200)
        edges = cv2.dilate(edges, np.ones((3,3), np.uint8), iterations=1)
        edges_rgb = np.zeros_like(img)
        edges_rgb[edges > 0] = [100, 150, 255]  # Голубой цвет
        result = cv2.addWeighted(result, 0.8, edges_rgb, 0.2, 0)
        
        return result
    
    def cyberpunk_effect(self, img: np.ndarray) -> np.ndarray:
        """Эффект киберпанка"""
        # Неоновые цвета
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        hsv[:,:,1] = np.clip(hsv[:,:,1] * 1.8, 0, 255)  # Увеличиваем насыщенность
        hsv[:,:,0] = (hsv[:,:,0] + 30) % 180  # Сдвигаем оттенок в сине-фиолетовый
        result = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        
        # Добавляем неоновые контуры
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        edges = cv2.dilate(edges, np.ones((2,2), np.uint8), iterations=1)
        
        # Разноцветные неоновые контуры
        neon_edges = np.zeros_like(img)
        neon_edges[edges > 0] = [
            np.random.randint(200, 255),
            np.random.randint(0, 100),
            np.random.randint(200, 255)
        ]
        
        result = cv2.addWeighted(result, 0.7, neon_edges, 0.3, 0)
        
        # Добавляем эффект дождя
        h, w = img.shape[:2]
        rain = np.random.randint(0, 50, (h, w), dtype=np.uint8)
        rain = cv2.GaussianBlur(rain, (3,3), 0)
        rain = rain[:, :, np.newaxis] / 255.0
        result = (result * (1 - rain) + result * 1.2 * rain).astype(np.uint8)
        
        return result
    
    def pirate_effect(self, img: np.ndarray) -> np.ndarray:
        """Эффект пирата"""
        # Сепия
        sepia_filter = np.array([
            [0.393, 0.769, 0.189],
            [0.349, 0.686, 0.168],
            [0.272, 0.534, 0.131]
        ])
        result = cv2.transform(img, sepia_filter)
        result = np.clip(result, 0, 255).astype(np.uint8)
        
        # Добавляем царапины и потертости
        h, w = img.shape[:2]
        scratches = np.random.randint(0, 30, (h, w), dtype=np.uint8)
        scratches = scratches[:, :, np.newaxis]
        result = np.clip(result.astype(float) - scratches, 0, 255).astype(np.uint8)
        
        # Виньетка
        kernel_x = cv2.getGaussianKernel(w, w/4)
        kernel_y = cv2.getGaussianKernel(h, h/4)
        kernel = kernel_y * kernel_x.T
        vignette = kernel / kernel.max()
        vignette = vignette[:, :, np.newaxis]
        result = (result * vignette * 0.8).astype(np.uint8)
        
        # Добавляем "повязку на глаз" для лиц
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        faces = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        ).detectMultiScale(gray, 1.1, 4)
        
        for (x, y, wf, hf) in faces:
            # Рисуем чёрную повязку
            eye_y = y + hf // 3
            eye_x = x + wf // 2
            eye_radius = wf // 6
            
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.circle(mask, (eye_x, eye_y), eye_radius, 255, -1)
            cv2.rectangle(mask, 
                         (eye_x - eye_radius*2, eye_y - eye_radius//2),
                         (eye_x + eye_radius*2, eye_y + eye_radius//2),
                         255, -1)
            
            mask = mask[:, :, np.newaxis] > 0
            result[mask] = [20, 20, 20]  # Чёрный цвет
            
            # Ремешок
            strap_thickness = eye_radius // 3
            cv2.line(result, 
                    (eye_x - eye_radius*2, eye_y),
                    (0, eye_y),
                    [40, 30, 20], strap_thickness)
            cv2.line(result,
                    (eye_x + eye_radius*2, eye_y),
                    (w, eye_y),
                    [40, 30, 20], strap_thickness)
        
        return result
    
    def anime_effect(self, img: np.ndarray) -> np.ndarray:
        """Эффект аниме"""
        # Упрощение цветов
        result = cv2.stylization(img, sigma_s=60, sigma_r=0.4)
        
        # Усиление контуров
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        edges = cv2.dilate(edges, np.ones((2,2), np.uint8), iterations=1)
        edges_rgb = np.zeros_like(img)
        edges_rgb[edges > 0] = [0, 0, 0]  # Чёрные контуры
        
        result = cv2.addWeighted(result, 0.9, edges_rgb, 0.1, 0)
        
        # Яркие цвета
        hsv = cv2.cvtColor(result, cv2.COLOR_RGB2HSV)
        hsv[:,:,1] = np.clip(hsv[:,:,1] * 1.5, 0, 255)  # Насыщенность
        hsv[:,:,2] = np.clip(hsv[:,:,2] * 1.2, 0, 255)  # Яркость
        result = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        
        # Большие глаза (упрощённо)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        faces = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        ).detectMultiScale(gray, 1.1, 4)
        
        for (x, y, wf, hf) in faces:
            # Увеличиваем область глаз
            eye_y = y + hf // 3
            eye_height = hf // 5
            eye_width = wf // 4
            
            # Левый глаз
            left_eye_x = x + wf // 3
            cv2.ellipse(result,
                       (left_eye_x, eye_y),
                       (eye_width, eye_height),
                       0, 0, 360,
                       [255, 255, 255], -1)
            cv2.ellipse(result,
                       (left_eye_x, eye_y),
                       (eye_width//2, eye_height//2),
                       0, 0, 360,
                       [50, 50, 150], -1)
            
            # Правый глаз
            right_eye_x = x + 2*wf // 3
            cv2.ellipse(result,
                       (right_eye_x, eye_y),
                       (eye_width, eye_height),
                       0, 0, 360,
                       [255, 255, 255], -1)
            cv2.ellipse(result,
                       (right_eye_x, eye_y),
                       (eye_width//2, eye_height//2),
                       0, 0, 360,
                       [50, 50, 150], -1)
        
        return result
    
    def vangogh_effect(self, img: np.ndarray) -> np.ndarray:
        """Эффект ван гога"""
        # Эффект масляной живописи
        result = cv2.xphoto.oilPainting(img, 7, 1)
        
        # Яркие цвета как у Ван Гога
        hsv = cv2.cvtColor(result, cv2.COLOR_RGB2HSV)
        hsv[:,:,0] = (hsv[:,:,0] + 10) % 180  # Сдвиг в жёлто-оранжевые тона
        hsv[:,:,1] = np.clip(hsv[:,:,1] * 1.3, 0, 255)  # Насыщенность
        result = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        
        # Добавляем "мазки кисти"
        h, w = img.shape[:2]
        brush_strokes = np.random.randn(h, w, 3) * 20
        result = np.clip(result.astype(float) + brush_strokes, 0, 255).astype(np.uint8)
        
        # Текстура холста
        texture = np.random.randint(220, 240, (h, w), dtype=np.uint8)
        texture = texture[:, :, np.newaxis]
        result = cv2.addWeighted(result, 0.9, texture, 0.1, 0)
        
        return result
    
    def elf_effect(self, img: np.ndarray) -> np.ndarray:
        """Эффект эльфа"""
        # Магический зелёный оттенок
        green_tint = np.array([150, 220, 150], dtype=np.uint8)
        result = cv2.addWeighted(img, 0.7, np.full_like(img, green_tint), 0.3, 0)
        
        # Свечение
        blur = cv2.GaussianBlur(result, (0,0), 10)
        result = cv2.addWeighted(result, 0.7, blur, 0.3, 0)
        
        # Добавляем острые уши для лиц
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        faces = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        ).detectMultiScale(gray, 1.1, 4)
        
        for (x, y, wf, hf) in faces:
            # Левый elf ear
            ear_height = hf // 2
            ear_width = wf // 6
            left_ear_points = np.array([
                [x - ear_width, y + hf//4],
                [x, y],
                [x, y + ear_height],
                [x - ear_width//2, y + hf//3]
            ])
            cv2.fillPoly(result, [left_ear_points], [150, 220, 150])
            
            # Правый elf ear
            right_ear_points = np.array([
                [x + wf + ear_width, y + hf//4],
                [x + wf, y],
                [x + wf, y + ear_height],
                [x + wf + ear_width//2, y + hf//3]
            ])
            cv2.fillPoly(result, [right_ear_points], [150, 220, 150])
        
        # Волшебные частицы
        h, w = img.shape[:2]
        for _ in range(50):
            px = np.random.randint(0, w)
            py = np.random.randint(0, h)
            radius = np.random.randint(2, 6)
            color = [
                np.random.randint(150, 255),
                np.random.randint(200, 255),
                np.random.randint(150, 255)
            ]
            cv2.circle(result, (px, py), radius, color, -1)
        
        return result
    
    def knight_effect(self, img: np.ndarray) -> np.ndarray:
        """Эффект рыцаря"""
        # Металлический серый оттенок
        gray_tint = np.array([150, 150, 150], dtype=np.uint8)
        result = cv2.addWeighted(img, 0.5, np.full_like(img, gray_tint), 0.5, 0)
        
        # Добавляем текстуру металла
        h, w = img.shape[:2]
        metal_texture = np.random.randint(100, 200, (h, w), dtype=np.uint8)
        metal_texture = cv2.GaussianBlur(metal_texture, (5,5), 0)
        metal_texture = metal_texture[:, :, np.newaxis]
        result = cv2.addWeighted(result, 0.8, metal_texture, 0.2, 0)
        
        # Шлем для лиц
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        faces = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        ).detectMultiScale(gray, 1.1, 4)
        
        for (x, y, wf, hf) in faces:
            # Рисуем шлем
            helmet_color = [100, 100, 120]  # Стальной цвет
            
            # Основная часть шлема
            cv2.ellipse(result,
                       (x + wf//2, y + hf//3),
                       (wf//2, hf//3),
                       0, 0, 360,
                       helmet_color, -1)
            
            # Забрало (открытое)
            cv2.rectangle(result,
                         (x + wf//3, y + hf//3 - hf//10),
                         (x + 2*wf//3, y + hf//3 + hf//10),
                         [50, 50, 70], -1)
            
            # Нащёчники
            cv2.ellipse(result,
                       (x, y + hf//2),
                       (wf//4, hf//4),
                       0, 270, 90,
                       helmet_color, -1)
            cv2.ellipse(result,
                       (x + wf, y + hf//2),
                       (wf//4, hf//4),
                       0, 90, 270,
                       helmet_color, -1)
        
        # Добавляем царапины на доспехи
        for _ in range(20):
            x1 = np.random.randint(0, w)
            y1 = np.random.randint(0, h)
            x2 = x1 + np.random.randint(-20, 20)
            y2 = y1 + np.random.randint(-20, 20)
            cv2.line(result, (x1, y1), (x2, y2), [40, 40, 40], 2)
        
        return result
    
    def general_effect(self, img: np.ndarray, prompt: str) -> np.ndarray:
        """Общий эффект для неизвестных промптов"""
        # Случайный художественный эффект
        h, w = img.shape[:2]
        
        # Создаём градиентный фон
        y, x = np.ogrid[:h, :w]
        gradient = x / w * 0.5 + y / h * 0.5
        gradient = (gradient * 255).astype(np.uint8)
        gradient = gradient[:, :, np.newaxis]
        
        # Наложение градиента
        result = cv2.addWeighted(img, 0.7, gradient, 0.3, 0)
        
        # Добавляем текст промпта как водяной знак
        font = cv2.FONT_HERSHEY_SIMPLEX
        text = prompt[:20]  # Обрезаем длинный текст
        text_size = cv2.getTextSize(text, font, 0.5, 1)[0]
        text_x = w - text_size[0] - 10
        text_y = h - 10
        
        cv2.putText(result, text, (text_x, text_y), font, 0.5, [255, 255, 255, 128], 1)
        
        return result

# Создаём процессор
processor = SimpleProcessor()

# HTML страница
HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>AI Photo Booth - Демо</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            max-width: 800px;
            margin: 0 auto;
            padding: 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            color: white;
        }
        .container {
            background: rgba(255, 255, 255, 0.1);
            backdrop-filter: blur(10px);
            padding: 30px;
            border-radius: 20px;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
        }
        h1 { text-align: center; margin-bottom: 30px; }
        .upload-area {
            border: 3px dashed rgba(255,255,255,0.3);
            border-radius: 15px;
            padding: 40px;
            text-align: center;
            margin: 20px 0;
            cursor: pointer;
        }
        .preview {
            display: flex;
            justify-content: space-around;
            margin: 30px 0;
            flex-wrap: wrap;
        }
        .preview img {
            max-width: 300px;
            border-radius: 10px;
            border: 3px solid white;
        }
        button {
            padding: 15px 30px;
            background: #4CAF50;
            color: white;
            border: none;
            border-radius: 10px;
            font-size: 18px;
            cursor: pointer;
            width: 100%;
            margin: 10px 0;
        }
        select, input {
            width: 100%;
            padding: 10px;
            margin: 10px 0;
            border-radius: 5px;
            border: none;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🤖 AI Photo Booth (Демо-версия)</h1>
        
        <div class="upload-area" id="uploadArea">
            <h3>📸 Загрузите фото</h3>
            <p>Кликните или перетащите изображение</p>
            <input type="file" id="fileInput" accept="image/*" style="display: none;">
        </div>
        
        <div id="imagePreview"></div>
        
        <select id="styleSelect">
            <option value="космонавт">🚀 Космонавт</option>
            <option value="супергерой">🦸 Супергерой</option>
            <option value="киберпанк">🤖 Киберпанк</option>
            <option value="пират">🏴‍☠️ Пират</option>
            <option value="аниме">🌸 Аниме</option>
            <option value="ван гог">🎨 Ван Гог</option>
            <option value="эльф">🧝 Эльф</option>
            <option value="рыцарь">⚔️ Рыцарь</option>
        </select>
        
        <input type="text" id="customPrompt" placeholder="Или введите свой стиль...">
        
        <button onclick="processImage()">🎨 Преобразовать фото!</button>
        
        <div class="preview" id="resultSection" style="display: none;">
            <div>
                <h3>Оригинал</h3>
                <img id="originalImage" src="" alt="Original">
            </div>
            <div>
                <h3>Результат</h3>
                <img id="editedImage" src="" alt="Edited">
            </div>
        </div>
    </div>

    <script>
        let currentFile = null;
        
        document.getElementById('uploadArea').addEventListener('click', () => {
            document.getElementById('fileInput').click();
        });
        
        document.getElementById('fileInput').addEventListener('change', (e) => {
            if (e.target.files[0]) {
                currentFile = e.target.files[0];
                const reader = new FileReader();
                reader.onload = function(e) {
                    document.getElementById('imagePreview').innerHTML = `
                        <img src="${e.target.result}" style="max-width: 300px;">
                    `;
                };
                reader.readAsDataURL(currentFile);
            }
        });
        
        async function processImage() {
            if (!currentFile) {
                alert('Сначала загрузите фото!');
                return;
            }
            
            const style = document.getElementById('styleSelect').value;
            const custom = document.getElementById('customPrompt').value;
            const prompt = custom || style;
            
            const formData = new FormData();
            formData.append('image', currentFile);
            formData.append('prompt', prompt);
            
            try {
                const response = await fetch('/api/edit', {
                    method: 'POST',
                    body: formData
                });
                
                const result = await response.json();
                
                if (result.success) {
                    document.getElementById('originalImage').src = result.original;
                    document.getElementById('editedImage').src = result.edited;
                    document.getElementById('resultSection').style.display = 'flex';
                } else {
                    alert('Ошибка: ' + result.error);
                }
            } catch (error) {
                alert('Ошибка соединения: ' + error);
            }
        }
        
        // Drag & drop
        const uploadArea = document.getElementById('uploadArea');
        uploadArea.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadArea.style.borderColor = '#4CAF50';
        });
        
        uploadArea.addEventListener('dragleave', () => {
            uploadArea.style.borderColor = 'rgba(255,255,255,0.3)';
        });
        
        uploadArea.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadArea.style.borderColor = 'rgba(255,255,255,0.3)';
            if (e.dataTransfer.files[0]) {
                document.getElementById('fileInput').files = e.dataTransfer.files;
                document.getElementById('fileInput').dispatchEvent(new Event('change'));
            }
        });
    </script>
</body>
</html>
"""

# API endpoints
@app.get("/")
async def home():
    return HTMLResponse(HTML_PAGE)

@app.get("/api/health")
async def health():
    return {"status": "healthy", "service": "AI Photo Booth Demo"}

@app.post("/api/edit")
async def edit_photo(
    image: UploadFile = File(...),
    prompt: str = Form("космонавт")
):
    """Обработка фото"""
    try:
        contents = await image.read()
        original_b64, result_b64 = processor.process(contents, prompt)
        
        return {
            "success": True,
            "original": original_b64,
            "edited": result_b64,
            "prompt": prompt
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }

if __name__ == "__main__":
    print("\n" + "="*50)
    print("🤖 AI Photo Booth - Демо сервер")
    print("="*50)
    print("✅ Запускается мгновенно (без загрузки моделей)")
    print("🎨 8 готовых эффектов на выбор")
    print("🚀 Работает на CPU")
    print("="*50)
    print("📱 Откройте в браузере: http://localhost:8000")
    print("="*50)
    
    uvicorn.run(app, host="0.0.0.0", port=8000)
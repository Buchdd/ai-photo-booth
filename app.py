from fastapi import FastAPI, UploadFile, File, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import io
import logging
from config import config
from photo_processor import processor
#from flux_processor import processor

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Создаем приложение
app = FastAPI(title="AI Photo Booth", version="1.0")

# Подключаем статические файлы
app.mount("/static", StaticFiles(directory="static"), name="static")

# Настраиваем шаблоны
templates = Jinja2Templates(directory="templates")

# ========== РОУТЫ ==========

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Главная страница"""
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/api/health")
async def health_check():
    """Проверка работы API"""
    return JSONResponse({
        "status": "healthy",
        "service": "AI Photo Booth",
        "version": "1.0"
    })

@app.get("/api/presets")
async def get_presets():
    """Список предустановленных стилей"""
    presets = [
        {"id": "astronaut", "name": "🚀 Космонавт", "prompt": "космонавт"},
        {"id": "superhero", "name": "🦸 Супергерой", "prompt": "супергерой"},
        {"id": "pirate", "name": "🏴‍☠️ Пират", "prompt": "пират"},
        {"id": "cyberpunk", "name": "🤖 Киберпанк", "prompt": "киберпанк"},
        {"id": "anime", "name": "🌸 Аниме", "prompt": "аниме"},
        {"id": "vangogh", "name": "🎨 Ван Гог", "prompt": "ван гог"},
        {"id": "watercolor", "name": "🖌️ Акварель", "prompt": "акварель"},
        {"id": "knight", "name": "⚔️ Рыцарь", "prompt": "рыцарь"},
    ]
    return JSONResponse({"presets": presets})

@app.post("/api/edit")
async def edit_photo(
    image: UploadFile = File(...),
    prompt: str = Form("космонавт")
):
    """Обработка фото"""
    try:
        logger.info(f"Получен запрос на редактирование: {prompt}")
        
        # Проверяем размер файла
        contents = await image.read()
        if len(contents) > config.MAX_FILE_SIZE_MB * 1024 * 1024:
            return JSONResponse({
                "success": False,
                "error": f"Файл слишком большой. Максимум: {config.MAX_FILE_SIZE_MB}MB"
            })
        
        # Обрабатываем фото
        original_b64, result_b64 = processor.process(contents, prompt)
        
        logger.info("Обработка завершена успешно")
        
        return JSONResponse({
            "success": True,
            "original": original_b64,
            "edited": result_b64,
            "prompt": prompt
        })
        
    except Exception as e:
        logger.error(f"Ошибка при обработке: {str(e)}")
        return JSONResponse({
            "success": False,
            "error": str(e)
        })

@app.get("/test")
async def test_page():
    """Тестовая страница для проверки"""
    return HTMLResponse("""
    <h1>✅ AI Photo Booth работает!</h1>
    <p>Проверьте:</p>
    <ul>
        <li><a href="/">Главная страница</a></li>
        <li><a href="/api/health">Health check</a></li>
        <li><a href="/api/presets">Список стилей</a></li>
    </ul>
    """)

# ========== ЗАПУСК ==========

if __name__ == "__main__":
    import uvicorn
    
    print("\n" + "="*50)
    print("🤖 AI Photo Booth - Простая версия")
    print("="*50)
    print(f"📱 Домашняя страница: http://localhost:{config.PORT}")
    print(f"📚 API Health check: http://localhost:{config.PORT}/api/health")
    print(f"🧪 Тестовая страница: http://localhost:{config.PORT}/test")
    print("="*50 + "\n")
    
    uvicorn.run(
        "app:app",
        host=config.HOST,
        port=config.PORT,
        reload=config.DEBUG
    )
import os
from dataclasses import dataclass

@dataclass
class Config:
    """Конфигурация приложения"""
    # Настройки сервера
    HOST: str = "0.0.0.0"
    PORT: int = 4000
    DEBUG: bool = True
    
    # Настройки обработки изображений
    MAX_FILE_SIZE_MB: int = 10
    MAX_IMAGE_DIMENSION: int = 512
    
    # Пути
    STATIC_DIR: str = "static"
    UPLOAD_DIR: str = "static/uploads"
    RESULTS_DIR: str = "static/results"
    
    def __post_init__(self):
        """Создаём необходимые директории"""
        os.makedirs(self.UPLOAD_DIR, exist_ok=True)
        os.makedirs(self.RESULTS_DIR, exist_ok=True)
        os.makedirs(self.STATIC_DIR, exist_ok=True)

config = Config()
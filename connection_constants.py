import os

# Yandex Cloud AI Studio. The key and the folder id are read from environment variables, never stored in the code:
#   export YANDEX_API_KEY="..."
#   export YANDEX_FOLDER_ID="..."
YANDEX_MODEL = "yandexgpt-5-pro/latest"
YANDEX_API_KEY = os.getenv("YANDEX_API_KEY")
YANDEX_FOLDER_ID = os.getenv("YANDEX_FOLDER_ID")

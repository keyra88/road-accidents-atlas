# Данные и импорт

Источник данных — открытые выгрузки проекта «Карта ДТП», основанные на официальной статистике ГИБДД с частичной очисткой и нормализацией координат.

В исследовании использовалась выгрузка по **Владимирской области** (`vladimirskaia-oblast.geojson`, период `01.01.2015 – 31.01.2026`, SHA-256: `e7a5b8a386fe9fabd9858c9b7c43af0031927bdf4199b0c62d9cd53cac73f9e7`).

## Загрузка и импорт

1. Скачайте GeoJSON (или ZIP-архив с GeoJSON) нужного региона на странице [dtp-stat.ru/opendata](https://dtp-stat.ru/opendata/).
2. Импортируйте выгрузку из корня репозитория (распаковывать ZIP вручную не нужно):

```bash
.venv/bin/python data/import_data.py /path/to/vladimirskaia-oblast.geojson.zip
```

Скрипт проверит корректность формата, скопирует файл в `data/raw/` и сохранит рядом метаданные `.source.json` (число записей, дату импорта и SHA-256). Сырые выгрузки исключены из Git через `.gitignore`.

## Структура исходного GeoJSON

Выгрузка представляет собой `FeatureCollection`, где каждый элемент соответствует одному ДТП:
- `geometry.coordinates` — пара `[longitude, latitude]`;
- `properties` — дата и время (`datetime`), муниципальное образование (`region`), тип ДТП (`category`), тяжесть (`severity`), освещённость (`light`), теги погоды (`weather`), число участников и пострадавших (`participants_count`, `injured_count`, `dead_count`);
- вложенный список `vehicles[*].participants[*]` — сведения об участниках, включая роль (`Водитель`) и стаж вождения (`years_of_driving_experience`).

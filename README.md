
# Ryzen AI NPU Starter (ONNX Runtime + AMD Execution Provider)

Шаблон репозитория для практики с **AMD Ryzen AI Software**, **ONNX Runtime** и **NPU (XDNA)** на ноутбуках с Ryzen AI.
Подходит для Windows 11 + Python 3.11+.

## 📦 Состав
- `scripts/export_resnet_to_onnx.py` — экспорт модели (PyTorch → ONNX).
- `scripts/quantize_onnx.py` — PTQ-квантование (FP32 → INT8).
- `scripts/infer_onnx_npu.py` — инференс на NPU через AMDExecutionProvider (fallback на CPU/GPU).
- `scripts/benchmark_providers.py` — сравнение CPU / CUDA / DirectML / AMDExecutionProvider.
- `utils/provider_check.py` — вывод доступных Execution Providers.
- `requirements.txt` — зависимости (минимум).
- `results/` — сюда падают логи, метрики и оптимизированные модели.
- `models/` — сохранённые ONNX-модели.
- `data/` — тестовые изображения и т.п.

## 🛠️ Установка
1) Установи Python 3.11+ и Git.
2) Установи зависимости:
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
3) Поставь **AMD Ryzen AI Software** со страницы AMD и включи AMDExecutionProvider.
4) (Опционально) Для DirectML:
```bash
pip install onnxruntime-directml
```

## ✅ Проверка окружения
```bash
python utils/provider_check.py
```
Ожидаем увидеть среди провайдеров хотя бы один из:
- `AMDExecutionProvider` — NPU (Ryzen AI EP)
- `CUDAExecutionProvider` — GPU (NVIDIA)
- `DmlExecutionProvider` — DirectML (Windows)
- `CPUExecutionProvider` — CPU

## 🔄 Базовый пайплайн
1) Экспортируем модель в ONNX:
```bash
python scripts/export_resnet_to_onnx.py --out models/resnet18.onnx
```
2) Квантование до INT8 и сохранение:
```bash
python scripts/quantize_onnx.py --in models/resnet18.onnx --out models/resnet18.int8.onnx
```
3) Инференс на NPU / GPU / CPU:
```bash
python scripts/infer_onnx_npu.py --model models/resnet18.int8.onnx --image data/sample.jpg --provider AMDExecutionProvider
```
4) Бенчмарк провайдеров:
```bash
python scripts/benchmark_providers.py --model models/resnet18.int8.onnx --warmup 5 --runs 50
```

## 🧪 Данные
Положи любое изображение в `data/`, например `sample.jpg`. Для ResNet18 ожидается вход 3x224x224.

## ⚠️ Заметки
- `AMDExecutionProvider` устанавливается вместе с Ryzen AI Software; иногда требуется специальная сборка ONNX Runtime от AMD.
- Если провайдера нет — скрипты автоматически сделают fallback на первый доступный (например, CPU).
- На Windows для NVIDIA CUDA нужен `onnxruntime-gpu` и CUDA Toolkit, но в шаблоне это опционально.

## 🗂️ Структура
```
ryzen-ai-npu-template/
├── scripts/
├── utils/
├── models/
├── data/
├── results/
├── notebooks/
├── requirements.txt
├── README.md
└── LICENSE
```

## 📊 План тренировок
Следуй 30-дневному плану: экспорт → оптимизация → квантование → инференс → бенчмарк → свой проект (CV/NLP/Voice).

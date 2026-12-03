import os
from ultralytics import YOLO
import onnxruntime as ort
import numpy as np


def main():
    # 1. Путь к вашему конфигурационному файлу датасета
    data_yaml = "./data/aquarium/data.yaml"

    # 2. Загружаем предобученную модель YOLOv8m (в ONNX весит ~100 МБ, запас до 300 МБ огромный)
    # Если не хватит видеопамяти (VRAM < 6 ГБ), замените на "yolov8s.pt" или уменьшите batch до 8
    model = YOLO("yolov8m.pt")

    # 3. Запускаем обучение с настройками под небольшой датасет (448 снимков)
    results = model.train(
        data=data_yaml,
        epochs=150,  # достаточное количество эпох для малого датасета
        patience=30,  # ранняя остановка, если метрика не растёт 30 эпох
        imgsz=640,  # разрешение (если mAP будет 0.52-0.54, попробуйте увеличить до 800)
        batch=16,  # размер батча (при ошибке OutOfMemory поставьте 8 или 4)
        dropout=0.1,  # регуляризация для защиты от переобучения
        mosaic=1.0,  # склейка 4 картинок для лучшего поиска мелких рыб
        mixup=0.15,  # смешивание изображений для расширения выборки
        copy_paste=0.1,  # копирование объектов на другие кадры
        close_mosaic=15,  # отключение mosaic за 15 эпох до конца для точной подгонки рамок
        project="aquarium_runs",
        name="yolov8m_exp1",
        exist_ok=True,
    )

    # 4. Загружаем лучшие сохранённые веса по итогам обучения
    best_weights_path = os.path.join(
        "model_checkpoints", "aquarium", "runs", "detect", "aquarium", "yolov8m_exp1", "weights", "best.pt"
    )
    best_model = YOLO(best_weights_path)

    # 5. Финальная валидация и вывод целевой метрики
    metrics = best_model.val(data=data_yaml, imgsz=640)
    map50_95 = metrics.box.map
    map50 = metrics.box.map50

    print("\n" + "=" * 40)
    print(f"Итоговый mAP50:    {map50:.4f}")
    print(f"Итоговый mAP50-95: {map50_95:.4f} (Цель: >= 0.5500)")
    print("=" * 40 + "\n")

    return best_model


def export(best_model):
    # Экспорт в ONNX со встроенным NMS
    onnx_path = best_model.export(
        format="onnx",
        imgsz=640,  # фиксирует вход [1, 3, 640, 640]
        nms=True,  # встраивает NMS и формирует выход [1, K, 6] (x1, y1, x2, y2, conf, cls)
        conf=0.25,  # порог уверенности внутри NMS (при необходимости измените)
        iou=0.45,  # порог IoU внутри NMS
        max_det=300,  # максимальное число детекций K (выход будет)
        dynamic=False,  # статические размерности батча и кадра
        simplify=True,  # оптимизация графа
        opset=12,  # стабильный opset для операций NMS
    )

    # Проверка размера файла
    size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
    print(f"Файл сохранён: {onnx_path} ({size_mb:.2f} МБ)")

    # Проверка фактических входов и выходов через ONNX Runtime
    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

    input_info = session.get_inputs()[0]
    output_info = session.get_outputs()[0]

    print(
        f"Вход модели:  name={input_info.name}, shape={input_info.shape}, type={input_info.type}"
    )
    print(
        f"Выход модели: name={output_info.name}, shape={output_info.shape}, type={output_info.type}"
    )

    # Тестовый прогон на пустом тензоре [1, 3, 640, 640] float32 в [0, 1]
    dummy_input = np.zeros((1, 3, 640, 640), dtype=np.float32)
    outputs = session.run(None, {input_info.name: dummy_input})
    print(f"Форма выходного тензора при инференсе: {outputs[0].shape}")


if __name__ == "__main__":
    model = main()
    export(model)

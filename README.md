# RoboHand — практика 2

В MuJoCo манипулятор Franka Panda учится переносить куб к цели. За основу взят [учебный проект Практикума](https://git.sourcecraft.dev/practicum/ap-physicalai-1) в ревизии `70ea0fe0e039846126bd0f87f38738b710a0d515`.

[Итоги пяти экспериментов и проверка гипотезы](RESULTS.md).

[Финальные чекпоинты](https://github.com/Maxishoo/RoboHand/releases/download/practice-2/robohand-checkpoints.zip) · [метрики обучения](evidence/training.csv) · [данные всех эпизодов](evidence/episodes.csv).

## Обучение

Откройте [`train.ipynb` в Google Colab](https://colab.research.google.com/github/Maxishoo/RoboHand/blob/main/train.ipynb) и выберите среду выполнения с GPU. Baseline использует 4096 параллельных сред, 1001 итерацию и seed `1`. В каждом опыте меняется один параметр из таблицы.

| Запуск | Изменение относительно baseline |
| --- | --- |
| `baseline` | Настройки учебного проекта |
| `max_iters_500` | 500 итераций вместо 1001 |
| `box_target_strong` | `box_target` с 8 до 40 |
| `qpos_strong` | `robot_target_qpos` с 0,3 до 30 |
| `box_target_weak` | `box_target` с 8 до 4 |

Гипотеза самостоятельного эксперимента: если снизить вес `box_target` с 8 до 4, доля успешных эпизодов снизится, поскольку агент получит меньшую награду за доставку куба к цели. Критерий подтверждения — меньше успешных эпизодов, чем у baseline при тех же начальных условиях.

## Возобновление

Подключите Google Диск в отдельной ячейке ноутбука. Логи и чекпоинты сохраняются в `MyDrive/RoboHand/panda-4096-seed1/logs`. При завершении сеанса создайте новый сеанс, снова подключите Диск и запустите ноутбук с теми же параметрами. Скрипт загружает последний целый чекпоинт и выполняет оставшиеся итерации. Эпизоды в симуляторе начинаются заново, веса модели и состояние оптимизатора восстанавливаются.

На машине с постоянным диском используйте ту же команду после перезапуска, подставив доступный постоянный каталог.

```bash
python3 train.py --exp_name baseline --num_envs 4096 --max_iters 1001 --save_interval 25 --log_root /data/robohand/logs --resume_latest
```

## Оценка

Распакуйте `robohand-checkpoints.zip` в корень проекта. Прежде чем запускать оценку, проверьте целостность файлов командой `shasum -a 256 -c evidence/checkpoints.sha256`. На Mac запустите CPU-контейнер через `./scripts/run_container.sh --cpu`. В контейнере подставьте путь к модели нужного опыта. Короткий прогон заканчивается на `model_499.pt`, остальные — на `model_1000.pt`.

```bash
python3 inference.py --device cpu --checkpoint logs/baseline/model_1000.pt --episodes 10 --seed 42 --headless
python3 inference.py --device cpu --checkpoint logs/baseline/model_1000.pt --episodes 100 --seed 1000 --headless
```

Первая команда воспроизводит оценку по заданию, вторая — дополнительную проверку на новых начальных состояниях. Ссылки на записи одинакового эпизода для всех пяти моделей есть в [отчёте](RESULTS.md#сравнение-с-baseline). Для живого просмотра запустите ту же команду без `--headless` и откройте `http://localhost:6080/vnc.html`.

Для отдельного контроля с дообучением доступны [протокол](evidence/finetune-protocol.md), [архив двух моделей](https://github.com/Maxishoo/RoboHand/releases/download/practice-2/robohand-finetune.zip) и [контрольные суммы](evidence/finetune-checkpoints.sha256). После распаковки используйте `--episodes 10 --seed 2000` с нужным `model_1029.pt` из `logs/finetune`.

# RoboHand — практика 2

В MuJoCo манипулятор Franka Panda учится переносить куб к цели. За основу взят [учебный проект Практикума](https://git.sourcecraft.dev/practicum/ap-physicalai-1) в ревизии `70ea0fe0e039846126bd0f87f38738b710a0d515`.

## Обучение

Откройте [`train.ipynb` в Google Colab](https://colab.research.google.com/github/Maxishoo/RoboHand/blob/main/train.ipynb) и выберите среду выполнения с GPU. Используйте один seed, одну модель и одинаковое число параллельных сред. В каждом опыте меняется один параметр из таблицы.

| Запуск | Изменение относительно baseline |
| --- | --- |
| `baseline` | Настройки учебного проекта |
| `max_iters_500` | 500 итераций вместо 1001 |
| `box_target_strong` | `box_target` с 8 до 40 |
| `qpos_strong` | `robot_target_qpos` с 0,3 до 30 |
| `box_target_weak` | `box_target` с 8 до 4 |

Гипотеза самостоятельного эксперимента: если снизить вес `box_target` с 8 до 4, доля успешных эпизодов снизится, поскольку агент получит меньшую награду за доставку куба к цели. Критерий подтверждения — меньше успешных эпизодов, чем у baseline при тех же начальных условиях.

## Оценка

На Mac запустите CPU-контейнер через `./scripts/run_container.sh --cpu`. Распакуйте архивы экспериментов в корень проекта. В контейнере оцените последнюю модель каждого опыта на 10 эпизодах с seed `42`, подставив её путь.

```bash
python3 inference.py --checkpoint logs/baseline/model_1000.pt --episodes 10 --seed 42 --headless
```

Для просмотра поведения можно запустить ту же команду без `--headless` и открыть `http://localhost:6080/vnc.html`. Время заносится из `experiment.json`, `mean_reward` берётся из лога обучения, а доля успехов — из итоговой строки инференса.

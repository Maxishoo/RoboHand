"""Обучение Panda PickCube с RSL-RL (PPO).

Запуск:
    python3 train.py
    python3 train.py --num_envs 4096 --max_iters 1001
    python3 train.py --exp_name my_run --resume logs/my_run/model_150.pt
"""

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path
from zipfile import is_zipfile

from device_utils import (
    apply_mjx_overrides_to_playground_cfg,
    default_num_envs,
    default_torch_device,
    rslrl_brax_wrapper_jax_device_rank,
)

import jax
import torch
from mujoco_playground import registry, wrapper_torch
from rsl_rl.runners import OnPolicyRunner

from config import ENV_NAME, build_runner_cfg


jax.config.update("jax_default_matmul_precision", "highest")


class CheckpointRunner(OnPolicyRunner):
    previous_seconds = 0.0
    started_at = 0.0

    def save(self, path, infos=None):
        infos = dict(infos or {}, training_seconds=self.training_seconds())
        temporary = f"{path}.{os.getpid()}.partial"
        super().save(temporary, infos)
        os.replace(temporary, path)

    def training_seconds(self):
        return self.previous_seconds + time.monotonic() - self.started_at


def write_json(path, data):
    temporary = path.with_suffix(f".{os.getpid()}.partial")
    temporary.write_text(json.dumps(data, indent=2, default=str) + "\n")
    temporary.replace(path)


def latest_checkpoint(log_dir):
    candidates = (
        path for path in log_dir.glob("model_*.pt")
        if path.stem.removeprefix("model_").isdigit()
    )
    for path in sorted(candidates, key=lambda p: int(p.stem.removeprefix("model_")), reverse=True):
        if path.is_file() and is_zipfile(path):
            return path
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Обучение PandaPickCube (RSL-RL PPO)")
    parser.add_argument("--exp_name", type=str, default=None,
                        help="Имя эксперимента (default: PandaPickCube_YYYYMMDD_HHMMSS)")
    parser.add_argument("--num_envs", type=int, default=None,
                        help="Число параллельных сред (по умолчанию: 4096 на CUDA, меньше на CPU/MPS)")
    parser.add_argument("--max_iters", type=int, default=1001,
                        help="Количество итераций обучения (default: 1001)")
    parser.add_argument("--device", type=str, default=None,
                        help="Устройство PyTorch (по умолчанию: лучший доступный cuda/mps/cpu)")
    parser.add_argument("--log_root", type=Path, default=Path("logs"),
                        help="Каталог для чекпоинтов и логов всех запусков")
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument("--resume", type=Path,
                        help="Путь к чекпоинту для дополнительного обучения")
    resume.add_argument("--resume_latest", action="store_true",
                        help="Продолжить последний запуск с именем --exp_name до общего числа --max_iters")
    parser.add_argument("--save_interval", type=int, default=50,
                        help="Интервал сохранения чекпоинтов (default: 50)")
    parser.add_argument("--seed", type=int, default=1,
                        help="Random seed (default: 1)")
    parser.add_argument("--box_target", type=float,
                        help="Вес награды за доставку куба к цели")
    parser.add_argument("--robot_target_qpos", type=float,
                        help="Вес награды за близость к исходной позе")
    args = parser.parse_args()
    if args.resume_latest and not args.exp_name:
        parser.error("--resume_latest требует --exp_name")
    return args


def resolve_log_dir(args) -> Path:
    """Возвращает директорию лога и создаёт её."""
    if args.exp_name:
        exp_name = args.exp_name
    elif args.resume:
        # Продолжаем тот же эксперимент: берём имя из пути к чекпоинту
        exp_name = args.resume.resolve().parent.name
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_name = f"{ENV_NAME}_{timestamp}"

    log_dir = args.log_root / exp_name
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir


def main():
    args = parse_args()

    device = default_torch_device(args.device)
    num_envs = default_num_envs(args.num_envs)
    device_rank = rslrl_brax_wrapper_jax_device_rank(device)

    log_dir = resolve_log_dir(args)

    print(f"Среда:            {ENV_NAME}")
    print(f"Устройство:       {device}")
    print(f"Параллельных сред: {num_envs}")
    print(f"Итерации:         {args.max_iters}")
    print(f"Лог/чекпоинты:    {log_dir}")
    print()

    env_cfg = registry.get_default_config(ENV_NAME)
    apply_mjx_overrides_to_playground_cfg(env_cfg)
    scales = env_cfg.reward_config.scales
    if args.box_target is not None:
        scales.box_target = args.box_target
    if args.robot_target_qpos is not None:
        scales.robot_target_qpos = args.robot_target_qpos
    settings = {
        "environment": ENV_NAME,
        "seed": args.seed,
        "num_envs": num_envs,
        "max_iters": args.max_iters,
        "reward_scales": scales.to_dict(),
        "mjx_impl": env_cfg.impl,
    }
    checkpoint = args.resume
    if args.resume_latest:
        run_path = log_dir / "run.json"
        if run_path.exists() and json.loads(run_path.read_text()) != settings:
            raise SystemExit(f"Параметры запуска отличаются от {run_path}. Укажите другое имя эксперимента.")
        write_json(run_path, settings)
        checkpoint = latest_checkpoint(log_dir)

    raw_env = registry.load(ENV_NAME, config=env_cfg)

    brax_env = wrapper_torch.RSLRLBraxWrapper(
        raw_env,
        num_actors=num_envs,
        seed=args.seed,
        episode_length=env_cfg.episode_length,
        action_repeat=1,
        device_rank=device_rank,
    )
    brax_env.device = torch.device(device)
    # RSL-RL 3.x Logger обращается к env.cfg, которого нет в RSLRLBraxWrapper
    brax_env.cfg = {}

    cfg_dict = build_runner_cfg(raw_env.observation_size)
    cfg_dict["seed"] = args.seed
    cfg_dict["max_iterations"] = args.max_iters
    cfg_dict["save_interval"] = args.save_interval

    # Сохраняем конфиг до создания runner'а (construct_algorithm делает pop на actor/critic)
    config_path = log_dir / "config.json"
    write_json(config_path, cfg_dict)
    print(f"Конфиг сохранён: {config_path}")

    runner = CheckpointRunner(brax_env, cfg_dict, str(log_dir), device=device)
    iterations = args.max_iters
    if checkpoint:
        print(f"Загрузка чекпоинта: {checkpoint}")
        infos = runner.load(str(checkpoint), map_location=device) or {}
        if args.resume_latest:
            runner.current_learning_iteration += 1
            runner.alg.learning_rate = runner.alg.optimizer.param_groups[0]["lr"]
            runner.previous_seconds = infos.get("training_seconds", 0.0)
            iterations -= runner.current_learning_iteration
            print(f"Осталось итераций: {max(iterations, 0)}")

    print("=" * 60)
    print("  Начинаю обучение...")
    print("=" * 60)
    print()

    runner.started_at = time.monotonic()
    if iterations > 0:
        runner.learn(num_learning_iterations=iterations, init_at_random_ep_len=False)
    elapsed = runner.training_seconds()

    write_json(log_dir / "experiment.json", {
        **settings,
        "device": torch.cuda.get_device_name(device) if device.startswith("cuda") else device,
        "training_seconds": elapsed,
    })

    print()
    print("=" * 60)
    print(f"  Обучение завершено за {elapsed:.0f} с ({elapsed / 60:.1f} мин)")
    print(f"  Логи и чекпоинты: {log_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()

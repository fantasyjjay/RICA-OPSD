"""RICA training entry point."""
import hydra

from verl.trainer.main_sdar import run_sdar


@hydra.main(config_path="config", config_name="ppo_trainer", version_base=None)
def main(config):
    if not config.algorithm.get("rica", {}).get("enabled", False):
        raise ValueError("RICA requires algorithm.rica.enabled=true")
    if float(config.algorithm.sdar.get("sdar_coef", 0.0)) != 0.0:
        raise ValueError("RICA requires algorithm.sdar.sdar_coef=0")
    run_sdar(config)


if __name__ == "__main__":
    main()

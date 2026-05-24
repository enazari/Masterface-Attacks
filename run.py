"""Single entry point for the masterface reproducibility package.

Reads the YAML config, looks at `attack_mode`, and runs the appropriate
in-process attack pipeline.

Usage:
    python run.py --config <name>
    python run.py --config_name <name>     # accepted alias
"""
import argparse
import sys

import yaml

from masterface.utils.configs import find_config


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", "--config_name", dest="config_name",
                        required=True,
                        help="Short name of the config (without .yaml extension)")
    args = parser.parse_args()

    config_path = find_config(args.config_name)
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    attack_mode = config.get("attack_mode", "masterface")
    print(f"[run] config: {config_path}")
    print(f"[run] attack_mode: {attack_mode}")

    if attack_mode == "masterface":
        from masterface.attack._runner import main as run_masterface
        sys.argv = ["masterface", "--config_name", args.config_name]
        return run_masterface()
    elif attack_mode == "jt":
        from masterface.jt_attack._runner import main as run_jt
        sys.argv = ["jt_attack", "--config_name", args.config_name]
        return run_jt()
    else:
        raise ValueError(
            f"Unknown attack_mode '{attack_mode}'. "
            "Expected 'masterface' or 'jt'."
        )


if __name__ == "__main__":
    main()

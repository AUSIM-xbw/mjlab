from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
COMMAND_CACHE_CPP = REPO_ROOT / "src" / "data" / "command_cache.cpp"
CONFIG_LOADER_CPP = REPO_ROOT / "src" / "data" / "config_loader.cpp"
CONFIG_FILES = (
    REPO_ROOT / "config" / "MZ2501_V1.0" / "comm_proxy_config.yaml",
    REPO_ROOT / "config" / "MZ2501_V1.1" / "comm_proxy_config.yaml",
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> int:
    command_cache_text = COMMAND_CACHE_CPP.read_text(encoding="utf-8")
    config_loader_text = CONFIG_LOADER_CPP.read_text(encoding="utf-8")

    require(
        "constexpr float kBodyCommandPredictionPeriodSeconds = 0.02f;"
        in command_cache_text,
        "body command prediction period must retain the 0.02s C++ default",
    )
    require(
        "constexpr float kWaist1PredictionPeriodSeconds = 0.05f;"
        in command_cache_text,
        "Waist1 prediction period must retain the 0.05s C++ default",
    )

    for key in (
        "body_command_prediction_period_seconds",
        "waist1_prediction_period_seconds",
    ):
        require(
            key in config_loader_text,
            f"runtime config loader must read {key}",
        )
        for config_file in CONFIG_FILES:
            require(
                key in config_file.read_text(encoding="utf-8"),
                f"{config_file} must configure {key}",
            )

    print("position limit prediction periods are YAML-configurable with C++ defaults")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except AssertionError as exc:
        print(f"TEST FAILED: {exc}", file=sys.stderr)
        raise SystemExit(1) from None

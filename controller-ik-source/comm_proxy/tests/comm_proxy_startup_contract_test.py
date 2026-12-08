from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_CPP = REPO_ROOT / "src" / "comm_proxy_main.cpp"
README = REPO_ROOT / "README.md"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> int:
    main_cpp_text = MAIN_CPP.read_text(encoding="utf-8")
    readme_text = README.read_text(encoding="utf-8")

    require(
        "findParamsFileArg" in main_cpp_text and '"--params-file"' in main_cpp_text,
        "comm_proxy_main.cpp must support ROS 2 --params-file startup",
    )
    require(
        "config_path" in main_cpp_text,
        "comm_proxy_main.cpp must read config_path for startup",
    )
    require(
        "--params-file" in readme_text,
        "README.md must document --params-file startup",
    )
    require(
        "config_path:=" in readme_text,
        "README.md must document config_path startup",
    )

    print("comm_proxy startup supports config_path and --params-file")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except AssertionError as exc:
        print(f"TEST FAILED: {exc}", file=sys.stderr)
        raise SystemExit(1) from None

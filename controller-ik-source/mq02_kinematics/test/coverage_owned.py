"""Measure all owned production C++ and retain gcov's missing compiler lines."""
import hashlib
import importlib.util
import json
import pathlib
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET


def load_scope(repo):
    scope = json.loads((repo / "test/coverage_scope.json").read_text())
    owned = set(scope["owned_candidates"])
    unreferenced = set(scope["unreferenced_headers"])
    candidates = {path.relative_to(repo).as_posix() for directory in ["src", "include"]
                  for path in (repo / directory).rglob("*")
                  if path.suffix in {".cpp", ".h", ".hpp", ".cc", ".cxx", ".c"}
                  and not path.name.endswith("_test.cpp")}
    assert not owned & unreferenced
    assert candidates == {name for name in owned | unreferenced if not name.startswith("third_party/")}
    cmake = (repo / "CMakeLists.txt").read_text()
    for name in unreferenced:
        header = pathlib.Path(name)
        header_name = r'(?<![A-Za-z0-9_])' + re.escape(header.name) + r'\b'
        assert name.startswith("include/") and not re.search(header_name, cmake)
        include = re.compile(r'^\s*#\s*include\s*[<"][^>"]*' + header_name +
                             r'[>"]', re.MULTILINE)
        assert all(not include.search((repo / source).read_text()) for source in owned)
    for name in owned | unreferenced:
        path = (repo / name).resolve()
        assert path.is_relative_to(repo) and path.is_file()
    return scope, owned


def compiler_lines(build, repo, owned):
    pattern = re.compile(r"block \d+:`" + re.escape(str(repo)) + r"/([^']+)':(.+)")
    mapped = {name: set() for name in owned}
    notes_files = sorted(build.rglob("*.gcno"))
    assert notes_files
    for notes in notes_files:
        with subprocess.Popen(["gcov-dump", "-l", str(notes)], stdout=subprocess.PIPE,
                              text=True) as process:
            for line in process.stdout:
                if "block " not in line:
                    continue
                match = pattern.search(line)
                if match and match[1] in mapped:
                    mapped[match[1]].update(int(value) for value in re.findall(r"\d+", match[2]))
            if process.wait() != 0:
                raise RuntimeError("gcov-dump failed: " + str(notes))
    return mapped


def retain_compiler_lines(coverage, mapped, repo, scope):
    supplement = []
    for name, numbers in mapped.items():
        if not numbers and name not in coverage:
            proof = scope["zero_line_headers"][name]
            assert hashlib.sha256((repo / name).read_bytes()).hexdigest() == proof["sha256"]
            continue
        lines = coverage.setdefault(name, {})
        source_count = len((repo / name).read_text().splitlines())
        for number in sorted(numbers - set(lines)):
            assert 0 < number <= source_count
            lines[number] = 0
            supplement.append({"file": name, "line": number, "hits": 0})
    return supplement


def write_owned(build, repo, artifact, writer_path):
    scope, owned = load_scope(repo)
    coverage = {}
    for item in ET.parse(artifact / "coverage.xml").findall(".//class"):
        name = item.attrib["filename"]
        if name in owned:
            coverage[name] = {int(line.attrib["number"]): int(line.attrib["hits"])
                              for line in item.findall("./lines/line")}
    mapped = compiler_lines(build, repo, owned)
    supplement = retain_compiler_lines(coverage, mapped, repo, scope)
    assert scope["params_reset_line"] in coverage["src/solver/analytic_ik/hotel/core/kinematic.cpp"]
    shutil.copy2(artifact / "coverage.xml", artifact / "coverage-raw-unfiltered.xml")
    specification = importlib.util.spec_from_file_location("coverage_writer", writer_path)
    writer = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(writer)
    writer.write_reports(coverage, repo, artifact, "analytic_ik_service-owned")
    audit = {"repo": scope["repo"], "owned_candidates": sorted(owned),
             "unreferenced_headers": scope["unreferenced_headers"],
             "compiler_supplement": supplement, "coverage_complete": True,
             "counter_policy": "Compiler lines omitted by gcov retained as zero; no positive hits inferred.",
             "zero_line_headers": scope["zero_line_headers"],
             "source_hashes": {name: hashlib.sha256((repo / name).read_bytes()).hexdigest()
                               for name in sorted(owned)}}
    (artifact / "coverage-scope-audit.json").write_text(json.dumps(audit, indent=2))
    metadata_path = artifact / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    assert metadata["repo_path"] == scope["repo"] and metadata["ut_executed"]
    assert metadata["exit_status"] == 0
    metadata["coverage_complete"] = True
    metadata["coverage_scope"] = "owned C++ production; compiler omitted lines retained"
    temporary = metadata_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(metadata, indent=2))
    temporary.replace(metadata_path)


if __name__ == "__main__":
    try:
        write_owned(*(pathlib.Path(argument).resolve() for argument in sys.argv[1:]))
    except (AssertionError, KeyError, OSError, RuntimeError, ValueError) as error:
        raise SystemExit("Owned C++ coverage audit failed: " + repr(error)) from error

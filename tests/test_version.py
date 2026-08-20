import ast
from pathlib import Path
import re


REPO_ROOT = Path(__file__).resolve().parents[1]


def _gui_version():
    tree = ast.parse(
        (REPO_ROOT / 'src' / 'spike_detector' / 'gui.py').read_text(encoding='utf-8')
    )
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if any(isinstance(target, ast.Name) and target.id == 'APP_VERSION' for target in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError('APP_VERSION is missing from gui.py')


def _pyproject_version():
    text = (REPO_ROOT / 'pyproject.toml').read_text(encoding='utf-8')
    match = re.search(r'^version\s*=\s*"([^"]+)"\s*$', text, flags=re.MULTILINE)
    assert match is not None, 'project version is missing from pyproject.toml'
    return match.group(1)


def _log_version():
    text = (REPO_ROOT / 'LOG.md').read_text(encoding='utf-8')
    match = re.search(r'^Current version:\s*`([^`]+)`\s*$', text, flags=re.MULTILINE)
    assert match is not None, 'current version is missing from LOG.md'
    return match.group(1)


def test_release_version_is_consistent():
    versions = {_gui_version(), _pyproject_version(), _log_version()}
    assert len(versions) == 1, f'version fields disagree: {sorted(versions)}'
    version = next(iter(versions))
    log_text = (REPO_ROOT / 'LOG.md').read_text(encoding='utf-8')
    assert f'Released GUI version `{version}`' in log_text

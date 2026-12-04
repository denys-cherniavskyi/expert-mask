"""Every script that a public file names or loads goes out with the release (scripts/export_release.py PUBLIC_SCRIPTS):
otherwise the public tests, the reproduction script or a pre-registration point at a file that is not there."""

import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("export_release", ROOT / "scripts" / "export_release.py")
er = importlib.util.module_from_spec(spec)
spec.loader.exec_module(er)

NAMED = re.compile(r'scripts(?:/|" / ")([a-z0-9_]+)\.py')


def test_every_named_script_is_public():
    public = set(er.PUBLIC_SCRIPTS)
    files = [*ROOT.glob("tests/*.py"), *ROOT.glob("prereg/*.md"), ROOT / "README.md", ROOT / "DATASET_CARD.md",
             ROOT / "scripts/reproduce.sh", ROOT / "scripts/audit.sh", ROOT / "scripts/v07_oq_olmoe.sh",
             ROOT / "paper/main.tex", *(ROOT / "scripts" / f"{name}.py" for name in public)]
    missing = {}
    for f in files:
        for name in NAMED.findall(f.read_text()):
            if name not in public:
                missing.setdefault(name, []).append(str(f.relative_to(ROOT)))
    assert not missing, missing

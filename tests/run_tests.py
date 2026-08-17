"""Plain test runner - no pytest dependency needed."""
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import test_agent as t

tests = [name for name in dir(t) if name.startswith("test_")]
passed, failed = 0, 0
for name in tests:
    try:
        getattr(t, name)()
        print(f"PASS  {name}")
        passed += 1
    except Exception as e:
        print(f"FAIL  {name}: {e}")
        traceback.print_exc()
        failed += 1

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
EOF
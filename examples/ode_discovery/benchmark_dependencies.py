"""Load the PySINDy implementation used by the ODE benchmark."""

from importlib import import_module, metadata
from pathlib import Path
import sys


PYSINDY_VERSION = "1.7.5"
REQUIRED_API = ("EnsembleOptimizer", "FiniteDifference", "PolynomialLibrary", "STLSQ", "WeakPDELibrary")


def load_pysindy():
    package = import_module("pysindy")
    origin = getattr(package, "__file__", None)
    missing = [name for name in REQUIRED_API if not callable(getattr(package, name, None))]
    if origin is None or missing:
        location = origin or list(getattr(package, "__path__", ()))
        raise RuntimeError(f"Invalid PySINDy import from {location} in {sys.executable}. "
                           f"Missing benchmark API: {', '.join(missing)}. Check --vendor and local module names.")

    # PySINDy 1.7.5 derives __version__ from pkg_resources, whose working set can
    # predate adding the vendored package to sys.path. Read the imported copy's metadata directly.
    package_root = Path(origin).resolve().parent.parent
    versions = {dist.version for dist in metadata.distributions(name="pysindy", path=[str(package_root)]) if dist.version}
    if len(versions) > 1:
        raise RuntimeError(f"Conflicting PySINDy versions in {package_root}: {', '.join(sorted(versions))}. "
                           "Point --vendor at a clean installation.")
    version = next(iter(versions), getattr(package, "__version__", None))
    if version != PYSINDY_VERSION:
        raise RuntimeError(f"The benchmark requires PySINDy {PYSINDY_VERSION}. "
                           f"Imported version {version or 'unknown'} from {origin} in {sys.executable}. "
                           "Point --vendor at the pinned dependencies.")
    return package, version

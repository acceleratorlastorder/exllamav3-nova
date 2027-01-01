"""Build Nova's optional SM86 libraries in this checkout, using the active Python environment."""
import argparse
from importlib.util import find_spec
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


NOVA = Path(__file__).resolve().parent
PACKAGE = NOVA.parent / "exllamav3"
WINDOWS = sys.platform == "win32"
ARCH = "sm_86"  # These kernels and their runtime guards are specific to Ampere SM86.


def nvcc():
    if os.getenv("NVCC"):
        return os.environ["NVCC"]
    home = os.getenv("CUDA_HOME") or os.getenv("CUDA_PATH") or "/usr/local/cuda"
    compiler = Path(home) / "bin" / ("nvcc.exe" if WINDOWS else "nvcc")
    if compiler.is_file():
        return str(compiler)
    if path := shutil.which("nvcc"):
        return path
    raise SystemExit("Cannot find nvcc. Set CUDA_HOME or NVCC to locate the CUDA toolkit.")


def host_compiler():
    if os.getenv("CXX"):
        return os.environ["CXX"]
    if not WINDOWS or shutil.which("cl.exe"):
        return None
    # nvcc can set up its own VS environment when given the MSVC binaries directory.
    where = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    if where.is_file():
        vs = subprocess.check_output([
            str(where), "-latest", "-products", "*", "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath",
        ], text=True).strip()
        if vs:
            vc = Path(vs) / "VC"
            version = (vc / "Auxiliary/Build/Microsoft.VCToolsVersion.default.txt").read_text().strip()
            return str(vc / "Tools/MSVC" / version / "bin/Hostx64/x64")
    raise SystemExit("Cannot find MSVC. Use an x64 Visual Studio developer shell or set CXX.")


def library_flags(name, torch_dir):
    flags = ["-lineinfo", "--cudart=shared", "-shared"]
    if not WINDOWS:
        flags.append("-Xcompiler=-fPIC,-fvisibility=hidden")
    # Match the extension's RMSNorm division and reciprocal square root.
    if name in {"early", "prefill", "verify_moe", "flash_residual"}:
        flags.append("--use_fast_math")
    if name == "verify_moe":
        flags += ["--expt-relaxed-constexpr", f"-I{PACKAGE / 'exllamav3_ext'}", f"-I{torch_dir / 'include'}"]
        if WINDOWS:
            # The MSVC instantiations of the PyTorch headers refer to c10 type metadata.
            flags += ["-Xcompiler=/MD,/O2", f"-L{torch_dir / 'lib'}", "-lc10"]
    return flags


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Run the standalone CUDA tests before publishing")
    args = parser.parse_args()
    if sys.platform not in ("linux", "win32"):
        parser.error("The Nova helpers support Linux and Windows with NVIDIA CUDA.")
    torch = find_spec("torch")
    if torch is None:
        parser.error("Use a Python environment with PyTorch installed.")
    torch_dir = Path(torch.origin).parent
    command = [nvcc(), "-std=c++17", "-O3", f"-arch={ARCH}"]
    if compiler := host_compiler():
        command += ["-ccbin", compiler]
    if WINDOWS:
        command += ["-DNOMINMAX", "-DWIN32_LEAN_AND_MEAN", "-Xcompiler=/Zc:preprocessor"]
    suffix = ".dll" if WINDOWS else ".so"
    out = PACKAGE / "_nova"
    out.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        libraries = []
        for source in sorted((NOVA / "kernels").glob("*.cu")):
            target = stage / (source.stem + suffix)
            print("Building", target.name, flush=True)
            flags = library_flags(source.stem, torch_dir)
            subprocess.run([*command, *flags, source, "-o", target], cwd=stage, check=True)
            libraries.append(target)
        if args.check:
            for source in sorted((NOVA / "checks").glob("*.cu")):
                test = stage / (source.stem + (".exe" if WINDOWS else ""))
                subprocess.run([*command, source, "-o", test], cwd=stage, check=True)
                subprocess.run([test], cwd=stage, check=True)
        for library in libraries:
            library.replace(out / library.name)
    print(f"Built {len(libraries)} libraries for {ARCH} in {out}")


if __name__ == "__main__":
    main()

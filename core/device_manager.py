from __future__ import annotations

import os
import re
import site
import subprocess
import sys
from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass
class DeviceInfo:
    """Detected compute device and ONNX Runtime provider selection."""

    use_gpu: bool
    provider: str  # "cuda", "dml", or "cpu"
    gpu_name: str  # Detected discrete GPU name, or ""
    has_discrete_gpu: bool
    summary: str  # Human-readable Korean summary for UI


_DISCRETE_NVIDIA_RE = re.compile(
    r"nvidia|geforce|rtx|gtx|quadro|tesla|titan", re.IGNORECASE
)
_DISCRETE_AMD_RE = re.compile(
    r"radeon\s*(?:rx|pro|vii|r9|r7|hd\s*[5-8]\d{3})|firepro", re.IGNORECASE
)
_DISCRETE_INTEL_RE = re.compile(r"intel.*arc\b", re.IGNORECASE)
_INTEGRATED_OR_VIRTUAL_RE = re.compile(
    r"microsoft\s+basic|uhd\s+graphics|iris|hd\s+graphics|virtual|vmware|parsec|rdp|citrix|displaylink",
    re.IGNORECASE,
)

_CACHED_DISCRETE_GPUS: Optional[List[str]] = None
_CUDA_DLLS_PREPARED = False


def prepare_cuda_dll_paths() -> None:
    """Register pip-installed NVIDIA CUDA/cuDNN DLL directories so ONNX Runtime CUDA loads cleanly."""
    global _CUDA_DLLS_PREPARED
    if _CUDA_DLLS_PREPARED:
        return
    _CUDA_DLLS_PREPARED = True

    if sys.platform != "win32":
        return

    # 1. Collect candidate CUDA/cuDNN DLL directories (works both in Python and PyInstaller --onefile)
    candidate_dirs: List[str] = []

    meipass = getattr(sys, "_MEIPASS", None)
    if meipass and os.path.isdir(meipass):
        candidate_dirs.append(meipass)
        for sub_rel in ("nvidia", os.path.join("onnxruntime", "capi")):
            sub_dir = os.path.join(meipass, sub_rel)
            if os.path.isdir(sub_dir):
                candidate_dirs.append(sub_dir)
                if sub_rel == "nvidia":
                    for sub in os.listdir(sub_dir):
                        bdir = os.path.join(sub_dir, sub, "bin")
                        if os.path.isdir(bdir):
                            candidate_dirs.append(bdir)

    try:
        sp_dirs = list(site.getsitepackages())
        user_sp = site.getusersitepackages()
        if user_sp:
            sp_dirs.append(user_sp)
    except Exception:
        sp_dirs = []

    # When running as a frozen .exe without bundled 2GB cuDNN DLLs, also check local Python nvidia packages
    if getattr(sys, "frozen", False):
        local_app = os.environ.get("LOCALAPPDATA", "")
        if local_app:
            py_base = os.path.join(local_app, "Programs", "Python")
            if os.path.isdir(py_base):
                for py_ver in os.listdir(py_base):
                    cand_sp = os.path.join(py_base, py_ver, "Lib", "site-packages")
                    if os.path.isdir(cand_sp) and cand_sp not in sp_dirs:
                        sp_dirs.append(cand_sp)

    for sp in sp_dirs:
        nv_root = os.path.join(sp, "nvidia")
        if os.path.isdir(nv_root):
            for sub in os.listdir(nv_root):
                bdir = os.path.join(nv_root, sub, "bin")
                if os.path.isdir(bdir):
                    candidate_dirs.append(bdir)

    # Also check standard CUDA Toolkit bin if installed
    cuda_path = os.environ.get("CUDA_PATH", "")
    if cuda_path:
        cbin = os.path.join(cuda_path, "bin")
        if os.path.isdir(cbin):
            candidate_dirs.append(cbin)

    cur_path = os.environ.get("PATH", "")
    for d in candidate_dirs:
        try:
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(d)
        except Exception:
            pass
        if d not in cur_path:
            cur_path = d + os.pathsep + cur_path
    os.environ["PATH"] = cur_path

    # 2. Let onnxruntime preload its CUDA/cuDNN dependencies if supported (ORT >= 1.21)
    try:
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls(cuda=True, cudnn=True)
    except Exception:
        pass


def detect_discrete_gpus() -> List[str]:
    """Detect any discrete GPU (NVIDIA, AMD Radeon RX/PRO, Intel Arc) installed on the PC."""
    global _CACHED_DISCRETE_GPUS
    if _CACHED_DISCRETE_GPUS is not None:
        return list(_CACHED_DISCRETE_GPUS)

    found: List[str] = []
    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    # Method 1: Windows PowerShell/CIM Win32_VideoController (covers NVIDIA, AMD, Intel Arc)
    if sys.platform == "win32":
        try:
            out = subprocess.check_output(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name) -join \"`n\"",
                ],
                stderr=subprocess.DEVNULL,
                timeout=4,
                creationflags=creation_flags,
            ).decode("utf-8", errors="ignore")
            for line in out.splitlines():
                name = line.strip()
                if not name:
                    continue
                if _is_discrete_gpu_name(name) and name not in found:
                    found.append(name)
        except Exception:
            pass

    # Method 2: nvidia-smi fallback (works on both Windows and Linux)
    if not found:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                stderr=subprocess.DEVNULL,
                timeout=3,
                creationflags=creation_flags,
            ).decode("utf-8", errors="ignore")
            for line in out.splitlines():
                name = line.strip()
                if name and name not in found:
                    found.append(name)
        except Exception:
            pass

    _CACHED_DISCRETE_GPUS = found
    return list(found)


def _is_discrete_gpu_name(name: str) -> bool:
    if _INTEGRATED_OR_VIRTUAL_RE.search(name):
        # Intel Arc can contain "Intel" but not "UHD"/"Iris"; check Arc first
        if _DISCRETE_INTEL_RE.search(name):
            return True
        return False
    if _DISCRETE_NVIDIA_RE.search(name):
        return True
    if _DISCRETE_AMD_RE.search(name):
        return True
    if _DISCRETE_INTEL_RE.search(name):
        return True
    return False


def _probe_ort_providers() -> Tuple[bool, bool]:
    """Return (cuda_available, dml_available) for ONNX Runtime."""
    prepare_cuda_dll_paths()
    try:
        import onnxruntime as ort

        providers = set(ort.get_available_providers())
        return ("CUDAExecutionProvider" in providers, "DmlExecutionProvider" in providers)
    except Exception:
        return (False, False)


def resolve_compute_device(preference: str = "auto") -> DeviceInfo:
    """Resolve the best compute device according to preference ('auto', 'gpu', 'cpu').

    Default 'auto':
      - If a discrete GPU (NVIDIA / AMD / Intel Arc) is installed AND a GPU execution
        provider (CUDA or DirectML) is available -> use discrete GPU automatically.
      - Otherwise (integrated GPU only or no GPU provider) -> use CPU automatically.
    """
    pref = (preference or "auto").lower()
    discrete_gpus = detect_discrete_gpus()
    has_discrete = len(discrete_gpus) > 0
    primary_gpu = discrete_gpus[0] if has_discrete else ""

    if pref == "cpu":
        return DeviceInfo(
            use_gpu=False,
            provider="cpu",
            gpu_name=primary_gpu,
            has_discrete_gpu=has_discrete,
            summary="CPU (사용자 선택)",
        )

    cuda_ok, dml_ok = _probe_ort_providers()

    # In 'auto' mode, only enable GPU if a discrete GPU is actually present
    wants_gpu = has_discrete if pref == "auto" else True

    if wants_gpu:
        # Prefer CUDA on NVIDIA discrete GPUs
        is_nvidia = bool(_DISCRETE_NVIDIA_RE.search(primary_gpu)) if primary_gpu else cuda_ok
        if is_nvidia and cuda_ok:
            label = primary_gpu or "NVIDIA GPU"
            return DeviceInfo(
                use_gpu=True,
                provider="cuda",
                gpu_name=label,
                has_discrete_gpu=has_discrete,
                summary=f"외장 GPU ({label} · CUDA)",
            )
        # Fallback to DirectML (supports AMD Radeon RX, Intel Arc, and NVIDIA without CUDA)
        if dml_ok:
            label = primary_gpu or "DirectML GPU"
            return DeviceInfo(
                use_gpu=True,
                provider="dml",
                gpu_name=label,
                has_discrete_gpu=has_discrete,
                summary=f"외장 GPU ({label} · DirectML)",
            )
        # If user forced GPU and CUDA is available even without WMI name match
        if pref == "gpu" and cuda_ok:
            return DeviceInfo(
                use_gpu=True,
                provider="cuda",
                gpu_name=primary_gpu or "CUDA GPU",
                has_discrete_gpu=has_discrete,
                summary=f"GPU ({primary_gpu or 'CUDA'})",
            )

    if has_discrete and pref == "auto":
        return DeviceInfo(
            use_gpu=False,
            provider="cpu",
            gpu_name=primary_gpu,
            has_discrete_gpu=True,
            summary=f"CPU (외장 GPU 감지됨: {primary_gpu}, GPU 런타임 미설치)",
        )

    return DeviceInfo(
        use_gpu=False,
        provider="cpu",
        gpu_name="",
        has_discrete_gpu=False,
        summary="CPU (외장 GPU 없음)",
    )

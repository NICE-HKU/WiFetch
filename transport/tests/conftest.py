import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _cuda_ok() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


@pytest.fixture(params=["host", "cuda"])
def backend_kind(request):
    if request.param == "cuda" and not _cuda_ok():
        pytest.skip("no CUDA device")
    return request.param

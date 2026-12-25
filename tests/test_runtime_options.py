import pytest

from qwen_tts.runtime import resolve_runtime_options


class FakeCuda:
    def __init__(self, available=True, capability=(7, 5)):
        self._available = available
        self._capability = capability

    def is_available(self):
        return self._available

    def get_device_capability(self, _device=None):
        return self._capability


class FakeTorch:
    float32 = "float32"
    float16 = "float16"
    bfloat16 = "bfloat16"

    def __init__(self, available=True, capability=(7, 5)):
        self.cuda = FakeCuda(available, capability)


def test_auto_uses_fp32_and_sdpa_on_turing():
    options = resolve_runtime_options(
        device="cuda:0",
        dtype="auto",
        attention="auto",
        torch_module=FakeTorch(capability=(7, 5)),
        flash_available=True,
    )
    assert options.dtype_name == "float32"
    assert options.dtype == "float32"
    assert options.attention == "sdpa"


def test_auto_uses_bf16_and_flash_on_ampere_when_installed():
    options = resolve_runtime_options(
        device="cuda:0",
        dtype="auto",
        attention="auto",
        torch_module=FakeTorch(capability=(8, 6)),
        flash_available=True,
    )
    assert options.dtype_name == "bfloat16"
    assert options.attention == "flash_attention_2"


def test_explicit_aliases_are_normalized():
    options = resolve_runtime_options(
        device="cuda:0",
        dtype="fp16",
        attention="eager",
        torch_module=FakeTorch(capability=(7, 5)),
        flash_available=False,
    )
    assert options.dtype_name == "float16"
    assert options.dtype == "float16"
    assert options.attention == "eager"


def test_cpu_auto_uses_fp32_and_eager():
    options = resolve_runtime_options(
        device="cpu",
        dtype="auto",
        attention="auto",
        torch_module=FakeTorch(available=False),
        flash_available=False,
    )
    assert options.dtype_name == "float32"
    assert options.attention == "eager"


@pytest.mark.parametrize("dtype", ["float32", "fp32"])
def test_explicit_fp32_uses_sdpa_even_when_flash_is_available(dtype):
    options = resolve_runtime_options(
        device="cuda:0",
        dtype=dtype,
        attention="auto",
        torch_module=FakeTorch(capability=(8, 6)),
        flash_available=True,
    )
    assert options.dtype_name == "float32"
    assert options.attention == "sdpa"


def test_explicit_flash_rejects_fp32_before_loading_model():
    with pytest.raises(ValueError, match="float16.*bfloat16"):
        resolve_runtime_options(
            device="cuda:0",
            dtype="float32",
            attention="flash_attention_2",
            torch_module=FakeTorch(capability=(8, 6)),
            flash_available=True,
        )

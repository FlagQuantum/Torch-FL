# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""MetaX complex tensor routing and device-residency regression tests."""

import pytest
import torch_fl
import torch


pytestmark = pytest.mark.main_ops


def _require_metax() -> None:
    if not torch_fl.backend_config_path().endswith("backends_metax.conf"):
        pytest.skip("requires a MetaX wheel")
    if torch_fl.flagos.device_count() < 1:
        pytest.skip("MetaX device is unavailable")


@pytest.mark.parametrize("dtype", (torch.complex64, torch.complex128))
def test_complex_zero_and_fill_stay_on_flagos(dtype):
    _require_metax()
    tensor = torch.empty(8, dtype=dtype, device="flagos:0")

    returned = tensor.zero_()
    assert returned is tensor
    assert tensor.device.type == "flagos"
    torch.testing.assert_close(tensor.cpu(), torch.zeros(8, dtype=dtype))

    returned = tensor.fill_(2 + 3j)
    assert returned is tensor
    assert tensor.device.type == "flagos"
    torch.testing.assert_close(tensor.cpu(), torch.full((8,), 2 + 3j, dtype=dtype))


@pytest.mark.parametrize("dtype", (torch.complex64, torch.complex128))
def test_complex_scalar_tensor_and_masked_assignment_stay_on_flagos(dtype):
    _require_metax()
    scalar = torch.scalar_tensor(1, dtype=dtype, device="flagos:0")

    assert scalar.shape == ()
    assert scalar.dtype == dtype
    assert scalar.device.type == "flagos"
    assert scalar.device.index == 0
    assert scalar.cpu() == torch.tensor(1, dtype=dtype)

    output = torch.empty((4, 2), dtype=dtype, device="flagos:0")
    output[:, 0] = 1
    expected = torch.zeros((4, 2), dtype=dtype)
    expected[:, 0] = 1
    assert output.dtype == dtype
    assert output.device.type == "flagos"
    torch.testing.assert_close(output.cpu(), expected)


@pytest.mark.parametrize(
    ("dtype", "real_dtype"),
    ((torch.complex64, torch.float32), (torch.complex128, torch.float64)),
)
def test_complex_scalar_tensor_preserves_autograd_dtype_and_device(dtype, real_dtype):
    _require_metax()
    real = torch.tensor(
        [0.2, -0.4],
        dtype=real_dtype,
        device="flagos:0",
        requires_grad=True,
    )
    imag = torch.tensor(
        [0.3, 0.7],
        dtype=real_dtype,
        device="flagos:0",
        requires_grad=True,
    )
    value = torch.complex(real, imag)

    loss = value.real.sum() * 2 + value.imag.sum() * 3
    loss.backward()

    expected_real = torch.full((2,), 2, dtype=real_dtype)
    expected_imag = torch.full((2,), 3, dtype=real_dtype)
    assert real.grad.dtype == real_dtype
    assert real.grad.device.type == "flagos"
    assert imag.grad.dtype == real_dtype
    assert imag.grad.device.type == "flagos"
    torch.testing.assert_close(real.grad.cpu(), expected_real)
    torch.testing.assert_close(imag.grad.cpu(), expected_imag)

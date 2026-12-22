import numpy as np
import pytest

from dust_extinction.conversions import AxAvToExv


@pytest.mark.parametrize("Av", [0.5, 1.0, 3.1])
def test_AxAvToExv_values(Av):
    axav = np.array([0.5, 1.0, 1.5, 2.0])
    model = AxAvToExv(Av=Av)

    np.testing.assert_allclose(model(axav), (axav - 1.0) * Av)

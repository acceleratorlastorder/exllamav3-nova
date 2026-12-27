import pytest

from exllamav3.model.nova_prefill import stream_threshold

pytestmark = pytest.mark.nogpu


@pytest.mark.parametrize("rows, expected", [
    (1, 15), (31, 15), (32, 4), (63, 4), (64, 4), (65, 6), (127, 6), (128, 6),
    (129, 8), (255, 8), (256, 8), (4096, 8), (4097, 15), (32768, 15),
])
def test_row_threshold(rows, expected):
    assert stream_threshold(rows, 15) == expected
    assert stream_threshold(rows, 3) == 3

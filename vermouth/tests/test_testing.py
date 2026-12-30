# SPDX-License-Identifier: Apache-2.0
"""Tests for helpers intended for downstream test suites."""

import numpy as np
import pytest

from vermouth.molecule import Block
from vermouth.testing import assert_equal_blocks, compare_itp


ITP = """\
[ moleculetype ]
TEST 1
[ atoms ]
1 A 1 X A1 1 0 72
2 B 1 X B1 1 0 72
[ bonds ]
1 2 1 0.2 100
"""


def test_compare_itp_equal(tmp_path):
    """Comments and whitespace do not change the parsed topology."""
    first = tmp_path / 'first.itp'
    second = tmp_path / 'second.itp'
    first.write_text(ITP, encoding='utf-8')
    second.write_text('; comment\n' + ITP.replace('TEST 1', 'TEST    1'),
                      encoding='utf-8')
    compare_itp(first, second)


@pytest.mark.parametrize('old, new', [('TEST 1', 'OTHER 1'),
                                      ('TEST 1', 'TEST 2'),
                                      ('A1 1 0 72', 'A1 1 0 73'),
                                      ('0.2 100', '0.2 200')])
def test_compare_itp_different(tmp_path, old, new):
    """The packaged comparison helper still rejects differing topologies."""
    first = tmp_path / 'first.itp'
    second = tmp_path / 'second.itp'
    first.write_text(ITP, encoding='utf-8')
    second.write_text(ITP.replace(old, new), encoding='utf-8')
    with pytest.raises(AssertionError, match="assert "):
        compare_itp(first, second)


@pytest.mark.parametrize('delta, equal', [(0.0005, True), (0.002, False)])
def test_assert_equal_blocks_tolerance(delta, equal):
    """Retain the approximation used by the integration-test helper."""
    first = Block(name='TEST', nrexcl=1)
    second = Block(name='TEST', nrexcl=1)
    first.add_node(0, position=np.array([1.0, 2.0, 3.0]))
    second.add_node(0, position=np.array([1.0 + delta, 2.0, 3.0]))
    if equal:
        assert_equal_blocks(first, second)
    else:
        with pytest.raises(AssertionError):
            assert_equal_blocks(first, second)

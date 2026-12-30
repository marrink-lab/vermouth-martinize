# SPDX-License-Identifier: Apache-2.0
"""Retain pytest's detailed assertion output for the shared test helpers."""

import pytest

pytest.register_assert_rewrite('vermouth.testing')

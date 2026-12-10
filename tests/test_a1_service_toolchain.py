# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
"""CPU-only checks for the service-owned PTOAS/MLIR Python dependency."""

import gc
import weakref

import pytest


def test_named_attribute_getter_retains_parent_until_result_is_released():
    """The getter's keep_alive policy must survive property construction."""
    from ptoas.mlir import ir

    with ir.Context():
        named = ir.StringAttr.get("a1-service-lifetime").get_named("payload")
        parent = weakref.ref(named)
        result = named.attr
        del named
        gc.collect()
        assert parent() is not None
        assert ir.StringAttr(result).value == "a1-service-lifetime"
        del result
        gc.collect()
        assert parent() is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

"""Minimal vendored stand-in for `torchmeta`.

WHY THIS EXISTS
    DGCI's DCI_Modules.py does:
        from torchmeta.modules import (MetaModule, MetaSequential)
        from torchmeta.modules.utils import get_subdict
    torchmeta CANNOT be installed here: every PyPI release pins torch<1.5, and this
    environment is torch 2.5.1.  Only three symbols are actually used, and all three are
    short, so they are reimplemented below to match torchmeta 1.8.0 semantics exactly.

    NOTHING about the DGCI method is changed by this file -- it only restores the three
    torchmeta primitives that the released code imports.
"""

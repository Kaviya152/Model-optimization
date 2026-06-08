#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Compatibility wrapper for the ArcFace static percentile quantizer."""

import pathlib
import runpy


SCRIPT = pathlib.Path(__file__).with_name("quantize_arcface_static[entropy].py")

if __name__ == "__main__":
    runpy.run_path(str(SCRIPT), run_name="__main__")

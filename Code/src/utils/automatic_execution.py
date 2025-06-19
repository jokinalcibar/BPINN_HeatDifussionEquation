#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 6/19/25 at 10:04:44

@author: jalcibar
"""
import json
import yaml

def load_params_from_file(file_path):
    if file_path.endswith('.json'):
        with open(file_path) as f:
            return json.load(f)
    elif file_path.endswith('.yaml') or file_path.endswith('.yml'):
        with open(file_path) as f:
            return yaml.safe_load(f)
    else:
        raise ValueError("Unsupported file format")

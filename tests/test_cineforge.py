import os
import pytest
from core.instruction_parser import parse_instructions, EditOperation

def test_instruction_parser():
    # Test text parsing
    text = "add text 'She was different' at 0:02\nmake clip 3 slow motion"
    ops = parse_instructions(text)
    
    assert len(ops) == 2
    
    op1 = ops[0]
    assert op1.op_type == "add_text"
    assert op1.params["text"] == "She was different"
    assert op1.params["time_sec"] == 2.0
    
    op2 = ops[1]
    assert op2.op_type == "slow_motion"
    assert op2.params["clip_index"] == 2  # 0-indexed
    assert op2.params["speed"] == 0.4  # Default slow mo speed

def test_instruction_parser_zoom():
    text = "more zoom on her face"
    ops = parse_instructions(text)
    assert len(ops) == 1
    assert ops[0].op_type == "add_zoom"
    assert ops[0].params["direction"] == "in"

def test_instruction_parser_color():
    text = "make it warmer"
    ops = parse_instructions(text)
    assert len(ops) == 1
    assert ops[0].op_type == "adjust_color"
    assert ops[0].params["property"] == "warmth"
    assert ops[0].params["direction"] == "increase"

from langchain_core.tools import tool
import requests


@tool
def unit_converter(value : float, from_unit : str, to_unit : str) -> str:
    """ convert between common units"""
    conversions = {
        ("km", "miles"):      lambda v: v * 0.621371,
        ("miles", "km"):      lambda v: v * 1.60934,
        ("kg", "pounds"):     lambda v: v * 2.20462,
        ("pounds", "kg"):     lambda v: v / 2.20462,
        ("celsius", "fahrenheit"): lambda v: (v * 9/5) + 32,
        ("fahrenheit", "celsius"): lambda v: (v - 32) * 5/9,
    }
    key = (from_unit.lower(), to_unit.lower())
    
    if key not in conversions:
        return "NOT SUPPORTED!!!!"
    
    result = conversions[key](value)
    return f"{value} {from_unit} = {round(result, 4)} {to_unit}"

from langchain_core.tools import tool
import requests
import os
from dotenv import load_dotenv

load_dotenv()


@tool
def get_weather(city:str) -> str:
    """ get current weather for a given city"""
    API_KEY = os.getenv("OPENWEATHER_API_KEY")
    # the rest is unchanged

from langchain_core.tools import tool
import requests


@tool
def get_weather(city:str) -> str:
    """ get current weather for a given city"""
    API_KEY = "88ee05737c4340ec9d464fd4f35f9156"
    url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={API_KEY}&units=metric"
    data= requests.get(url).json()
    if data.get("cod") != 200:
        return f"couldnt found weather for {city}"
    
    return data